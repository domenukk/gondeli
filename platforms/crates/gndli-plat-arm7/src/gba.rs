// SPDX-License-Identifier: MIT OR Apache-2.0
//! Full clean-room Game Boy Advance (`PlatformId::Gba`) machine implementation.
//!
//! Uses zero copyrighted BIOS bytes: direct-boots cartridges at `0x0800_0000`
//! in `SYS` mode and provides clean-room HLE handling for the IRQ dispatcher
//! trampoline (`0x0000_0018` / `0x0000_0138` sentinel -> `[0x0300_7FFC]`) and
//! core BIOS `SWI` routines (`SoftReset`, `Halt`, `IntrWait`, `VBlankIntrWait`,
//! `Div`, `DivArm`, `Sqrt`, `CpuSet`, `CpuFastSet`).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_loaders::parse_gba;
use gndli_plat_sdk::{ButtonMask, PlatformError, PlatformId, PlatformMachine, PlatformSpec};

use crate::apu::Apu;
use crate::bus::BusArm7;
use crate::cpu::Arm7;
use crate::io::{DmaTransfer, Io};
use crate::ppu::{FRAMEBUFFER_SIZE, OAM_SIZE, PRAM_SIZE, Ppu, VRAM_SIZE};
use crate::state::{StateReader, StateWriter, fnv1a_64};

/// Four-byte snapshot magic prefix for [`GbaMachine`].
pub const GBA_SNAPSHOT_MAGIC: [u8; 4] = *b"GDGA";

const SNAPSHOT_VERSION: u8 = 1;
const EWRAM_SIZE: usize = 256 * 1024;
const IWRAM_SIZE: usize = 32 * 1024;
const SRAM_SIZE: usize = 32 * 1024;
const MAX_ROM_BYTES: usize = 32 * 1024 * 1024;
const CYCLES_PER_FRAME: u64 = 280_896;

const BIOS_IRQ_VECTOR: u32 = 0x0000_0018;
const BIOS_IRQ_RETURN_SENTINEL: u32 = 0x0000_0138;
const INTR_CHECK_ADDR: u32 = 0x0300_7FF8;
const SOFTRESET_FLAG_ADDR: u32 = 0x0300_7FFA;
const USER_IRQ_HANDLER_ADDR: u32 = 0x0300_7FFC;

#[derive(Debug, Clone)]
struct GbaBus {
    ewram: Vec<u8>,
    iwram: Vec<u8>,
    sram: Vec<u8>,
    rom: Vec<u8>,
    rom_hash: u64,
    ppu: Ppu,
    io: Io,
    apu: Apu,
    intr_wait_mask: u16,
    swi_extra_cycles: u32,
}

impl GbaBus {
    fn new() -> Self {
        let rom = Vec::new();
        let rom_hash = fnv1a_64(&rom);
        Self {
            ewram: vec![0; EWRAM_SIZE],
            iwram: vec![0; IWRAM_SIZE],
            sram: vec![0; SRAM_SIZE],
            rom,
            rom_hash,
            ppu: Ppu::new(),
            io: Io::new(),
            apu: Apu::new(),
            intr_wait_mask: 0,
            swi_extra_cycles: 0,
        }
    }

    fn reset(&mut self) {
        self.ewram.fill(0);
        self.iwram.fill(0);
        self.sram.fill(0);
        self.ppu.reset();
        self.io.reset();
        self.apu.reset();
        self.intr_wait_mask = 0;
        self.swi_extra_cycles = 0;
    }

    fn read_rom8(&self, addr: u32) -> u8 {
        let off = (addr & 0x01FF_FFFF) as usize;
        self.rom.get(off).copied().unwrap_or(0)
    }

    fn read_io16(&self, offset: u32) -> u16 {
        match offset {
            0x000..=0x05E => self.ppu.read_io16(offset),
            0x060..=0x09E => self.apu.read_io16(offset),
            0x0B0..=0x0DE => self.io.read_dma16(offset),
            0x100..=0x10E => self.io.read_timer16(offset),
            0x130 => self.io.keyinput(),
            0x132 => self.io.keycnt,
            0x200 => self.io.ie,
            0x202 => self.io.if_reg,
            0x208 => self.io.ime,
            0x300 => u16::from(self.io.postflg),
            _ => 0,
        }
    }

    fn write_io16(&mut self, offset: u32, val: u16) {
        match offset {
            0x000..=0x05E => self.ppu.write_io16(offset, val),
            0x060..=0x09E => self.apu.write_io16(offset, val),
            0x0A0..=0x0A2 => {
                self.apu.push_fifo_a(val as u8);
                self.apu.push_fifo_a((val >> 8) as u8);
            }
            0x0A4..=0x0A6 => {
                self.apu.push_fifo_b(val as u8);
                self.apu.push_fifo_b((val >> 8) as u8);
            }
            0x0B0..=0x0DE => self.io.write_dma16(offset, val),
            0x100..=0x10E => self.io.write_timer16(offset, val),
            0x132 => {
                self.io.keycnt = val & 0xC3FF;
                self.io.check_keypad_irq();
            }
            0x200 => self.io.ie = val & 0x3FFF,
            0x202 => self.io.if_reg &= !(val & 0x3FFF),
            0x208 => self.io.ime = val & 1,
            0x300 => self.io.postflg = (val & 1) as u8,
            _ => {}
        }
    }

    fn read_io8(&self, offset: u32) -> u8 {
        let word = self.read_io16(offset & !1);
        if (offset & 1) != 0 {
            (word >> 8) as u8
        } else {
            word as u8
        }
    }

    fn write_io8(&mut self, offset: u32, val: u8) {
        if (0x0A0..=0x0A3).contains(&offset) {
            self.apu.push_fifo_a(val);
            return;
        }
        if (0x0A4..=0x0A7).contains(&offset) {
            self.apu.push_fifo_b(val);
            return;
        }
        if offset == 0x202 {
            self.io.if_reg &= !u16::from(val);
            return;
        }
        if offset == 0x203 {
            self.io.if_reg &= !((u16::from(val) << 8) & 0x3F00);
            return;
        }
        if offset == 0x301 {
            self.io.halt_requested = true;
            return;
        }
        let aligned = offset & !1;
        let cur = self.read_io16(aligned);
        let merged = if (offset & 1) != 0 {
            (cur & 0x00FF) | (u16::from(val) << 8)
        } else {
            (cur & 0xFF00) | u16::from(val)
        };
        self.write_io16(aligned, merged);
    }

    fn run_dma_transfer(&mut self, xfer: DmaTransfer) -> u32 {
        let step: u32 = if xfer.word32 { 4 } else { 2 };
        let mut src = xfer.src;
        let mut dst = xfer.dst;
        for _ in 0..xfer.count {
            if xfer.word32 {
                let v = self.read32(src);
                self.write32(dst, v);
            } else {
                let v = self.read16(src);
                self.write16(dst, v);
            }
            src = match xfer.src_ctrl {
                0 => src.wrapping_add(step),
                1 => src.wrapping_sub(step),
                _ => src,
            };
            dst = match xfer.dst_ctrl {
                0 | 3 => dst.wrapping_add(step),
                1 => dst.wrapping_sub(step),
                _ => dst,
            };
        }
        (xfer.count.saturating_mul(2)).max(2)
    }

    fn handle_div(&self, num: i32, den: i32, cpu: &mut Arm7) {
        if den == 0 {
            cpu.r[0] = 0;
            cpu.r[1] = num as u32;
            cpu.r[3] = num.unsigned_abs();
            return;
        }
        let quot = num.wrapping_div(den);
        let rem = num.wrapping_rem(den);
        cpu.r[0] = quot as u32;
        cpu.r[1] = rem as u32;
        cpu.r[3] = quot.unsigned_abs();
    }

    fn handle_intr_wait(&mut self, discard: bool, mask: u16, cpu: &mut Arm7) {
        self.io.ime = 1;
        let mut flags = self.read16(INTR_CHECK_ADDR);
        if discard {
            flags &= !mask;
            self.write16(INTR_CHECK_ADDR, flags);
        }
        if (flags & mask) != 0 {
            self.write16(INTR_CHECK_ADDR, flags & !mask);
            self.intr_wait_mask = 0;
        } else {
            self.intr_wait_mask = mask;
            cpu.halted = true;
        }
    }

    fn handle_soft_reset(&mut self, cpu: &mut Arm7) {
        let to_ewram = self.read8(SOFTRESET_FLAG_ADDR) != 0;
        self.iwram[0x7E00..0x8000].fill(0);
        cpu.reset_gba_direct_boot();
        if to_ewram {
            cpu.set_pc(0x0200_0000);
        }
        self.io.ime = 0;
        self.io.ie = 0;
        self.io.if_reg = 0;
        self.io.halt_requested = false;
        self.intr_wait_mask = 0;
    }

    fn handle_cpu_set(&mut self, cpu: &mut Arm7, fast: bool) {
        let mut src = cpu.r[0];
        let mut dst = cpu.r[1];
        let cnt = cpu.r[2];
        let fixed = (cnt & (1 << 24)) != 0;
        let word32 = fast || (cnt & (1 << 26)) != 0;
        let raw_count = cnt & 0x1F_FFFF;
        let count = if fast {
            raw_count.wrapping_add(7) & !7
        } else {
            raw_count
        };
        if word32 {
            src &= !3;
            dst &= !3;
            for _ in 0..count {
                let v = self.read32(src);
                self.write32(dst, v);
                if !fixed {
                    src = src.wrapping_add(4);
                }
                dst = dst.wrapping_add(4);
            }
        } else {
            src &= !1;
            dst &= !1;
            for _ in 0..count {
                let v = self.read16(src);
                self.write16(dst, v);
                if !fixed {
                    src = src.wrapping_add(2);
                }
                dst = dst.wrapping_add(2);
            }
        }
        self.swi_extra_cycles = self.swi_extra_cycles.saturating_add(count.min(65_536));
    }

    fn finish_hle_irq_return(&mut self, cpu: &mut Arm7, restore_stack: bool) {
        if restore_stack {
            let mut sp = cpu.r[13];
            cpu.r[0] = self.read32(sp);
            sp = sp.wrapping_add(4);
            cpu.r[1] = self.read32(sp);
            sp = sp.wrapping_add(4);
            cpu.r[2] = self.read32(sp);
            sp = sp.wrapping_add(4);
            cpu.r[3] = self.read32(sp);
            sp = sp.wrapping_add(4);
            cpu.r[12] = self.read32(sp);
            sp = sp.wrapping_add(4);
            cpu.r[14] = self.read32(sp);
            sp = sp.wrapping_add(4);
            cpu.r[13] = sp;
        }
        // Equivalent to `SUBS pc, lr, #4`: restore CPSR before aligning PC.
        let target = cpu.r[14].wrapping_sub(4);
        cpu.restore_cpsr_from_spsr();
        cpu.set_pc(target);

        if self.intr_wait_mask != 0 {
            let flags = self.read16(INTR_CHECK_ADDR);
            if (flags & self.intr_wait_mask) != 0 {
                self.write16(INTR_CHECK_ADDR, flags & !self.intr_wait_mask);
                self.intr_wait_mask = 0;
                cpu.halted = false;
            } else {
                cpu.halted = true;
            }
        }
    }

    fn enter_hle_irq_trampoline(&mut self, cpu: &mut Arm7) {
        let isr = self.read32(USER_IRQ_HANDLER_ADDR);
        if isr == 0 {
            let pending = self.io.ie & self.io.if_reg & 0x3FFF;
            if self.intr_wait_mask != 0 && (pending & self.intr_wait_mask) != 0 {
                let flags = self.read16(INTR_CHECK_ADDR);
                self.write16(INTR_CHECK_ADDR, flags | (pending & self.intr_wait_mask));
            }
            self.io.if_reg &= !pending;
            self.finish_hle_irq_return(cpu, false);
            return;
        }
        let mut sp = cpu.r[13].wrapping_sub(24);
        cpu.r[13] = sp;
        self.write32(sp, cpu.r[0]);
        sp = sp.wrapping_add(4);
        self.write32(sp, cpu.r[1]);
        sp = sp.wrapping_add(4);
        self.write32(sp, cpu.r[2]);
        sp = sp.wrapping_add(4);
        self.write32(sp, cpu.r[3]);
        sp = sp.wrapping_add(4);
        self.write32(sp, cpu.r[12]);
        sp = sp.wrapping_add(4);
        self.write32(sp, cpu.r[14]);
        cpu.r[0] = 0x0400_0000;
        cpu.r[14] = BIOS_IRQ_RETURN_SENTINEL;
        cpu.set_pc(isr & !3);
    }

    fn advance_peripherals(&mut self, cycles: u32) {
        let ppu_events = self.ppu.step(cycles);
        self.io.if_reg |= ppu_events.irq_flags;
        if ppu_events.vblank_dma {
            self.io.trigger_vblank_dma();
        }
        if ppu_events.hblank_dma {
            self.io.trigger_hblank_dma();
        }

        let tm_events = self.io.step_timers(cycles);
        self.io.if_reg |= tm_events.irq_flags;
        if tm_events.overflows[0] > 0 {
            let req = self.apu.on_timer_overflow(0, tm_events.overflows[0]);
            self.io.trigger_fifo_dma(req.fifo_a, req.fifo_b);
        }
        if tm_events.overflows[1] > 0 {
            let req = self.apu.on_timer_overflow(1, tm_events.overflows[1]);
            self.io.trigger_fifo_dma(req.fifo_a, req.fifo_b);
        }

        self.apu.step(cycles);
    }

    fn fifo_timer_watch(&self) -> FifoTimerWatch {
        if !self.apu.master_enable {
            return FifoTimerWatch {
                timer0: false,
                timer1: false,
            };
        }
        let mut watch = FifoTimerWatch {
            timer0: false,
            timer1: false,
        };
        if (self.apu.soundcnt_h & 0x0300) != 0 {
            if (self.apu.soundcnt_h & (1 << 10)) == 0 {
                watch.timer0 = true;
            } else {
                watch.timer1 = true;
            }
        }
        if (self.apu.soundcnt_h & 0x3000) != 0 {
            if (self.apu.soundcnt_h & (1 << 14)) == 0 {
                watch.timer0 = true;
            } else {
                watch.timer1 = true;
            }
        }
        watch
    }
}

#[derive(Debug, Clone, Copy)]
struct FifoTimerWatch {
    timer0: bool,
    timer1: bool,
}

impl BusArm7 for GbaBus {
    fn read8(&mut self, addr: u32) -> u8 {
        match addr >> 24 {
            0x02 => self.ewram[(addr as usize) & (EWRAM_SIZE - 1)],
            0x03 => self.iwram[(addr as usize) & (IWRAM_SIZE - 1)],
            0x04 => {
                if addr < 0x0400_0400 {
                    self.read_io8(addr & 0x3FF)
                } else {
                    0
                }
            }
            0x05 => self.ppu.read_pram8(addr),
            0x06 => self.ppu.read_vram8(addr),
            0x07 => self.ppu.read_oam8(addr),
            0x08..=0x0D => self.read_rom8(addr),
            0x0E..=0x0F => self.sram[(addr as usize) & (SRAM_SIZE - 1)],
            _ => 0,
        }
    }

    fn read16(&mut self, addr: u32) -> u16 {
        let aligned = addr & !1;
        match aligned >> 24 {
            0x02 => {
                let off = (aligned as usize) & (EWRAM_SIZE - 2);
                u16::from_le_bytes([self.ewram[off], self.ewram[off + 1]])
            }
            0x03 => {
                let off = (aligned as usize) & (IWRAM_SIZE - 2);
                u16::from_le_bytes([self.iwram[off], self.iwram[off + 1]])
            }
            0x04 => {
                if aligned < 0x0400_0400 {
                    self.read_io16(aligned & 0x3FF)
                } else {
                    0
                }
            }
            0x05 => self.ppu.read_pram16(aligned),
            0x06 => self.ppu.read_vram16(aligned),
            0x07 => self.ppu.read_oam16(aligned),
            0x08..=0x0D => {
                let lo = self.read_rom8(aligned);
                let hi = self.read_rom8(aligned.wrapping_add(1));
                u16::from_le_bytes([lo, hi])
            }
            0x0E..=0x0F => u16::from(self.sram[(addr as usize) & (SRAM_SIZE - 1)]) * 0x0101,
            _ => 0,
        }
    }

    fn read32(&mut self, addr: u32) -> u32 {
        let aligned = addr & !3;
        match aligned >> 24 {
            0x02 => {
                let off = (aligned as usize) & (EWRAM_SIZE - 4);
                u32::from_le_bytes([
                    self.ewram[off],
                    self.ewram[off + 1],
                    self.ewram[off + 2],
                    self.ewram[off + 3],
                ])
            }
            0x03 => {
                let off = (aligned as usize) & (IWRAM_SIZE - 4);
                u32::from_le_bytes([
                    self.iwram[off],
                    self.iwram[off + 1],
                    self.iwram[off + 2],
                    self.iwram[off + 3],
                ])
            }
            0x08..=0x0D => {
                let off = (aligned & 0x01FF_FFFF) as usize;
                if let Some(chunk) = self.rom.get(off..off + 4) {
                    u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
                } else {
                    let b0 = self.read_rom8(aligned);
                    let b1 = self.read_rom8(aligned.wrapping_add(1));
                    let b2 = self.read_rom8(aligned.wrapping_add(2));
                    let b3 = self.read_rom8(aligned.wrapping_add(3));
                    u32::from_le_bytes([b0, b1, b2, b3])
                }
            }
            0x0E..=0x0F => u32::from(self.sram[(addr as usize) & (SRAM_SIZE - 1)]) * 0x0101_0101,
            _ => {
                let lo = u32::from(self.read16(aligned));
                let hi = u32::from(self.read16(aligned.wrapping_add(2)));
                lo | (hi << 16)
            }
        }
    }

    fn write8(&mut self, addr: u32, val: u8) {
        match addr >> 24 {
            0x02 => self.ewram[(addr as usize) & (EWRAM_SIZE - 1)] = val,
            0x03 => self.iwram[(addr as usize) & (IWRAM_SIZE - 1)] = val,
            0x04 => {
                if addr < 0x0400_0400 {
                    self.write_io8(addr & 0x3FF, val);
                }
            }
            0x05 => self.ppu.write_pram8(addr, val),
            0x06 => self.ppu.write_vram8(addr, val),
            0x0E..=0x0F => self.sram[(addr as usize) & (SRAM_SIZE - 1)] = val,
            _ => {}
        }
    }

    fn write16(&mut self, addr: u32, val: u16) {
        let aligned = addr & !1;
        match aligned >> 24 {
            0x02 => {
                let off = (aligned as usize) & (EWRAM_SIZE - 2);
                let bytes = val.to_le_bytes();
                self.ewram[off] = bytes[0];
                self.ewram[off + 1] = bytes[1];
            }
            0x03 => {
                let off = (aligned as usize) & (IWRAM_SIZE - 2);
                let bytes = val.to_le_bytes();
                self.iwram[off] = bytes[0];
                self.iwram[off + 1] = bytes[1];
            }
            0x04 => {
                if aligned < 0x0400_0400 {
                    self.write_io16(aligned & 0x3FF, val);
                }
            }
            0x05 => self.ppu.write_pram16(aligned, val),
            0x06 => self.ppu.write_vram16(aligned, val),
            0x07 => self.ppu.write_oam16(aligned, val),
            0x0E..=0x0F => {
                self.sram[(addr as usize) & (SRAM_SIZE - 1)] = (val >> ((addr & 1) * 8)) as u8;
            }
            _ => {}
        }
    }

    fn write32(&mut self, addr: u32, val: u32) {
        let aligned = addr & !3;
        match aligned >> 24 {
            0x02 => {
                let off = (aligned as usize) & (EWRAM_SIZE - 4);
                self.ewram[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
            0x03 => {
                let off = (aligned as usize) & (IWRAM_SIZE - 4);
                self.iwram[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
            0x04 => {
                if aligned == 0x0400_00A0 {
                    for byte in val.to_le_bytes() {
                        self.apu.push_fifo_a(byte);
                    }
                    return;
                }
                if aligned == 0x0400_00A4 {
                    for byte in val.to_le_bytes() {
                        self.apu.push_fifo_b(byte);
                    }
                    return;
                }
                if aligned < 0x0400_0400 {
                    self.write_io16(aligned & 0x3FF, val as u16);
                    self.write_io16((aligned + 2) & 0x3FF, (val >> 16) as u16);
                }
            }
            0x0E..=0x0F => {
                self.sram[(addr as usize) & (SRAM_SIZE - 1)] = (val >> ((addr & 3) * 8)) as u8;
            }
            _ => {
                self.write16(aligned, val as u16);
                self.write16(aligned.wrapping_add(2), (val >> 16) as u16);
            }
        }
    }

    fn swi(&mut self, comment: u8, cpu: &mut Arm7) -> bool {
        match comment {
            0x00 => {
                self.handle_soft_reset(cpu);
                true
            }
            0x02 => {
                cpu.halted = true;
                true
            }
            0x04 => {
                self.handle_intr_wait(cpu.r[0] != 0, cpu.r[1] as u16, cpu);
                true
            }
            0x05 => {
                self.handle_intr_wait(true, 1, cpu);
                true
            }
            0x06 => {
                self.handle_div(cpu.r[0] as i32, cpu.r[1] as i32, cpu);
                true
            }
            0x07 => {
                self.handle_div(cpu.r[1] as i32, cpu.r[0] as i32, cpu);
                true
            }
            0x08 => {
                cpu.r[0] = cpu.r[0].isqrt();
                true
            }
            0x0B => {
                self.handle_cpu_set(cpu, false);
                true
            }
            0x0C => {
                self.handle_cpu_set(cpu, true);
                true
            }
            _ => false,
        }
    }
}

/// Deterministic clean-room Game Boy Advance emulator (`PlatformId::Gba`).
#[derive(Debug, Clone)]
pub struct GbaMachine {
    cpu: Arm7,
    bus: GbaBus,
    cycle_debt: u32,
}

impl Default for GbaMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl GbaMachine {
    /// Creates a new GBA machine initialized in post-BIOS direct-boot state.
    #[must_use]
    pub fn new() -> Self {
        let mut machine = Self {
            cpu: Arm7::new(),
            bus: GbaBus::new(),
            cycle_debt: 0,
        };
        machine.reset();
        machine
    }

    /// Returns a read-only reference to the inner [`Arm7`] CPU core.
    #[must_use]
    pub const fn cpu(&self) -> &Arm7 {
        &self.cpu
    }

    /// Reads a byte from internal WRAM (`0x0000..0x8000`).
    #[must_use]
    pub fn peek_iwram(&self, offset: u32) -> u8 {
        self.bus.iwram[(offset as usize) & (IWRAM_SIZE - 1)]
    }

    fn step_quantum(&mut self, max_halt_skip: u32) -> u32 {
        if self.bus.io.has_pending_dma() {
            let mut dma_cycles = 0u32;
            while let Some(xfer) = self.bus.io.take_next_dma() {
                dma_cycles = dma_cycles.saturating_add(self.bus.run_dma_transfer(xfer));
            }
            self.bus.advance_peripherals(dma_cycles);
            return dma_cycles;
        }

        if self.cpu.halted {
            if self.bus.io.irq_pending() {
                self.cpu.halted = false;
            } else {
                let watch = self.bus.fifo_timer_watch();
                let next_ppu = self.bus.ppu.cycles_until_next_event();
                let next_tm = self
                    .bus
                    .io
                    .cycles_until_next_timer_event(watch.timer0, watch.timer1);
                let skip = max_halt_skip.min(next_ppu).min(next_tm).max(1);
                self.cpu.cycles = self.cpu.cycles.wrapping_add(u64::from(skip));
                self.bus.advance_peripherals(skip);
                return skip;
            }
        }

        if (self.bus.io.ime & 1) != 0 && self.bus.io.irq_pending() && self.cpu.trigger_irq() {
            self.bus.enter_hle_irq_trampoline(&mut self.cpu);
            self.bus.advance_peripherals(8);
            return 8;
        }

        let used = if !self.cpu.is_thumb() && self.cpu.pc() == BIOS_IRQ_RETURN_SENTINEL {
            self.bus.finish_hle_irq_return(&mut self.cpu, true);
            8
        } else if !self.cpu.is_thumb() && self.cpu.pc() == BIOS_IRQ_VECTOR {
            self.bus.enter_hle_irq_trampoline(&mut self.cpu);
            8
        } else {
            let base = self.cpu.step(&mut self.bus);
            let extra = core::mem::take(&mut self.bus.swi_extra_cycles);
            base.saturating_add(extra)
        };

        if self.bus.io.halt_requested {
            self.bus.io.halt_requested = false;
            self.cpu.halted = true;
        }

        self.bus.advance_peripherals(used);
        used
    }
}

impl PlatformMachine for GbaMachine {
    fn spec(&self) -> &PlatformSpec {
        PlatformId::Gba.spec()
    }

    fn reset(&mut self) {
        self.bus.reset();
        self.cpu.reset_gba_direct_boot();
        self.cycle_debt = 0;
    }

    fn load_rom(&mut self, rom: &[u8]) -> Result<(), PlatformError> {
        if rom.is_empty() {
            return Err(PlatformError::InvalidRom(String::from("GBA ROM is empty")));
        }
        if rom.len() > MAX_ROM_BYTES {
            return Err(PlatformError::InvalidRom(format!(
                "GBA ROM exceeds {MAX_ROM_BYTES} bytes, got {}",
                rom.len()
            )));
        }
        let meta = parse_gba(rom).map_err(|err| PlatformError::InvalidRom(format!("{err}")))?;
        if meta.platform != PlatformId::Gba {
            return Err(PlatformError::InvalidRom(String::from(
                "ROM header did not identify a GBA image",
            )));
        }
        self.bus.rom = rom.to_vec();
        self.bus.rom_hash = fnv1a_64(&self.bus.rom);
        self.reset();
        Ok(())
    }

    fn step_cycle(&mut self) -> Result<u32, PlatformError> {
        if self.cycle_debt > 0 {
            self.cycle_debt -= 1;
            return Ok(1);
        }
        let used = self.step_quantum(1);
        self.cycle_debt = used.saturating_sub(1);
        Ok(1)
    }

    fn step_frame(&mut self) -> Result<u64, PlatformError> {
        let mut remaining = CYCLES_PER_FRAME;
        if u64::from(self.cycle_debt) >= remaining {
            self.cycle_debt -= remaining as u32;
            return Ok(CYCLES_PER_FRAME);
        }
        remaining -= u64::from(self.cycle_debt);
        self.cycle_debt = 0;

        while remaining > 0 {
            let max_skip = remaining.min(u64::from(u32::MAX)) as u32;
            let used = u64::from(self.step_quantum(max_skip));
            if used >= remaining {
                self.cycle_debt = (used - remaining) as u32;
                break;
            }
            remaining -= used;
        }
        Ok(CYCLES_PER_FRAME)
    }

    fn framebuffer_rgba(&self) -> &[u8] {
        &self.bus.ppu.framebuffer
    }

    fn drain_audio_i16(&mut self) -> Vec<i16> {
        self.bus.apu.drain_samples()
    }

    fn set_buttons(&mut self, mask: ButtonMask) {
        self.bus.io.buttons = mask;
        self.bus.io.check_keypad_irq();
    }

    fn snapshot(&self) -> Vec<u8> {
        let approx = 64
            + Arm7::STATE_LEN
            + PRAM_SIZE
            + VRAM_SIZE
            + OAM_SIZE
            + FRAMEBUFFER_SIZE
            + EWRAM_SIZE
            + IWRAM_SIZE
            + SRAM_SIZE
            + 2_048;
        let mut w = StateWriter::with_capacity(approx);
        w.push_bytes(&GBA_SNAPSHOT_MAGIC);
        w.push_u8(SNAPSHOT_VERSION);
        w.push_u64(self.bus.rom_hash);
        w.push_u32(self.bus.rom.len() as u32);
        w.push_u32(self.cycle_debt);
        w.push_u16(self.bus.intr_wait_mask);
        w.push_bytes(&self.cpu.encode_state());
        self.bus.ppu.write_state(&mut w);
        self.bus.io.write_state(&mut w);
        self.bus.apu.write_state(&mut w);
        w.push_bytes(&self.bus.ewram);
        w.push_bytes(&self.bus.iwram);
        w.push_bytes(&self.bus.sram);
        w.into_vec()
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        let mut r = StateReader::new(data);
        let magic = r.read_slice(4)?;
        if magic != GBA_SNAPSHOT_MAGIC {
            return Err(PlatformError::InvalidSnapshot("invalid GBA snapshot magic"));
        }
        let version = r.read_u8()?;
        if version != SNAPSHOT_VERSION {
            return Err(PlatformError::InvalidSnapshot(
                "unsupported GBA snapshot version",
            ));
        }
        let rom_hash = r.read_u64()?;
        let rom_len = r.read_u32()? as usize;
        if rom_hash != self.bus.rom_hash || rom_len != self.bus.rom.len() {
            return Err(PlatformError::InvalidSnapshot(
                "snapshot ROM hash does not match loaded ROM",
            ));
        }
        let cycle_debt = r.read_u32()?;
        let intr_wait_mask = r.read_u16()?;

        let mut cpu = Arm7::new();
        cpu.decode_state(r.read_slice(Arm7::STATE_LEN)?)?;
        let mut ppu = Ppu::new();
        ppu.read_state(&mut r)?;
        let mut io = Io::new();
        io.read_state(&mut r)?;
        let mut apu = Apu::new();
        apu.read_state(&mut r)?;
        let mut ewram = vec![0u8; EWRAM_SIZE];
        r.read_into(&mut ewram)?;
        let mut iwram = vec![0u8; IWRAM_SIZE];
        r.read_into(&mut iwram)?;
        let mut sram = vec![0u8; SRAM_SIZE];
        r.read_into(&mut sram)?;
        r.finish()?;

        self.cpu = cpu;
        self.bus.ppu = ppu;
        self.bus.io = io;
        self.bus.apu = apu;
        self.bus.ewram = ewram;
        self.bus.iwram = iwram;
        self.bus.sram = sram;
        self.bus.intr_wait_mask = intr_wait_mask;
        self.bus.swi_extra_cycles = 0;
        self.cycle_debt = cycle_debt;
        Ok(())
    }
}
