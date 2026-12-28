// SPDX-License-Identifier: MIT OR Apache-2.0
//! Shared Sega Z80 console core for SG-1000, Master System (SMS), and Game Gear.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_loaders::parse_sms_gg;
use gndli_plat_sdk::{ButtonMask, PlatformError, PlatformId, PlatformMachine, PlatformSpec};

use crate::bus::BusZ80;
use crate::codec::{SnapReader, fnv1a_64, push_bool, push_u16, push_u32, push_u64};
use crate::cpu::Z80;
use crate::psg::{Sn76489, Ym2413Stub};
use crate::vdp::{CYCLES_PER_FRAME, Vdp, VdpVariant};

const SNAPSHOT_VERSION: u8 = 1;
const MAGIC_SG1000: [u8; 4] = *b"GDSG";
const MAGIC_SMS: [u8; 4] = *b"GDMS";
const MAGIC_GG: [u8; 4] = *b"GDGG";

const MAX_ROM_BYTES: usize = 4 * 1024 * 1024;
const BANK_SIZE: usize = 16_384;
const SG_RAM_SIZE: usize = 1_024;
const SMS_RAM_SIZE: usize = 8_192;
const CART_RAM_SIZE: usize = 32_768;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SegaVariant {
    Sg1000,
    Sms,
    GameGear,
}

impl SegaVariant {
    const fn platform_id(self) -> PlatformId {
        match self {
            Self::Sg1000 => PlatformId::Sg1000,
            Self::Sms => PlatformId::Sms,
            Self::GameGear => PlatformId::GameGear,
        }
    }

    const fn vdp_variant(self) -> VdpVariant {
        match self {
            Self::Sg1000 => VdpVariant::Tms9918a,
            Self::Sms => VdpVariant::Sms,
            Self::GameGear => VdpVariant::GameGear,
        }
    }

    const fn magic(self) -> [u8; 4] {
        match self {
            Self::Sg1000 => MAGIC_SG1000,
            Self::Sms => MAGIC_SMS,
            Self::GameGear => MAGIC_GG,
        }
    }

    const fn wram_size(self) -> usize {
        match self {
            Self::Sg1000 => SG_RAM_SIZE,
            Self::Sms | Self::GameGear => SMS_RAM_SIZE,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Sg1000 => "SG-1000",
            Self::Sms => "SMS",
            Self::GameGear => "Game Gear",
        }
    }
}

/// Sega standard cartridge mapper registers (`$FFFC..=$FFFF`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SegaMapper {
    ram_ctrl: u8,
    slot0: u8,
    slot1: u8,
    slot2: u8,
}

impl SegaMapper {
    const fn new() -> Self {
        Self {
            ram_ctrl: 0,
            slot0: 0,
            slot1: 1,
            slot2: 2,
        }
    }
}

#[derive(Debug, Clone)]
struct SegaBus {
    variant: SegaVariant,
    rom: Vec<u8>,
    rom_hash: u64,
    has_tmr_header: bool,
    wram: Vec<u8>,
    cart_ram: Vec<u8>,
    mapper: SegaMapper,
    vdp: Vdp,
    psg: Sn76489,
    ym2413: Ym2413Stub,
    gg_regs: [u8; 7],
    buttons: ButtonMask,
}

impl SegaBus {
    fn new(variant: SegaVariant) -> Self {
        let rom = Vec::new();
        let rom_hash = fnv1a_64(&rom);
        let cart_ram = match variant {
            SegaVariant::Sg1000 => Vec::new(),
            SegaVariant::Sms | SegaVariant::GameGear => vec![0u8; CART_RAM_SIZE],
        };
        Self {
            variant,
            rom,
            rom_hash,
            has_tmr_header: false,
            wram: vec![0u8; variant.wram_size()],
            cart_ram,
            mapper: SegaMapper::new(),
            vdp: Vdp::new(variant.vdp_variant()),
            psg: Sn76489::new(),
            ym2413: Ym2413Stub::new(),
            gg_regs: [0xC0, 0x7F, 0xFF, 0x00, 0xFF, 0x00, 0xFF],
            buttons: ButtonMask::EMPTY,
        }
    }

    fn reset(&mut self) {
        self.wram.fill(0);
        self.cart_ram.fill(0);
        self.mapper = SegaMapper::new();
        self.vdp.reset();
        self.psg.reset();
        self.ym2413.reset();
        self.gg_regs = [0xC0, 0x7F, 0xFF, 0x00, 0xFF, 0x00, 0xFF];
    }

    fn read_rom_bank(&self, bank: u8, offset: usize) -> u8 {
        if self.rom.is_empty() {
            return 0xFF;
        }
        let bank_count = self.rom.len().div_ceil(BANK_SIZE).max(1);
        let idx = (usize::from(bank) % bank_count) * BANK_SIZE + offset;
        self.rom.get(idx).copied().unwrap_or(0xFF)
    }

    fn read_joypad_dc(&self) -> u8 {
        let mut val = 0xFFu8;
        if self.buttons.contains(ButtonMask::UP) {
            val &= !0x01;
        }
        if self.buttons.contains(ButtonMask::DOWN) {
            val &= !0x02;
        }
        if self.buttons.contains(ButtonMask::LEFT) {
            val &= !0x04;
        }
        if self.buttons.contains(ButtonMask::RIGHT) {
            val &= !0x08;
        }
        if self.buttons.contains(ButtonMask::A) {
            val &= !0x10;
        }
        if self.buttons.contains(ButtonMask::B) {
            val &= !0x20;
        }
        val
    }
}

impl BusZ80 for SegaBus {
    fn read_mem(&mut self, addr: u16) -> u8 {
        if self.variant == SegaVariant::Sg1000 {
            return match addr {
                0x0000..=0xBFFF => self.rom.get(usize::from(addr)).copied().unwrap_or(0xFF),
                0xC000..=0xDFFF => self.wram[usize::from(addr) & (SG_RAM_SIZE - 1)],
                0xE000..=0xFFFF => 0xFF,
            };
        }
        match addr {
            0x0000..=0x03FF => self.rom.get(usize::from(addr)).copied().unwrap_or(0xFF),
            0x0400..=0x3FFF => self.read_rom_bank(self.mapper.slot0, usize::from(addr)),
            0x4000..=0x7FFF => self.read_rom_bank(self.mapper.slot1, usize::from(addr - 0x4000)),
            0x8000..=0xBFFF => {
                if (self.mapper.ram_ctrl & 0x08) != 0 && !self.cart_ram.is_empty() {
                    let page = usize::from((self.mapper.ram_ctrl >> 2) & 1) * BANK_SIZE;
                    self.cart_ram[page + usize::from(addr - 0x8000)]
                } else {
                    self.read_rom_bank(self.mapper.slot2, usize::from(addr - 0x8000))
                }
            }
            0xC000..=0xFFFF => self.wram[usize::from(addr) & (SMS_RAM_SIZE - 1)],
        }
    }

    fn write_mem(&mut self, addr: u16, val: u8) {
        if self.variant == SegaVariant::Sg1000 {
            if (0xC000..=0xDFFF).contains(&addr) {
                self.wram[usize::from(addr) & (SG_RAM_SIZE - 1)] = val;
            }
            return;
        }
        match addr {
            0x8000..=0xBFFF => {
                if (self.mapper.ram_ctrl & 0x08) != 0 && !self.cart_ram.is_empty() {
                    let page = usize::from((self.mapper.ram_ctrl >> 2) & 1) * BANK_SIZE;
                    self.cart_ram[page + usize::from(addr - 0x8000)] = val;
                }
            }
            0xC000..=0xFFFF => {
                self.wram[usize::from(addr) & (SMS_RAM_SIZE - 1)] = val;
                match addr {
                    0xFFFC => self.mapper.ram_ctrl = val,
                    0xFFFD => self.mapper.slot0 = val,
                    0xFFFE => self.mapper.slot1 = val,
                    0xFFFF => self.mapper.slot2 = val,
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn read_io(&mut self, port: u16) -> u8 {
        let p = port as u8;
        if self.variant == SegaVariant::GameGear && p <= 0x06 {
            return match p {
                0x00 => {
                    // Export (bit 6 = 1), NTSC (bit 5 = 0 -> use 0x40), START active-low (bit 7).
                    let start_bit = if self.buttons.contains(ButtonMask::START) {
                        0x00
                    } else {
                        0x80
                    };
                    start_bit | 0x40 | 0x1F
                }
                0x01..=0x05 => self.gg_regs[usize::from(p)],
                _ => 0xFF,
            };
        }
        match p {
            0x40..=0x7F => {
                if (p & 1) == 0 {
                    self.vdp.read_vcounter()
                } else {
                    self.vdp.read_hcounter()
                }
            }
            0x80..=0xBF => {
                if (p & 1) == 0 {
                    self.vdp.read_data()
                } else {
                    self.vdp.read_control()
                }
            }
            0xC0..=0xFF if (p & 1) == 0 => self.read_joypad_dc(),
            _ => 0xFF,
        }
    }

    fn write_io(&mut self, port: u16, val: u8) {
        let p = port as u8;
        if self.variant == SegaVariant::GameGear && p <= 0x06 {
            if p >= 1 {
                self.gg_regs[usize::from(p)] = val;
            }
            return;
        }
        match p {
            0x40..=0x7F => self.psg.write(val),
            0x80..=0xBF => {
                if (p & 1) == 0 {
                    self.vdp.write_data(val);
                } else {
                    self.vdp.write_control(val);
                }
            }
            0xF0 if self.variant == SegaVariant::Sms => self.ym2413.write_addr(val),
            0xF1 if self.variant == SegaVariant::Sms => self.ym2413.write_data(val),
            0xF2 if self.variant == SegaVariant::Sms => self.ym2413.write_ctrl(val),
            _ => {}
        }
    }
}

#[derive(Debug, Clone)]
struct SegaZ80Machine {
    variant: SegaVariant,
    cpu: Z80,
    bus: SegaBus,
    cycle_debt: u16,
    pending_nmi: bool,
    prev_start: bool,
}

impl SegaZ80Machine {
    fn new(variant: SegaVariant) -> Self {
        let mut m = Self {
            variant,
            cpu: Z80::new(),
            bus: SegaBus::new(variant),
            cycle_debt: 0,
            pending_nmi: false,
            prev_start: false,
        };
        m.reset();
        m
    }

    fn spec(&self) -> &PlatformSpec {
        self.variant.platform_id().spec()
    }

    fn reset(&mut self) {
        self.bus.reset();
        self.cpu.reset();
        self.cpu.sp = 0xDFF0;
        self.cpu.pc = 0x0000;
        self.cycle_debt = 0;
        self.pending_nmi = false;
        self.prev_start = self.bus.buttons.contains(ButtonMask::START);
    }

    fn load_rom(&mut self, rom: &[u8]) -> Result<(), PlatformError> {
        if rom.is_empty() {
            return Err(PlatformError::InvalidRom(String::from("ROM is empty")));
        }
        if rom.len() > MAX_ROM_BYTES {
            return Err(PlatformError::InvalidRom(format!(
                "{} ROM exceeds {MAX_ROM_BYTES} bytes (got {})",
                self.variant.label(),
                rom.len()
            )));
        }
        let payload = if rom.len() > 512 && rom.len() % BANK_SIZE == 512 {
            &rom[512..]
        } else {
            rom
        };
        if payload.is_empty() {
            return Err(PlatformError::InvalidRom(String::from(
                "ROM contains only a 512-byte copier header",
            )));
        }
        self.bus.has_tmr_header =
            self.variant != SegaVariant::Sg1000 && parse_sms_gg(payload).is_ok();
        self.bus.rom = payload.to_vec();
        self.bus.rom_hash = fnv1a_64(payload);
        self.reset();
        Ok(())
    }

    fn run_cycles(&mut self, budget: u64) -> u64 {
        let mut remaining = budget;
        while remaining > 0 {
            if self.cycle_debt == 0 {
                let used = if self.pending_nmi {
                    self.pending_nmi = false;
                    self.cpu.trigger_nmi(&mut self.bus)
                } else if self.bus.vdp.irq_pending() {
                    let irq_used = self.cpu.trigger_irq(&mut self.bus, 0xFF);
                    if irq_used > 0 {
                        irq_used
                    } else {
                        self.cpu.step(&mut self.bus)
                    }
                } else {
                    self.cpu.step(&mut self.bus)
                };
                self.cycle_debt = used as u16;
            }
            let run = remaining.min(u64::from(self.cycle_debt)) as u32;
            self.cycle_debt -= run as u16;
            remaining -= u64::from(run);
            let step = self.bus.vdp.tick_cycles(run);
            if step.vblank_nmi_edge {
                // Sega Z80 consoles wire VDP INT to maskable IRQ, polled above via irq_pending().
            }
            self.bus.psg.tick_cycles(run);
        }
        budget
    }

    fn set_buttons(&mut self, mask: ButtonMask) {
        let start = mask.contains(ButtonMask::START);
        if self.variant == SegaVariant::Sms && start && !self.prev_start {
            self.pending_nmi = true;
        }
        self.prev_start = start;
        self.bus.buttons = mask;
    }

    fn snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            64 + Z80::STATE_LEN
                + self.bus.wram.len()
                + self.bus.cart_ram.len()
                + self.bus.vdp.framebuffer_rgba().len(),
        );
        out.extend_from_slice(&self.variant.magic());
        out.push(SNAPSHOT_VERSION);
        push_u64(&mut out, self.bus.rom_hash);
        out.extend_from_slice(&self.cpu.encode_state());
        push_u16(&mut out, self.cycle_debt);
        push_bool(&mut out, self.pending_nmi);
        push_bool(&mut out, self.prev_start);
        push_u32(&mut out, self.bus.buttons.bits());
        out.push(self.bus.mapper.ram_ctrl);
        out.push(self.bus.mapper.slot0);
        out.push(self.bus.mapper.slot1);
        out.push(self.bus.mapper.slot2);
        out.extend_from_slice(&self.bus.gg_regs);
        out.extend_from_slice(&self.bus.wram);
        out.extend_from_slice(&self.bus.cart_ram);
        self.bus.vdp.encode_into(&mut out);
        self.bus.psg.encode_into(&mut out);
        self.bus.ym2413.encode_into(&mut out);
        out
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        let mut r = SnapReader::new(data);
        r.expect_magic(self.variant.magic())?;
        r.expect_version(SNAPSHOT_VERSION)?;
        let hash = r.take_u64()?;
        if hash != self.bus.rom_hash {
            return Err(PlatformError::InvalidSnapshot("snapshot ROM hash mismatch"));
        }
        let mut cpu = self.cpu.clone();
        cpu.decode_state(r.take_slice(Z80::STATE_LEN)?)?;
        let cycle_debt = r.take_u16()?;
        let pending_nmi = r.take_bool()?;
        let prev_start = r.take_bool()?;
        let buttons = ButtonMask::from_bits(r.take_u32()?);
        let mapper = SegaMapper {
            ram_ctrl: r.take_u8()?,
            slot0: r.take_u8()?,
            slot1: r.take_u8()?,
            slot2: r.take_u8()?,
        };
        let mut gg_regs = [0u8; 7];
        r.copy_into(&mut gg_regs)?;
        let wram = r.take_slice(self.bus.wram.len())?;
        let cart_ram = r.take_slice(self.bus.cart_ram.len())?;
        let mut vdp = self.bus.vdp.clone();
        vdp.decode_from(&mut r)?;
        let mut psg = self.bus.psg.clone();
        psg.decode_from(&mut r)?;
        let mut ym2413 = self.bus.ym2413.clone();
        ym2413.decode_from(&mut r)?;
        r.ensure_eof()?;

        self.cpu = cpu;
        self.cycle_debt = cycle_debt;
        self.pending_nmi = pending_nmi;
        self.prev_start = prev_start;
        self.bus.buttons = buttons;
        self.bus.mapper = mapper;
        self.bus.gg_regs = gg_regs;
        self.bus.wram.copy_from_slice(wram);
        self.bus.cart_ram.copy_from_slice(cart_ram);
        self.bus.vdp = vdp;
        self.bus.psg = psg;
        self.bus.ym2413 = ym2413;
        Ok(())
    }
}

/// Clean-room Sega SG-1000 emulator (`256x192`, TMS9918A, SN76489, 48 kHz PCM).
#[derive(Debug, Clone)]
pub struct Sg1000Machine {
    inner: SegaZ80Machine,
}

impl Default for Sg1000Machine {
    fn default() -> Self {
        Self::new()
    }
}

impl Sg1000Machine {
    /// Creates a new Sega SG-1000 machine in its deterministic power-on state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: SegaZ80Machine::new(SegaVariant::Sg1000),
        }
    }

    /// Returns a read-only reference to the inner Z80A CPU core.
    #[must_use]
    pub const fn cpu(&self) -> &Z80 {
        &self.inner.cpu
    }
}

impl PlatformMachine for Sg1000Machine {
    fn spec(&self) -> &PlatformSpec {
        self.inner.spec()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn load_rom(&mut self, rom: &[u8]) -> Result<(), PlatformError> {
        self.inner.load_rom(rom)
    }

    fn step_cycle(&mut self) -> Result<u32, PlatformError> {
        Ok(self.inner.run_cycles(1) as u32)
    }

    fn step_frame(&mut self) -> Result<u64, PlatformError> {
        Ok(self.inner.run_cycles(CYCLES_PER_FRAME))
    }

    fn framebuffer_rgba(&self) -> &[u8] {
        self.inner.bus.vdp.framebuffer_rgba()
    }

    fn drain_audio_i16(&mut self) -> Vec<i16> {
        self.inner.bus.psg.drain_audio()
    }

    fn set_buttons(&mut self, mask: ButtonMask) {
        self.inner.set_buttons(mask);
    }

    fn snapshot(&self) -> Vec<u8> {
        self.inner.snapshot()
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        self.inner.restore(data)
    }
}

/// Clean-room Sega Master System emulator (`256x192`, Mode 4/TMS VDP, SN76489, 48 kHz PCM).
#[derive(Debug, Clone)]
pub struct SmsMachine {
    inner: SegaZ80Machine,
}

impl Default for SmsMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl SmsMachine {
    /// Creates a new Sega Master System machine in its deterministic power-on state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: SegaZ80Machine::new(SegaVariant::Sms),
        }
    }

    /// Returns a read-only reference to the inner Z80A CPU core.
    #[must_use]
    pub const fn cpu(&self) -> &Z80 {
        &self.inner.cpu
    }

    /// Returns `true` if the currently loaded ROM carries a valid `TMR SEGA` header.
    #[must_use]
    pub const fn has_tmr_header(&self) -> bool {
        self.inner.bus.has_tmr_header
    }
}

impl PlatformMachine for SmsMachine {
    fn spec(&self) -> &PlatformSpec {
        self.inner.spec()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn load_rom(&mut self, rom: &[u8]) -> Result<(), PlatformError> {
        self.inner.load_rom(rom)
    }

    fn step_cycle(&mut self) -> Result<u32, PlatformError> {
        Ok(self.inner.run_cycles(1) as u32)
    }

    fn step_frame(&mut self) -> Result<u64, PlatformError> {
        Ok(self.inner.run_cycles(CYCLES_PER_FRAME))
    }

    fn framebuffer_rgba(&self) -> &[u8] {
        self.inner.bus.vdp.framebuffer_rgba()
    }

    fn drain_audio_i16(&mut self) -> Vec<i16> {
        self.inner.bus.psg.drain_audio()
    }

    fn set_buttons(&mut self, mask: ButtonMask) {
        self.inner.set_buttons(mask);
    }

    fn snapshot(&self) -> Vec<u8> {
        self.inner.snapshot()
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        self.inner.restore(data)
    }
}

/// Clean-room Sega Game Gear emulator (`160x144` crop, Mode 4 VDP, 12-bit CRAM, SN76489, 48 kHz PCM).
#[derive(Debug, Clone)]
pub struct GameGearMachine {
    inner: SegaZ80Machine,
}

impl Default for GameGearMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl GameGearMachine {
    /// Creates a new Sega Game Gear machine in its deterministic power-on state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: SegaZ80Machine::new(SegaVariant::GameGear),
        }
    }

    /// Returns a read-only reference to the inner Z80A CPU core.
    #[must_use]
    pub const fn cpu(&self) -> &Z80 {
        &self.inner.cpu
    }

    /// Returns `true` if the currently loaded ROM carries a valid `TMR SEGA` header.
    #[must_use]
    pub const fn has_tmr_header(&self) -> bool {
        self.inner.bus.has_tmr_header
    }
}

impl PlatformMachine for GameGearMachine {
    fn spec(&self) -> &PlatformSpec {
        self.inner.spec()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn load_rom(&mut self, rom: &[u8]) -> Result<(), PlatformError> {
        self.inner.load_rom(rom)
    }

    fn step_cycle(&mut self) -> Result<u32, PlatformError> {
        Ok(self.inner.run_cycles(1) as u32)
    }

    fn step_frame(&mut self) -> Result<u64, PlatformError> {
        Ok(self.inner.run_cycles(CYCLES_PER_FRAME))
    }

    fn framebuffer_rgba(&self) -> &[u8] {
        self.inner.bus.vdp.framebuffer_rgba()
    }

    fn drain_audio_i16(&mut self) -> Vec<i16> {
        self.inner.bus.psg.drain_audio()
    }

    fn set_buttons(&mut self, mask: ButtonMask) {
        self.inner.set_buttons(mask);
    }

    fn snapshot(&self) -> Vec<u8> {
        self.inner.snapshot()
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        self.inner.restore(data)
    }
}
