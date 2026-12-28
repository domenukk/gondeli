// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room MSX2 home computer emulator (`512x212`, V9938, AY-3-8910, 48 kHz mono PCM).
//!
//! Includes:
//! - Primary slot select (`0xA8`) + expanded secondary slot select (`0xFFFF` in slots 0 and 3).
//! - Clean-room slot 0-0 Main BIOS stub (`0x002D = 1` MSX2 ID) and slot 0-1 Sub-ROM stub
//!   (`"CD"` header + `RET` fill), with zero copyrighted bytes.
//! - Slot 1 cartridge ROM (flat 16/32/48 KiB or ASCII8 8 KiB bank-switched up to 4 MiB).
//! - Slot 3-0 128 KiB RAM memory mapper (`8` × 16 KiB pages, ports `0xFC..=0xFF`).
//! - Deterministic RP5C01 RTC (`0xB4`/`0xB5`, no wall-clock dependency).
//! - PPI `0xA8..=0xAB`, AY-3-8910 PSG `0xA0..=0xA2`, V9938 VDP `0x98..=0x9B`.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_loaders::{RomDetail, parse_msx};
use gndli_plat_sdk::{ButtonMask, PlatformError, PlatformId, PlatformMachine, PlatformSpec};

use crate::bus::BusZ80;
use crate::codec::{SnapReader, fnv1a_64, push_u16, push_u32, push_u64};
use crate::cpu::Z80;
use crate::msx::{joystick_bits, keyboard_row_bits};
use crate::psg::Ay38910;
use crate::v9938::V9938;
use crate::vdp::CYCLES_PER_FRAME;

/// Snapshot format magic bytes for [`Msx2Machine`].
pub const MSX2_SNAPSHOT_MAGIC: [u8; 4] = *b"GDM2";

const SNAPSHOT_VERSION: u8 = 1;
const BIOS_SIZE: usize = 16_384;
const PAGE_SIZE: usize = 16_384;
const BANK_SIZE: usize = 8_192;
const RAM_SEGMENTS: usize = 8; // 128 KiB
const RAM_SIZE: usize = RAM_SEGMENTS * PAGE_SIZE;
const MAX_CART_BYTES: usize = 4 * 1024 * 1024;
const H_KEYI_ADDR: usize = 0xFD9A;
const H_TIMI_ADDR: usize = 0xFD9F;

fn build_main_bios_stub(entry_addr: Option<u16>, use_header_ptr: bool) -> Vec<u8> {
    let mut bios = vec![0xC9u8; BIOS_SIZE];
    // MSX2 system ID bytes (clean-room numeric constants).
    bios[0x002B] = 0x10;
    bios[0x002C] = 0x00;
    bios[0x002D] = 0x01; // MSX2
    // 0x0000: DI; JP 0x0100.
    bios[0x0000..0x0004].copy_from_slice(&[0xF3, 0xC3, 0x00, 0x01]);
    // 0x0038: PUSH AF/BC/DE/HL; CALL 0xFD9A (H.KEYI); IN A,(0x99); LD (0xF3E7),A;
    //         CALL 0xFD9F (H.TIMI); POP HL/DE/BC/AF; EI; RETI.
    bios[0x0038..0x004E].copy_from_slice(&[
        0xF5, 0xC5, 0xD5, 0xE5, 0xCD, 0x9A, 0xFD, 0xDB, 0x99, 0x32, 0xE7, 0xF3, 0xCD, 0x9F, 0xFD,
        0xE1, 0xD1, 0xC1, 0xF1, 0xFB, 0xED, 0x4D,
    ]);
    // 0x0066: RETN.
    bios[0x0066..0x0068].copy_from_slice(&[0xED, 0x45]);
    match entry_addr {
        Some(_) if use_header_ptr => {
            // 0x0100: LD SP, 0xF380; IM 1; LD HL, (0x4002); JP (HL).
            bios[0x0100..0x0109]
                .copy_from_slice(&[0x31, 0x80, 0xF3, 0xED, 0x56, 0x2A, 0x02, 0x40, 0xE9]);
        }
        Some(addr) => {
            let bytes = addr.to_le_bytes();
            bios[0x0100..0x0109]
                .copy_from_slice(&[0x31, 0x80, 0xF3, 0xED, 0x56, 0x21, bytes[0], bytes[1], 0xE9]);
        }
        None => {
            bios[0x0100..0x0106].copy_from_slice(&[0x31, 0x80, 0xF3, 0x76, 0x18, 0xFD]);
        }
    }
    bios
}

fn build_subrom_stub() -> Vec<u8> {
    let mut sub = vec![0xC9u8; BIOS_SIZE];
    sub[0..2].copy_from_slice(b"CD");
    sub
}

/// Deterministic Ricoh RP5C01 real-time clock / CMOS register file (`0xB4`/`0xB5`).
#[derive(Debug, Clone)]
struct Rp5c01Rtc {
    reg_latch: u8,
    mode: u8,
    blocks: [[u8; 13]; 4],
    frame_ticks: u8,
}

impl Rp5c01Rtc {
    fn new() -> Self {
        Self {
            reg_latch: 0,
            mode: 0x08, // timer enabled, block 0
            blocks: [[0; 13]; 4],
            frame_ticks: 0,
        }
    }

    fn reset(&mut self) {
        *self = Self::new();
    }

    fn write_addr(&mut self, val: u8) {
        self.reg_latch = val & 0x0F;
    }

    fn read_data(&self) -> u8 {
        let reg = usize::from(self.reg_latch & 0x0F);
        match reg {
            0..=12 => self.blocks[usize::from(self.mode & 0x03)][reg] & 0x0F,
            13 => self.mode & 0x0F,
            _ => 0x0F,
        }
    }

    fn write_data(&mut self, val: u8) {
        let nibble = val & 0x0F;
        let reg = usize::from(self.reg_latch & 0x0F);
        match reg {
            0..=12 => self.blocks[usize::from(self.mode & 0x03)][reg] = nibble,
            13 => self.mode = nibble,
            15 if (nibble & 0x02) != 0 => self.frame_ticks = 0,
            _ => {}
        }
    }

    fn tick_frame(&mut self) {
        if (self.mode & 0x08) == 0 {
            return;
        }
        self.frame_ticks = self.frame_ticks.wrapping_add(1);
        if self.frame_ticks < 60 {
            return;
        }
        self.frame_ticks = 0;
        let b = &mut self.blocks[0];
        b[0] += 1;
        if b[0] >= 10 {
            b[0] = 0;
            b[1] += 1;
            if b[1] >= 6 {
                b[1] = 0;
                b[2] += 1;
                if b[2] >= 10 {
                    b[2] = 0;
                    b[3] = (b[3] + 1) % 6;
                }
            }
        }
    }

    fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&[self.reg_latch, self.mode, self.frame_ticks]);
        for block in &self.blocks {
            out.extend_from_slice(block);
        }
    }

    fn decode_from(&mut self, r: &mut SnapReader<'_>) -> Result<(), PlatformError> {
        let reg_latch = r.take_u8()? & 0x0F;
        let mode = r.take_u8()? & 0x0F;
        let frame_ticks = r.take_u8()?;
        let mut blocks = [[0u8; 13]; 4];
        for block in &mut blocks {
            r.copy_into(block)?;
            for cell in block.iter_mut() {
                *cell &= 0x0F;
            }
        }
        self.reg_latch = reg_latch;
        self.mode = mode;
        self.frame_ticks = frame_ticks;
        self.blocks = blocks;
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct Msx2Bus {
    bios: Vec<u8>,
    subrom: Vec<u8>,
    cart: Vec<u8>,
    rom_hash: u64,
    cart_banks: [u8; 4],
    cart_ascii8: bool,
    ram: Vec<u8>,
    ram_mapper: [u8; 4],
    default_ppi_a: u8,
    ppi_a: u8,
    ppi_c: u8,
    subslot: [u8; 4],
    vdp: V9938,
    psg: Ay38910,
    rtc: Rp5c01Rtc,
    buttons: ButtonMask,
}

impl Msx2Bus {
    fn new() -> Self {
        let cart = Vec::new();
        let rom_hash = fnv1a_64(&cart);
        let mut bus = Self {
            bios: build_main_bios_stub(None, false),
            subrom: build_subrom_stub(),
            cart,
            rom_hash,
            cart_banks: [0, 1, 2, 3],
            cart_ascii8: false,
            ram: vec![0u8; RAM_SIZE],
            ram_mapper: [3, 2, 1, 0],
            default_ppi_a: 0xF4,
            ppi_a: 0xF4,
            ppi_c: 0,
            subslot: [0; 4],
            vdp: V9938::new(),
            psg: Ay38910::new(),
            rtc: Rp5c01Rtc::new(),
            buttons: ButtonMask::EMPTY,
        };
        bus.reset();
        bus
    }

    fn reset(&mut self) {
        self.ram.fill(0);
        self.ram_mapper = [3, 2, 1, 0];
        // Initialize BIOS hooks H.KEYI and H.TIMI in page 3 (segment 0) to RET.
        self.ram[H_KEYI_ADDR & 0x3FFF] = 0xC9;
        self.ram[H_TIMI_ADDR & 0x3FFF] = 0xC9;
        self.ppi_a = self.default_ppi_a;
        self.ppi_c = 0;
        self.subslot = [0; 4];
        self.cart_banks = [0, 1, 2, 3];
        self.vdp.reset();
        self.psg.reset();
        self.rtc.reset();
        self.psg.set_port_a_input(joystick_bits(self.buttons));
    }

    const fn is_expanded(primary: u8) -> bool {
        primary == 0 || primary == 3
    }

    const fn primary_slot(&self, page: usize) -> u8 {
        (self.ppi_a >> (page * 2)) & 0x03
    }

    const fn secondary_slot(&self, primary: u8, page: usize) -> u8 {
        (self.subslot[primary as usize] >> (page * 2)) & 0x03
    }

    fn ram_index(&self, addr: u16) -> usize {
        let page = usize::from(addr >> 14) & 3;
        let seg = usize::from(self.ram_mapper[page]) % RAM_SEGMENTS;
        seg * PAGE_SIZE + usize::from(addr & 0x3FFF)
    }

    fn read_cart(&self, addr: u16) -> u8 {
        if self.cart.is_empty() || addr < 0x4000 {
            return 0xFF;
        }
        if self.cart_ascii8 {
            if addr >= 0xC000 {
                return 0xFF;
            }
            let region = usize::from((addr - 0x4000) >> 13) & 3;
            let bank_count = (self.cart.len() / BANK_SIZE).max(1);
            let bank = usize::from(self.cart_banks[region]) % bank_count;
            let off = usize::from(addr & 0x1FFF);
            self.cart
                .get(bank * BANK_SIZE + off)
                .copied()
                .unwrap_or(0xFF)
        } else {
            self.cart
                .get(usize::from(addr - 0x4000))
                .copied()
                .unwrap_or(0xFF)
        }
    }
}

impl BusZ80 for Msx2Bus {
    fn read_mem(&mut self, addr: u16) -> u8 {
        let page = usize::from(addr >> 14) & 3;
        let primary = self.primary_slot(page);
        if addr == 0xFFFF && Self::is_expanded(primary) {
            return !self.subslot[usize::from(primary)];
        }
        let sub = if Self::is_expanded(primary) {
            self.secondary_slot(primary, page)
        } else {
            0
        };
        match primary {
            0 => match sub {
                0 if usize::from(addr) < BIOS_SIZE => self.bios[usize::from(addr)],
                1 if usize::from(addr) < BIOS_SIZE => self.subrom[usize::from(addr)],
                _ => 0xFF,
            },
            1 => self.read_cart(addr),
            3 if sub == 0 => self.ram[self.ram_index(addr)],
            _ => 0xFF,
        }
    }

    fn write_mem(&mut self, addr: u16, val: u8) {
        let page = usize::from(addr >> 14) & 3;
        let primary = self.primary_slot(page);
        if addr == 0xFFFF && Self::is_expanded(primary) {
            self.subslot[usize::from(primary)] = val;
            return;
        }
        let sub = if Self::is_expanded(primary) {
            self.secondary_slot(primary, page)
        } else {
            0
        };
        match primary {
            1 if self.cart_ascii8 && (0x6000..=0x7FFF).contains(&addr) => {
                let region = usize::from((addr - 0x6000) >> 11) & 3;
                self.cart_banks[region] = val;
            }
            3 if sub == 0 => {
                let idx = self.ram_index(addr);
                self.ram[idx] = val;
            }
            _ => {}
        }
    }

    fn read_io(&mut self, port: u16) -> u8 {
        match port as u8 {
            0x98 => self.vdp.read_data(),
            0x99 => self.vdp.read_status(),
            0xA2 => self.psg.read_data(),
            0xA8 => self.ppi_a,
            0xA9 => keyboard_row_bits(self.buttons, self.ppi_c),
            0xAA => self.ppi_c,
            0xB5 => self.rtc.read_data(),
            0xFC..=0xFF => 0xF8 | (self.ram_mapper[usize::from((port as u8) - 0xFC)] & 0x07),
            _ => 0xFF,
        }
    }

    fn write_io(&mut self, port: u16, val: u8) {
        match port as u8 {
            0x98 => self.vdp.write_data(val),
            0x99 => self.vdp.write_control(val),
            0x9A => self.vdp.write_palette(val),
            0x9B => self.vdp.write_indirect(val),
            0xA0 => self.psg.write_addr(val),
            0xA1 => self.psg.write_data(val),
            0xA8 => self.ppi_a = val,
            0xAA => self.ppi_c = val,
            0xAB => {
                if (val & 0x80) == 0 {
                    let bit = 1u8 << ((val >> 1) & 7);
                    if (val & 1) != 0 {
                        self.ppi_c |= bit;
                    } else {
                        self.ppi_c &= !bit;
                    }
                }
            }
            0xB4 => self.rtc.write_addr(val),
            0xB5 => self.rtc.write_data(val),
            0xFC..=0xFF => {
                self.ram_mapper[usize::from((port as u8) - 0xFC)] = val & 0x07;
            }
            _ => {}
        }
    }
}

/// Clean-room MSX2 home computer emulator (`PlatformId::Msx2`, `512x212`, 48 kHz mono PCM).
#[derive(Debug, Clone)]
pub struct Msx2Machine {
    cpu: Z80,
    bus: Msx2Bus,
    cycle_debt: u16,
}

impl Default for Msx2Machine {
    fn default() -> Self {
        Self::new()
    }
}

impl Msx2Machine {
    /// Creates a new MSX2 machine in its deterministic power-on state.
    #[must_use]
    pub fn new() -> Self {
        let mut m = Self {
            cpu: Z80::new(),
            bus: Msx2Bus::new(),
            cycle_debt: 0,
        };
        m.reset();
        m
    }

    /// Reads a byte directly from the 128 KiB mapped RAM pool (`0..131_072`).
    #[must_use]
    pub fn peek_ram(&self, offset: usize) -> u8 {
        self.bus.ram[offset % RAM_SIZE]
    }

    fn run_cycles(&mut self, budget: u64) -> u64 {
        let mut remaining = budget;
        while remaining > 0 {
            if self.cycle_debt == 0 {
                let used = if self.bus.vdp.irq_pending() {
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
            if self.bus.vdp.tick_cycles(run) {
                self.bus.rtc.tick_frame();
            }
            self.bus.psg.tick_cycles(run);
        }
        budget
    }
}

impl PlatformMachine for Msx2Machine {
    fn spec(&self) -> &PlatformSpec {
        PlatformId::Msx2.spec()
    }

    fn reset(&mut self) {
        self.bus.reset();
        self.cpu.reset();
        self.cycle_debt = 0;
    }

    fn load_rom(&mut self, rom: &[u8]) -> Result<(), PlatformError> {
        if rom.is_empty() {
            return Err(PlatformError::InvalidRom(String::from("MSX2 ROM is empty")));
        }
        if rom.len() > MAX_CART_BYTES {
            return Err(PlatformError::InvalidRom(format!(
                "MSX2 ROM exceeds {MAX_CART_BYTES} bytes (got {})",
                rom.len()
            )));
        }
        let meta = parse_msx(rom).map_err(|err| PlatformError::InvalidRom(format!("{err}")))?;
        let info = match meta.detail {
            RomDetail::Msx(info) => info,
            _ => {
                return Err(PlatformError::InvalidRom(String::from(
                    "ROM header is not an MSX cartridge",
                )));
            }
        };
        let use_header_ptr = info.init_addr != 0;
        let entry = if info.init_addr != 0 {
            info.init_addr
        } else if info.statement_addr != 0 {
            info.statement_addr
        } else if info.device_addr != 0 {
            info.device_addr
        } else {
            info.text_addr
        };
        self.bus.cart_ascii8 = rom.len() >= 65_536 && rom.len().is_multiple_of(BANK_SIZE);
        self.bus.default_ppi_a = if rom.len() > PAGE_SIZE { 0xD4 } else { 0xF4 };
        self.bus.cart = rom.to_vec();
        self.bus.rom_hash = fnv1a_64(rom);
        self.bus.bios = build_main_bios_stub(Some(entry), use_header_ptr);
        self.reset();
        Ok(())
    }

    fn step_cycle(&mut self) -> Result<u32, PlatformError> {
        Ok(self.run_cycles(1) as u32)
    }

    fn step_frame(&mut self) -> Result<u64, PlatformError> {
        Ok(self.run_cycles(CYCLES_PER_FRAME))
    }

    fn framebuffer_rgba(&self) -> &[u8] {
        self.bus.vdp.framebuffer_rgba()
    }

    fn drain_audio_i16(&mut self) -> Vec<i16> {
        self.bus.psg.drain_audio()
    }

    fn set_buttons(&mut self, mask: ButtonMask) {
        self.bus.buttons = mask;
        self.bus.psg.set_port_a_input(joystick_bits(mask));
    }

    fn snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            128 + Z80::STATE_LEN + RAM_SIZE + 131_072 + self.bus.vdp.framebuffer_rgba().len(),
        );
        out.extend_from_slice(&MSX2_SNAPSHOT_MAGIC);
        out.push(SNAPSHOT_VERSION);
        push_u64(&mut out, self.bus.rom_hash);
        out.extend_from_slice(&self.cpu.encode_state());
        push_u16(&mut out, self.cycle_debt);
        out.push(self.bus.ppi_a);
        out.push(self.bus.ppi_c);
        out.extend_from_slice(&self.bus.subslot);
        out.extend_from_slice(&self.bus.ram_mapper);
        out.extend_from_slice(&self.bus.cart_banks);
        push_u32(&mut out, self.bus.buttons.bits());
        out.extend_from_slice(&self.bus.ram);
        self.bus.vdp.encode_into(&mut out);
        self.bus.psg.encode_into(&mut out);
        self.bus.rtc.encode_into(&mut out);
        out
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        let mut r = SnapReader::new(data);
        r.expect_magic(MSX2_SNAPSHOT_MAGIC)?;
        r.expect_version(SNAPSHOT_VERSION)?;
        if r.take_u64()? != self.bus.rom_hash {
            return Err(PlatformError::InvalidSnapshot("snapshot ROM hash mismatch"));
        }
        let mut next = self.clone();
        next.cpu.decode_state(r.take_slice(Z80::STATE_LEN)?)?;
        next.cycle_debt = r.take_u16()?;
        next.bus.ppi_a = r.take_u8()?;
        next.bus.ppi_c = r.take_u8()?;
        r.copy_into(&mut next.bus.subslot)?;
        r.copy_into(&mut next.bus.ram_mapper)?;
        for seg in &mut next.bus.ram_mapper {
            *seg &= 0x07;
        }
        r.copy_into(&mut next.bus.cart_banks)?;
        next.bus.buttons = ButtonMask::from_bits(r.take_u32()?);
        r.copy_into(&mut next.bus.ram)?;
        next.bus.vdp.decode_from(&mut r)?;
        next.bus.psg.decode_from(&mut r)?;
        next.bus.rtc.decode_from(&mut r)?;
        r.ensure_eof()?;
        next.bus
            .psg
            .set_port_a_input(joystick_bits(next.bus.buttons));
        *self = next;
        Ok(())
    }
}
