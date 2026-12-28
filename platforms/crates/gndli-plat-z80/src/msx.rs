// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room MSX1 home computer emulator (`256x192`, TMS9918A, AY-3-8910, 48 kHz PCM).
//!
//! Includes a minimal clean-room slot-0 BIOS stub at `0x0000..=0x3FFF` with zero
//! copyrighted bytes: sets `SP = 0xF380`, jumps to the cartridge `init_addr` at
//! `0x4002..=0x4003`, and handles IM 1 IRQ at `0x0038` by acknowledging the VDP
//! status port (storing into `STATFL` at `0xF3E7`) and calling `H.TIMI` (`0xFD9F`,
//! initialized to `RET`).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_loaders::{RomDetail, parse_msx};
use gndli_plat_sdk::{ButtonMask, PlatformError, PlatformId, PlatformMachine, PlatformSpec};

use crate::bus::BusZ80;
use crate::codec::{SnapReader, fnv1a_64, push_u16, push_u32, push_u64};
use crate::cpu::Z80;
use crate::psg::Ay38910;
use crate::vdp::{CYCLES_PER_FRAME, Vdp, VdpVariant};

const SNAPSHOT_MAGIC: [u8; 4] = *b"GDMX";
const SNAPSHOT_VERSION: u8 = 1;
const BIOS_SIZE: usize = 16_384;
const RAM_SIZE: usize = 65_536;
const MAX_CART_BYTES: usize = 32_768;
const PAGE_SIZE: usize = 16_384;
const H_TIMI_ADDR: usize = 0xFD9F;

pub(crate) fn joystick_bits(buttons: ButtonMask) -> u8 {
    let mut joy = 0xFFu8;
    if buttons.contains(ButtonMask::UP) {
        joy &= !0x01;
    }
    if buttons.contains(ButtonMask::DOWN) {
        joy &= !0x02;
    }
    if buttons.contains(ButtonMask::LEFT) {
        joy &= !0x04;
    }
    if buttons.contains(ButtonMask::RIGHT) {
        joy &= !0x08;
    }
    if buttons.contains(ButtonMask::A) {
        joy &= !0x10;
    }
    if buttons.contains(ButtonMask::B) {
        joy &= !0x20;
    }
    joy
}

pub(crate) fn keyboard_row_bits(buttons: ButtonMask, row: u8) -> u8 {
    let mut val = 0xFFu8;
    match row & 0x0F {
        4 => {
            if buttons.contains(ButtonMask::B) {
                val &= !0x04; // 'M'
            }
        }
        7 => {
            if buttons.contains(ButtonMask::SELECT) {
                val &= !0x04; // ESC
            }
            if buttons.contains(ButtonMask::START) {
                val &= !0x80; // RET
            }
        }
        8 => {
            if buttons.contains(ButtonMask::A) {
                val &= !0x01; // SPACE
            }
            if buttons.contains(ButtonMask::LEFT) {
                val &= !0x10;
            }
            if buttons.contains(ButtonMask::UP) {
                val &= !0x20;
            }
            if buttons.contains(ButtonMask::DOWN) {
                val &= !0x40;
            }
            if buttons.contains(ButtonMask::RIGHT) {
                val &= !0x80;
            }
        }
        _ => {}
    }
    val
}

fn build_bios_stub(entry_addr: Option<u16>, use_header_ptr: bool) -> Vec<u8> {
    // Fill unused BIOS space with RET (0xC9) so unimplemented BIOS calls return safely.
    let mut bios = vec![0xC9u8; BIOS_SIZE];
    // 0x0000: DI; JP 0x0100.
    bios[0x0000..0x0004].copy_from_slice(&[0xF3, 0xC3, 0x00, 0x01]);
    // 0x0038: PUSH AF/BC/DE/HL; IN A,(0x99); LD (0xF3E7),A; CALL 0xFD9F; POP HL/DE/BC/AF; EI; RETI.
    bios[0x0038..0x004B].copy_from_slice(&[
        0xF5, 0xC5, 0xD5, 0xE5, 0xDB, 0x99, 0x32, 0xE7, 0xF3, 0xCD, 0x9F, 0xFD, 0xE1, 0xD1, 0xC1,
        0xF1, 0xFB, 0xED, 0x4D,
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
            // 0x0100: LD SP, 0xF380; IM 1; LD HL, addr; JP (HL).
            bios[0x0100..0x0109]
                .copy_from_slice(&[0x31, 0x80, 0xF3, 0xED, 0x56, 0x21, bytes[0], bytes[1], 0xE9]);
        }
        None => {
            // 0x0100: LD SP, 0xF380; HALT; JR -3.
            bios[0x0100..0x0106].copy_from_slice(&[0x31, 0x80, 0xF3, 0x76, 0x18, 0xFD]);
        }
    }
    bios
}

#[derive(Debug, Clone)]
struct MsxBus {
    bios: Vec<u8>,
    cart: Vec<u8>,
    ram: Vec<u8>,
    rom_hash: u64,
    default_ppi_a: u8,
    ppi_a: u8,
    ppi_c: u8,
    vdp: Vdp,
    psg: Ay38910,
    buttons: ButtonMask,
}

impl MsxBus {
    fn new() -> Self {
        let cart = Vec::new();
        let rom_hash = fnv1a_64(&cart);
        let mut bus = Self {
            bios: build_bios_stub(None, false),
            cart,
            ram: vec![0u8; RAM_SIZE],
            rom_hash,
            default_ppi_a: 0xF4,
            ppi_a: 0xF4,
            ppi_c: 0,
            vdp: Vdp::new(VdpVariant::Tms9918a),
            psg: Ay38910::new(),
            buttons: ButtonMask::EMPTY,
        };
        bus.reset();
        bus
    }

    fn reset(&mut self) {
        self.ram.fill(0);
        self.ram[H_TIMI_ADDR] = 0xC9; // H.TIMI starts as RET.
        self.ppi_a = self.default_ppi_a;
        self.ppi_c = 0;
        self.vdp.reset();
        self.psg.reset();
        self.sync_joystick();
    }

    fn sync_joystick(&mut self) {
        self.psg.set_port_a_input(joystick_bits(self.buttons));
    }

    fn read_keyboard_row(&self, row: u8) -> u8 {
        keyboard_row_bits(self.buttons, row)
    }

    fn slot_for_addr(&self, addr: u16) -> u8 {
        let page = (addr >> 14) & 3;
        (self.ppi_a >> (page * 2)) & 3
    }
}

impl BusZ80 for MsxBus {
    fn read_mem(&mut self, addr: u16) -> u8 {
        match self.slot_for_addr(addr) {
            0 => {
                if usize::from(addr) < BIOS_SIZE {
                    self.bios[usize::from(addr)]
                } else {
                    0xFF
                }
            }
            1 => {
                if (0x4000..=0xBFFF).contains(&addr) {
                    self.cart
                        .get(usize::from(addr - 0x4000))
                        .copied()
                        .unwrap_or(0xFF)
                } else {
                    0xFF
                }
            }
            3 => self.ram[usize::from(addr)],
            _ => 0xFF,
        }
    }

    fn write_mem(&mut self, addr: u16, val: u8) {
        if self.slot_for_addr(addr) == 3 {
            self.ram[usize::from(addr)] = val;
        }
    }

    fn read_io(&mut self, port: u16) -> u8 {
        match port as u8 {
            0x98 => self.vdp.read_data(),
            0x99 => self.vdp.read_control(),
            0xA2 => self.psg.read_data(),
            0xA8 => self.ppi_a,
            0xA9 => self.read_keyboard_row(self.ppi_c),
            0xAA => self.ppi_c,
            _ => 0xFF,
        }
    }

    fn write_io(&mut self, port: u16, val: u8) {
        match port as u8 {
            0x98 => self.vdp.write_data(val),
            0x99 => self.vdp.write_control(val),
            0xA0 => self.psg.write_addr(val),
            0xA1 => self.psg.write_data(val),
            0xA8 => self.ppi_a = val,
            0xAA => self.ppi_c = val,
            0xAB => {
                // 8255 single-bit set/reset mode on port C when bit 7 is 0.
                if (val & 0x80) == 0 {
                    let bit = 1u8 << ((val >> 1) & 7);
                    if (val & 1) != 0 {
                        self.ppi_c |= bit;
                    } else {
                        self.ppi_c &= !bit;
                    }
                }
            }
            _ => {}
        }
    }
}

/// Clean-room MSX1 home computer emulator (`PlatformId::Msx1`, `256x192`, 48 kHz PCM).
#[derive(Debug, Clone)]
pub struct Msx1Machine {
    cpu: Z80,
    bus: MsxBus,
    cycle_debt: u16,
}

impl Default for Msx1Machine {
    fn default() -> Self {
        Self::new()
    }
}

impl Msx1Machine {
    /// Creates a new MSX1 machine in its deterministic power-on state.
    #[must_use]
    pub fn new() -> Self {
        let mut m = Self {
            cpu: Z80::new(),
            bus: MsxBus::new(),
            cycle_debt: 0,
        };
        m.reset();
        m
    }

    /// Returns a read-only reference to the inner Z80A CPU core.
    #[must_use]
    pub const fn cpu(&self) -> &Z80 {
        &self.cpu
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
            let step = self.bus.vdp.tick_cycles(run);
            if step.vblank_nmi_edge {
                // MSX1 wires TMS9918A INT to maskable IRQ, polled above via irq_pending().
            }
            self.bus.psg.tick_cycles(run);
        }
        budget
    }
}

impl PlatformMachine for Msx1Machine {
    fn spec(&self) -> &PlatformSpec {
        PlatformId::Msx1.spec()
    }

    fn reset(&mut self) {
        self.bus.reset();
        self.cpu.reset();
        self.cycle_debt = 0;
    }

    fn load_rom(&mut self, rom: &[u8]) -> Result<(), PlatformError> {
        if rom.is_empty() {
            return Err(PlatformError::InvalidRom(String::from("MSX1 ROM is empty")));
        }
        if rom.len() > MAX_CART_BYTES {
            return Err(PlatformError::InvalidRom(format!(
                "MSX1 ROM exceeds {MAX_CART_BYTES} bytes (got {})",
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
        // Page 0 = slot 0 (BIOS), page 1 = slot 1 (cart), page 2 = slot 3 (RAM) for <= 16 KiB
        // cartridges or slot 1 (cart) for 32 KiB cartridges, page 3 = slot 3 (RAM).
        self.bus.default_ppi_a = if rom.len() > PAGE_SIZE { 0xD4 } else { 0xF4 };
        self.bus.cart = rom.to_vec();
        self.bus.rom_hash = fnv1a_64(rom);
        self.bus.bios = build_bios_stub(Some(entry), use_header_ptr);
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
        self.bus.sync_joystick();
    }

    fn snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            64 + Z80::STATE_LEN + RAM_SIZE + self.bus.vdp.framebuffer_rgba().len(),
        );
        out.extend_from_slice(&SNAPSHOT_MAGIC);
        out.push(SNAPSHOT_VERSION);
        push_u64(&mut out, self.bus.rom_hash);
        out.extend_from_slice(&self.cpu.encode_state());
        push_u16(&mut out, self.cycle_debt);
        out.push(self.bus.ppi_a);
        out.push(self.bus.ppi_c);
        push_u32(&mut out, self.bus.buttons.bits());
        out.extend_from_slice(&self.bus.ram);
        self.bus.vdp.encode_into(&mut out);
        self.bus.psg.encode_into(&mut out);
        out
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        let mut r = SnapReader::new(data);
        r.expect_magic(SNAPSHOT_MAGIC)?;
        r.expect_version(SNAPSHOT_VERSION)?;
        let hash = r.take_u64()?;
        if hash != self.bus.rom_hash {
            return Err(PlatformError::InvalidSnapshot("snapshot ROM hash mismatch"));
        }
        let mut cpu = self.cpu.clone();
        cpu.decode_state(r.take_slice(Z80::STATE_LEN)?)?;
        let cycle_debt = r.take_u16()?;
        let ppi_a = r.take_u8()?;
        let ppi_c = r.take_u8()?;
        let buttons = ButtonMask::from_bits(r.take_u32()?);
        let ram = r.take_slice(RAM_SIZE)?;
        let mut vdp = self.bus.vdp.clone();
        vdp.decode_from(&mut r)?;
        let mut psg = self.bus.psg.clone();
        psg.decode_from(&mut r)?;
        r.ensure_eof()?;

        self.cpu = cpu;
        self.cycle_debt = cycle_debt;
        self.bus.ppi_a = ppi_a;
        self.bus.ppi_c = ppi_c;
        self.bus.buttons = buttons;
        self.bus.ram.copy_from_slice(ram);
        self.bus.vdp = vdp;
        self.bus.psg = psg;
        self.bus.sync_joystick();
        Ok(())
    }
}
