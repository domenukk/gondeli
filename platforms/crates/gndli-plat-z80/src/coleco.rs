// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room ColecoVision emulator (`256x192`, TMS9918A, SN76489, 48 kHz PCM).
//!
//! Includes a minimal clean-room BIOS stub at `0x0000..=0x1FFF` with zero
//! copyrighted bytes: initializes `SP = 0x73B9`, routes `0x0066` (NMI) to
//! `0x8021`, and jumps to the cartridge `start_addr` stored at `0x800A..=0x800B`.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_loaders::parse_coleco;
use gndli_plat_sdk::{ButtonMask, PlatformError, PlatformId, PlatformMachine, PlatformSpec};

use crate::bus::BusZ80;
use crate::codec::{SnapReader, fnv1a_64, push_bool, push_u16, push_u32, push_u64};
use crate::cpu::Z80;
use crate::psg::Sn76489;
use crate::vdp::{CYCLES_PER_FRAME, Vdp, VdpVariant};

const SNAPSHOT_MAGIC: [u8; 4] = *b"GDCV";
const SNAPSHOT_VERSION: u8 = 1;
const BIOS_SIZE: usize = 8_192;
const RAM_SIZE: usize = 1_024;
const MAX_CART_BYTES: usize = 32_768;

fn build_bios_stub(rom_loaded: bool) -> Vec<u8> {
    // Fill unused BIOS space with RET (0xC9) so unimplemented BIOS calls return safely.
    let mut bios = vec![0xC9u8; BIOS_SIZE];
    // 0x0000: DI; JP 0x0100 (leaves RST 0x08..=0x30 intact as RET).
    bios[0x0000..0x0004].copy_from_slice(&[0xF3, 0xC3, 0x00, 0x01]);
    // 0x0038: RETI.
    bios[0x0038..0x003A].copy_from_slice(&[0xED, 0x4D]);
    if rom_loaded {
        // 0x0066: JP 0x8021 (cartridge NMI handler vector).
        bios[0x0066..0x0069].copy_from_slice(&[0xC3, 0x21, 0x80]);
        // 0x0100: LD SP, 0x73B9; IM 1; LD HL, (0x800A); JP (HL).
        bios[0x0100..0x0109]
            .copy_from_slice(&[0x31, 0xB9, 0x73, 0xED, 0x56, 0x2A, 0x0A, 0x80, 0xE9]);
    } else {
        // 0x0066: RETN; 0x0100: LD SP, 0x73B9; HALT; JR -3.
        bios[0x0066..0x0068].copy_from_slice(&[0xED, 0x45]);
        bios[0x0100..0x0106].copy_from_slice(&[0x31, 0xB9, 0x73, 0x76, 0x18, 0xFD]);
    }
    bios
}

#[derive(Debug, Clone)]
struct ColecoBus {
    bios: Vec<u8>,
    ram: [u8; RAM_SIZE],
    cart: Vec<u8>,
    rom_hash: u64,
    vdp: Vdp,
    psg: Sn76489,
    keypad_mode: bool,
    buttons: ButtonMask,
}

impl ColecoBus {
    fn new() -> Self {
        let cart = Vec::new();
        let rom_hash = fnv1a_64(&cart);
        Self {
            bios: build_bios_stub(false),
            ram: [0u8; RAM_SIZE],
            cart,
            rom_hash,
            vdp: Vdp::new(VdpVariant::Tms9918a),
            psg: Sn76489::new(),
            keypad_mode: false,
            buttons: ButtonMask::EMPTY,
        }
    }

    fn reset(&mut self) {
        self.ram.fill(0);
        self.vdp.reset();
        self.psg.reset();
        self.keypad_mode = false;
    }

    fn read_controller_p1(&self) -> u8 {
        if !self.keypad_mode {
            let mut val = 0x7Fu8;
            if self.buttons.contains(ButtonMask::UP) {
                val &= !0x01;
            }
            if self.buttons.contains(ButtonMask::RIGHT) {
                val &= !0x02;
            }
            if self.buttons.contains(ButtonMask::DOWN) {
                val &= !0x04;
            }
            if self.buttons.contains(ButtonMask::LEFT) {
                val &= !0x08;
            }
            if self.buttons.contains(ButtonMask::A) {
                val &= !0x40;
            }
            val
        } else {
            let fire_r = if self.buttons.contains(ButtonMask::B) {
                0x00
            } else {
                0x40
            };
            let key = if self.buttons.contains(ButtonMask::START) {
                0x0D // Keypad '1'
            } else if self.buttons.contains(ButtonMask::SELECT) {
                0x09 // Keypad '*'
            } else if self.buttons.contains(ButtonMask::X) {
                0x07 // Keypad '2'
            } else if self.buttons.contains(ButtonMask::Y) {
                0x0C // Keypad '3'
            } else if self.buttons.contains(ButtonMask::L) {
                0x0A // Keypad '0'
            } else if self.buttons.contains(ButtonMask::R) {
                0x06 // Keypad '#'
            } else {
                0x0F // None pressed
            };
            fire_r | 0x30 | key
        }
    }
}

impl BusZ80 for ColecoBus {
    fn read_mem(&mut self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x1FFF => self.bios[usize::from(addr)],
            0x6000..=0x7FFF => self.ram[usize::from(addr) & (RAM_SIZE - 1)],
            0x8000..=0xFFFF => self
                .cart
                .get(usize::from(addr - 0x8000))
                .copied()
                .unwrap_or(0xFF),
            _ => 0xFF,
        }
    }

    fn write_mem(&mut self, addr: u16, val: u8) {
        if (0x6000..=0x7FFF).contains(&addr) {
            self.ram[usize::from(addr) & (RAM_SIZE - 1)] = val;
        }
    }

    fn read_io(&mut self, port: u16) -> u8 {
        let p = port as u8;
        match p {
            0xA0..=0xBF => {
                if (p & 1) == 0 {
                    self.vdp.read_data()
                } else {
                    self.vdp.read_control()
                }
            }
            0xE0..=0xFF => {
                // Bit 1 selects player 1 (0xFC/0xFE) vs player 2 (0xFD/0xFF).
                if (p & 0x02) == 0 {
                    self.read_controller_p1()
                } else {
                    0x7F
                }
            }
            _ => 0xFF,
        }
    }

    fn write_io(&mut self, port: u16, val: u8) {
        let p = port as u8;
        match p {
            0x80..=0x9F => self.keypad_mode = true,
            0xA0..=0xBF => {
                if (p & 1) == 0 {
                    self.vdp.write_data(val);
                } else {
                    self.vdp.write_control(val);
                }
            }
            0xC0..=0xDF => self.keypad_mode = false,
            0xE0..=0xFF => self.psg.write(val),
            _ => {}
        }
    }
}

/// Clean-room ColecoVision emulator (`PlatformId::ColecoVision`, `256x192`, 48 kHz PCM).
#[derive(Debug, Clone)]
pub struct ColecoVisionMachine {
    cpu: Z80,
    bus: ColecoBus,
    cycle_debt: u16,
    pending_nmi: bool,
}

impl Default for ColecoVisionMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl ColecoVisionMachine {
    /// Creates a new ColecoVision machine in its deterministic power-on state.
    #[must_use]
    pub fn new() -> Self {
        let mut m = Self {
            cpu: Z80::new(),
            bus: ColecoBus::new(),
            cycle_debt: 0,
            pending_nmi: false,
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
                let used = if self.pending_nmi {
                    self.pending_nmi = false;
                    self.cpu.trigger_nmi(&mut self.bus)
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
                self.pending_nmi = true;
            }
            self.bus.psg.tick_cycles(run);
        }
        budget
    }
}

impl PlatformMachine for ColecoVisionMachine {
    fn spec(&self) -> &PlatformSpec {
        PlatformId::ColecoVision.spec()
    }

    fn reset(&mut self) {
        self.bus.reset();
        self.cpu.reset();
        self.cycle_debt = 0;
        self.pending_nmi = false;
    }

    fn load_rom(&mut self, rom: &[u8]) -> Result<(), PlatformError> {
        if rom.is_empty() {
            return Err(PlatformError::InvalidRom(String::from(
                "ColecoVision ROM is empty",
            )));
        }
        if rom.len() > MAX_CART_BYTES {
            return Err(PlatformError::InvalidRom(format!(
                "ColecoVision ROM exceeds {MAX_CART_BYTES} bytes (got {})",
                rom.len()
            )));
        }
        let meta = parse_coleco(rom).map_err(|err| PlatformError::InvalidRom(format!("{err}")))?;
        if meta.platform != PlatformId::ColecoVision {
            return Err(PlatformError::InvalidRom(String::from(
                "ROM header is not a ColecoVision cartridge",
            )));
        }
        self.bus.cart = rom.to_vec();
        self.bus.rom_hash = fnv1a_64(rom);
        self.bus.bios = build_bios_stub(true);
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
        push_bool(&mut out, self.pending_nmi);
        push_bool(&mut out, self.bus.keypad_mode);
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
        let pending_nmi = r.take_bool()?;
        let keypad_mode = r.take_bool()?;
        let buttons = ButtonMask::from_bits(r.take_u32()?);
        let mut ram = [0u8; RAM_SIZE];
        r.copy_into(&mut ram)?;
        let mut vdp = self.bus.vdp.clone();
        vdp.decode_from(&mut r)?;
        let mut psg = self.bus.psg.clone();
        psg.decode_from(&mut r)?;
        r.ensure_eof()?;

        self.cpu = cpu;
        self.cycle_debt = cycle_debt;
        self.pending_nmi = pending_nmi;
        self.bus.keypad_mode = keypad_mode;
        self.bus.buttons = buttons;
        self.bus.ram = ram;
        self.bus.vdp = vdp;
        self.bus.psg = psg;
        Ok(())
    }
}
