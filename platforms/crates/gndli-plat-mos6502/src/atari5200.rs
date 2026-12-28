// SPDX-License-Identifier: MIT OR Apache-2.0
//! Full Atari 5200 SuperSystem emulator (`PlatformMaturity::Full`).
//!
//! Combines [`Mos6502`] (MOS 6502C), 16 KiB RAM (`$0000..=$3FFF`), 32 KiB cartridge
//! window (`$4000..=$BFFF`, mirroring 4/8/16/32 KiB images including two-chip 16 KiB
//! `.car` type 6), GTIA (`$C000..=$C0FF`), ANTIC (`$D400..=$D4FF`, `320x192`), POKEY
//! (`$E800..=$E8FF`, 4-channel 48 kHz mono PCM, timers/IRQ, analog pots, keypad,
//! `RANDOM` LFSR), and a minimal clean-room 2 KiB reset/NMI/IRQ trampoline at
//! `$F800..=$FFFF` with zero copyrighted BIOS bytes.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_loaders::{RomDetail, parse_atari5200_car};
use gndli_plat_sdk::{ButtonMask, PlatformError, PlatformId, PlatformMachine, PlatformSpec};

use crate::atari5200_chips::{AnticState, GtiaState, PokeyState};
use crate::bus::Bus6502;
use crate::cpu::Mos6502;
use crate::nes_mapper::{fnv1a_64, take_slice, take_u8, take_u64};

/// Snapshot format magic bytes for [`Atari5200Machine`].
pub const ATARI5200_SNAPSHOT_MAGIC: [u8; 4] = *b"GD52";

const SNAPSHOT_VERSION: u8 = 1;
const RAM_SIZE: usize = 16_384;
const BIOS_SIZE: usize = 2_048;
const BIOS_BASE: u16 = 0xF800;

/// Builds a minimal clean-room 2 KiB vector/reset trampoline for `$F800..=$FFFF`.
///
/// - `$F800` (RESET): disables IRQ/BCD, sets `SP = $FF`, jumps via `JMP ($BFFE)`
///   when the cartridge supplies a non-zero start vector, else idles at `$F860`.
/// - `$F820` (NMI): dispatches DLI (`NMIST` bit 7) to `JMP ($0206)` (`VDSLST`) and
///   VBI (pushing `A/X/Y`) to `JMP ($0202)` (`VVBLKI`, default `$F858` pop+`RTI`).
/// - `$F840` (IRQ): dispatches to `JMP ($0200)` (`VIMIRQ`, default `$F85D` `RTI`).
fn build_bios_stub() -> [u8; BIOS_SIZE] {
    let mut bios = [0x60u8; BIOS_SIZE]; // Fill unused space with RTS.
    // $F800: SEI; CLD; LDX #$FF; TXS; LDA $BFFE; ORA $BFFF; BEQ $F860; JMP ($BFFE).
    bios[0x000..0x010].copy_from_slice(&[
        0x78, 0xD8, 0xA2, 0xFF, 0x9A, 0xAD, 0xFE, 0xBF, 0x0D, 0xFF, 0xBF, 0xF0, 0x53, 0x6C, 0xFE,
        0xBF,
    ]);
    // $F820 (NMI): BIT $D40F; BPL $F828; JMP ($0206).
    bios[0x020..0x028].copy_from_slice(&[0x2C, 0x0F, 0xD4, 0x10, 0x03, 0x6C, 0x06, 0x02]);
    // $F828 (VBI): PHA; TXA; PHA; TYA; PHA; JMP ($0202).
    bios[0x028..0x030].copy_from_slice(&[0x48, 0x8A, 0x48, 0x98, 0x48, 0x6C, 0x02, 0x02]);
    // $F840 (IRQ): JMP ($0200).
    bios[0x040..0x043].copy_from_slice(&[0x6C, 0x00, 0x02]);
    // $F858 (default VVBLKI): PLA; TAY; PLA; TAX; PLA; RTI ($F85D).
    bios[0x058..0x05E].copy_from_slice(&[0x68, 0xA8, 0x68, 0xAA, 0x68, 0x40]);
    // $F860 (idle loop): NOP; JMP $F860.
    bios[0x060..0x064].copy_from_slice(&[0xEA, 0x4C, 0x60, 0xF8]);
    // Hardware 6502 vectors at $FFFA..=$FFFF.
    bios[0x7FA..0x7FC].copy_from_slice(&0xF820u16.to_le_bytes());
    bios[0x7FC..0x7FE].copy_from_slice(&0xF800u16.to_le_bytes());
    bios[0x7FE..0x800].copy_from_slice(&0xF840u16.to_le_bytes());
    bios
}

fn read_cart(rom: &[u8], two_chip_16k: bool, addr: u16) -> u8 {
    if rom.is_empty() || !(0x4000..=0xBFFF).contains(&addr) {
        return 0xFF;
    }
    let off = usize::from(addr - 0x4000);
    if two_chip_16k && rom.len() == 16_384 {
        let chip_off = off & 0x1FFF;
        if off < 0x4000 {
            rom[chip_off]
        } else {
            rom[0x2000 + chip_off]
        }
    } else {
        rom[off % rom.len()]
    }
}

#[derive(Debug, Clone)]
struct Atari5200Bus {
    ram: [u8; RAM_SIZE],
    rom: Vec<u8>,
    rom_hash: u64,
    two_chip_16k: bool,
    bios: [u8; BIOS_SIZE],
    gtia: GtiaState,
    antic: AnticState,
    pokey: PokeyState,
}

impl Atari5200Bus {
    fn new() -> Self {
        let rom = vec![0u8; 4_096];
        let rom_hash = fnv1a_64(&rom);
        let mut bus = Self {
            ram: [0u8; RAM_SIZE],
            rom,
            rom_hash,
            two_chip_16k: false,
            bios: build_bios_stub(),
            gtia: GtiaState::new(),
            antic: AnticState::new(),
            pokey: PokeyState::new(),
        };
        bus.reset();
        bus
    }

    fn reset(&mut self) {
        self.ram.fill(0);
        // Install safe default indirect OS vectors pointing into the clean-room stub.
        self.ram[0x0200..0x0202].copy_from_slice(&0xF85Du16.to_le_bytes()); // VIMIRQ -> RTI
        self.ram[0x0202..0x0204].copy_from_slice(&0xF858u16.to_le_bytes()); // VVBLKI -> pop+RTI
        self.ram[0x0204..0x0206].copy_from_slice(&0xF858u16.to_le_bytes()); // VVBLKD -> pop+RTI
        self.ram[0x0206..0x0208].copy_from_slice(&0xF85Du16.to_le_bytes()); // VDSLST -> RTI
        self.gtia.reset();
        self.antic.reset();
        self.pokey.reset();
    }

    fn peek_dma(ram: &[u8; RAM_SIZE], rom: &[u8], two_chip_16k: bool, addr: u16) -> u8 {
        match addr {
            0x0000..=0x3FFF => ram[usize::from(addr)],
            0x4000..=0xBFFF => read_cart(rom, two_chip_16k, addr),
            _ => 0xFF,
        }
    }
}

impl Bus6502 for Atari5200Bus {
    fn read(&mut self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x3FFF => self.ram[usize::from(addr)],
            0x4000..=0xBFFF => read_cart(&self.rom, self.two_chip_16k, addr),
            0xC000..=0xCFFF => self.gtia.read((addr & 0x1F) as u8, self.pokey.buttons),
            0xD400..=0xD4FF => self.antic.read((addr & 0x0F) as u8),
            0xE800..=0xEFFF => self.pokey.read((addr & 0x0F) as u8),
            BIOS_BASE..=0xFFFF => self.bios[usize::from(addr - BIOS_BASE)],
            _ => 0xFF,
        }
    }

    fn write(&mut self, addr: u16, val: u8) {
        match addr {
            0x0000..=0x3FFF => self.ram[usize::from(addr)] = val,
            0xC000..=0xCFFF => self.gtia.write((addr & 0x1F) as u8, val),
            0xD400..=0xD4FF => self.antic.write((addr & 0x0F) as u8, val),
            0xE800..=0xEFFF => self.pokey.write((addr & 0x0F) as u8, val),
            _ => {}
        }
    }
}

/// Full Atari 5200 SuperSystem emulator (`PlatformId::Atari5200`, `320x192`, 48 kHz mono PCM).
#[derive(Debug, Clone)]
pub struct Atari5200Machine {
    cpu: Mos6502,
    bus: Atari5200Bus,
    cycle_debt: u8,
}

impl Default for Atari5200Machine {
    fn default() -> Self {
        Self::new()
    }
}

impl Atari5200Machine {
    /// Creates a new Atari 5200 machine in its deterministic power-on state.
    #[must_use]
    pub fn new() -> Self {
        let mut m = Self {
            cpu: Mos6502::new(),
            bus: Atari5200Bus::new(),
            cycle_debt: 0,
        };
        m.reset();
        m
    }

    /// Reads a byte from the 16 KiB system RAM (`$0000..=$3FFF`).
    #[must_use]
    pub fn peek_ram(&self, addr: u16) -> u8 {
        self.bus.ram[usize::from(addr) & (RAM_SIZE - 1)]
    }

    fn step_one(&mut self) -> Result<u32, PlatformError> {
        self.cpu.set_irq_line(self.bus.pokey.irq_pending());
        let used = if self.bus.antic.wsync_halt {
            1
        } else {
            self.cpu.step(&mut self.bus)?
        };
        let ram = &self.bus.ram;
        let rom = &self.bus.rom;
        let two_chip = self.bus.two_chip_16k;
        let nmi = self.bus.antic.tick(used, &mut self.bus.gtia, &|a| {
            Atari5200Bus::peek_dma(ram, rom, two_chip, a)
        });
        if nmi {
            self.cpu.trigger_nmi();
        }
        self.bus.pokey.tick(used);
        self.cpu.set_irq_line(self.bus.pokey.irq_pending());
        Ok(used)
    }
}

impl PlatformMachine for Atari5200Machine {
    fn spec(&self) -> &PlatformSpec {
        PlatformId::Atari5200.spec()
    }

    fn reset(&mut self) {
        self.bus.reset();
        self.cycle_debt = 0;
        let _reset_cycles = self.cpu.reset(&mut self.bus);
    }

    fn load_rom(&mut self, rom: &[u8]) -> Result<(), PlatformError> {
        if rom.is_empty() {
            return Err(PlatformError::InvalidRom(String::from(
                "Atari 5200 ROM is empty",
            )));
        }
        let two_chip_16k: bool;
        let payload: &[u8];
        if rom.len() >= 16 && &rom[0..4] == b"CART" {
            let meta =
                parse_atari5200_car(rom).map_err(|e| PlatformError::InvalidRom(format!("{e}")))?;
            two_chip_16k = match meta.detail {
                RomDetail::Atari5200(info) => info.two_chip_16k,
                _ => false,
            };
            payload = &rom[16..];
        } else {
            two_chip_16k = false;
            payload = rom;
        }
        if !matches!(payload.len(), 4_096 | 8_192 | 16_384 | 32_768) {
            return Err(PlatformError::InvalidRom(format!(
                "Atari 5200 ROM must be 4K/8K/16K/32K, got {}",
                payload.len()
            )));
        }
        self.bus.rom = payload.to_vec();
        self.bus.rom_hash = fnv1a_64(&self.bus.rom);
        self.bus.two_chip_16k = two_chip_16k;
        self.reset();
        Ok(())
    }

    fn step_cycle(&mut self) -> Result<u32, PlatformError> {
        if self.cycle_debt > 0 {
            self.cycle_debt -= 1;
            return Ok(1);
        }
        let used = self.step_one()?;
        self.cycle_debt = used.saturating_sub(1) as u8;
        Ok(1)
    }

    fn step_frame(&mut self) -> Result<u64, PlatformError> {
        let budget = self.spec().cycles_per_frame();
        let mut remaining = budget;
        if u64::from(self.cycle_debt) >= remaining {
            self.cycle_debt -= remaining as u8;
            return Ok(budget);
        }
        remaining -= u64::from(self.cycle_debt);
        self.cycle_debt = 0;
        while remaining > 0 {
            let used = u64::from(self.step_one()?);
            if used >= remaining {
                self.cycle_debt = (used - remaining) as u8;
                break;
            }
            remaining -= used;
        }
        Ok(budget)
    }

    fn framebuffer_rgba(&self) -> &[u8] {
        &self.bus.antic.framebuffer
    }

    fn drain_audio_i16(&mut self) -> Vec<i16> {
        self.bus.pokey.drain()
    }

    fn set_buttons(&mut self, mask: ButtonMask) {
        self.bus.pokey.set_buttons(mask);
    }

    fn snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(270_000);
        out.extend_from_slice(&ATARI5200_SNAPSHOT_MAGIC);
        out.push(SNAPSHOT_VERSION);
        out.extend_from_slice(&self.bus.rom_hash.to_le_bytes());
        out.push(u8::from(self.bus.two_chip_16k));
        out.extend_from_slice(&self.cpu.encode_state());
        out.push(self.cycle_debt);
        out.extend_from_slice(&self.bus.ram);
        self.bus.gtia.encode(&mut out);
        self.bus.antic.encode(&mut out);
        self.bus.pokey.encode(&mut out);
        out
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        let mut pos = 0usize;
        if take_slice(data, &mut pos, 4)? != ATARI5200_SNAPSHOT_MAGIC {
            return Err(PlatformError::InvalidSnapshot(
                "Atari 5200 snapshot magic mismatch",
            ));
        }
        if take_u8(data, &mut pos)? != SNAPSHOT_VERSION {
            return Err(PlatformError::InvalidSnapshot(
                "unsupported Atari 5200 snapshot version",
            ));
        }
        if take_u64(data, &mut pos)? != self.bus.rom_hash {
            return Err(PlatformError::InvalidSnapshot(
                "Atari 5200 ROM hash mismatch",
            ));
        }
        let two_chip = match take_u8(data, &mut pos)? {
            0 => false,
            1 => true,
            _ => {
                return Err(PlatformError::InvalidSnapshot(
                    "invalid Atari 5200 mapping flag",
                ));
            }
        };
        if two_chip != self.bus.two_chip_16k {
            return Err(PlatformError::InvalidSnapshot(
                "Atari 5200 mapping layout mismatch",
            ));
        }
        let mut next = self.clone();
        next.decode_payload(data, pos)?;
        *self = next;
        Ok(())
    }
}

impl Atari5200Machine {
    fn decode_payload(&mut self, data: &[u8], mut pos: usize) -> Result<(), PlatformError> {
        self.cpu
            .decode_state(take_slice(data, &mut pos, Mos6502::STATE_LEN)?)?;
        self.cycle_debt = take_u8(data, &mut pos)?;
        self.bus
            .ram
            .copy_from_slice(take_slice(data, &mut pos, RAM_SIZE)?);
        self.bus.gtia.decode(data, &mut pos)?;
        self.bus.antic.decode(data, &mut pos)?;
        self.bus.pokey.decode(data, &mut pos)?;
        if pos != data.len() {
            return Err(PlatformError::InvalidSnapshot(
                "trailing Atari 5200 snapshot bytes",
            ));
        }
        Ok(())
    }
}
