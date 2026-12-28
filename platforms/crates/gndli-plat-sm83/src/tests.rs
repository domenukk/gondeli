// SPDX-License-Identifier: MIT OR Apache-2.0
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::{ButtonMask, MAX_GDAU_SAMPLES, PlatformError, PlatformId, PlatformMachine};

use crate::{
    BASE_CYCLE_TABLE, CB_CYCLE_TABLE, DmgCoreMachine, FlatBus, GameBoyMachine, Sm83, flag, irq,
};

const DMG_SHADE_0: [u8; 4] = [0xE0, 0xF8, 0xD0, 0xFF];
const DMG_SHADE_1: [u8; 4] = [0x88, 0xC0, 0x70, 0xFF];
const DMG_SHADE_2: [u8; 4] = [0x34, 0x68, 0x56, 0xFF];
const DMG_SHADE_3: [u8; 4] = [0x08, 0x18, 0x20, 0xFF];

struct SubResult {
    diff: u8,
    borrow: bool,
}

fn pixel(m: &GameBoyMachine, x: usize, y: usize) -> [u8; 4] {
    let fb = m.framebuffer_rgba();
    let off = (y * 160 + x) * 4;
    [fb[off], fb[off + 1], fb[off + 2], fb[off + 3]]
}

fn load_prog(rom: &mut [u8], addr: usize, code: &[u8]) {
    rom[addr..addr + code.len()].copy_from_slice(code);
}

/// Tiny SM83 bytecode emitter to keep synthetic ROM tests readable and exact.
struct Asm {
    bytes: Vec<u8>,
}

impl Asm {
    fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    fn emit(&mut self, slice: &[u8]) {
        self.bytes.extend_from_slice(slice);
    }

    fn ld_a(&mut self, val: u8) {
        self.emit(&[0x3E, val]);
    }

    fn ldh_to(&mut self, off: u8, val: u8) {
        self.emit(&[0x3E, val, 0xE0, off]);
    }

    fn st_a(&mut self, addr: u16) {
        let [lo, hi] = addr.to_le_bytes();
        self.emit(&[0xEA, lo, hi]);
    }

    fn ld_a_from(&mut self, addr: u16) {
        let [lo, hi] = addr.to_le_bytes();
        self.emit(&[0xFA, lo, hi]);
    }

    fn write_u8(&mut self, addr: u16, val: u8) {
        self.ld_a(val);
        self.st_a(addr);
    }

    fn write_bytes(&mut self, start: u16, data: &[u8]) {
        let [lo, hi] = start.to_le_bytes();
        self.emit(&[0x21, lo, hi]); // LD HL, start
        for &b in data {
            self.emit(&[0x36, b, 0x23]); // LD (HL), b; INC HL
        }
    }

    fn fill_tile(&mut self, tile_addr: u16, lo: u8, hi: u8) {
        let [a_lo, a_hi] = tile_addr.to_le_bytes();
        self.emit(&[0x21, a_lo, a_hi]); // LD HL, tile_addr
        self.emit(&[0x06, 8]); // LD B, 8
        self.emit(&[0x36, lo, 0x23, 0x36, hi, 0x23, 0x05, 0x20, 0xF7]);
    }

    fn halt_loop(&mut self) {
        self.emit(&[0x76, 0x18, 0xFD]); // HALT; JR -3
    }

    fn halt(&mut self) {
        self.emit(&[0x76]);
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

#[test]
fn cycle_tables_cover_245_base_and_256_cb_opcodes() {
    assert_eq!(BASE_CYCLE_TABLE.implemented_count(), 245);
    assert!(BASE_CYCLE_TABLE.is_non_flat());
    assert_eq!(CB_CYCLE_TABLE.implemented_count(), 256);
    assert!(CB_CYCLE_TABLE.is_non_flat());
    assert_eq!(CB_CYCLE_TABLE.base(0x46), 12); // BIT 0, (HL)
    assert_eq!(CB_CYCLE_TABLE.base(0x86), 16); // RES 0, (HL)
    assert_eq!(CB_CYCLE_TABLE.base(0xC6), 16); // SET 0, (HL)
    assert_eq!(CB_CYCLE_TABLE.base(0x00), 8); // RLC B
}

#[test]
fn illegal_base_opcodes_are_rejected() {
    let illegal = [
        0xD3, 0xDB, 0xDD, 0xE3, 0xE4, 0xEB, 0xEC, 0xED, 0xF4, 0xFC, 0xFD,
    ];
    for op in illegal {
        let mut bus = FlatBus::new();
        bus.load(0x0100, &[op]);
        let mut cpu = Sm83::new();
        assert_eq!(
            cpu.step(&mut bus),
            Err(PlatformError::InvalidOpcode {
                pc: 0x0100,
                opcode: u16::from(op)
            })
        );
    }
}

#[test]
fn exhaustive_valid_bcd_daa_add_and_sub() {
    let mut bus = FlatBus::new();
    let mut cpu = Sm83::new();
    for a_dec in 0..100u8 {
        for b_dec in 0..100u8 {
            let a_bcd = ((a_dec / 10) << 4) | (a_dec % 10);
            let b_bcd = ((b_dec / 10) << 4) | (b_dec % 10);
            bus.load(0x0200, &[0xC6, b_bcd, 0x27]);
            cpu.reset();
            cpu.pc = 0x0200;
            cpu.a = a_bcd;
            cpu.step(&mut bus).expect("add");
            cpu.step(&mut bus).expect("daa");
            let sum = a_dec + b_dec;
            let exp_add = (((sum % 100) / 10) << 4) | (sum % 10);
            assert_eq!(cpu.a, exp_add, "ADD DAA {a_dec} + {b_dec}");
            assert_eq!(cpu.get_flag(flag::C), sum >= 100);
            assert_eq!(cpu.get_flag(flag::Z), exp_add == 0);
            assert!(!cpu.get_flag(flag::H));

            bus.load(0x0200, &[0xD6, b_bcd, 0x27]);
            cpu.reset();
            cpu.pc = 0x0200;
            cpu.a = a_bcd;
            cpu.step(&mut bus).expect("sub");
            cpu.step(&mut bus).expect("daa");
            let sub = if a_dec >= b_dec {
                SubResult {
                    diff: a_dec - b_dec,
                    borrow: false,
                }
            } else {
                SubResult {
                    diff: 100 + a_dec - b_dec,
                    borrow: true,
                }
            };
            let exp_sub = ((sub.diff / 10) << 4) | (sub.diff % 10);
            assert_eq!(cpu.a, exp_sub, "SUB DAA {a_dec} - {b_dec}");
            assert_eq!(cpu.get_flag(flag::C), sub.borrow);
            assert_eq!(cpu.get_flag(flag::Z), exp_sub == 0);
            assert!(!cpu.get_flag(flag::H));
        }
    }
}

#[test]
fn rlca_vs_cb_rlc_and_pop_af_mask_and_sp_signed() {
    let mut bus = FlatBus::new();
    bus.load(
        0x0100,
        &[
            0x3E, 0x00, 0x07, 0xCB, 0x07, 0x01, 0xFF, 0xAB, 0xC5, 0xF1, 0x31, 0x0F, 0x10, 0xE8,
            0x01, 0xF8, 0xFF,
        ],
    );
    let mut cpu = Sm83::new();
    cpu.step(&mut bus).expect("ld a");
    assert_eq!(cpu.step(&mut bus).expect("rlca"), 4);
    assert!(!cpu.get_flag(flag::Z));
    assert_eq!(cpu.step(&mut bus).expect("cb rlc a"), 8);
    assert!(cpu.get_flag(flag::Z));
    cpu.step(&mut bus).expect("ld bc");
    cpu.step(&mut bus).expect("push bc");
    cpu.step(&mut bus).expect("pop af");
    assert_eq!(cpu.af(), 0xABF0);
    cpu.step(&mut bus).expect("ld sp");
    assert_eq!(cpu.step(&mut bus).expect("add sp"), 16);
    assert_eq!(cpu.sp, 0x1010);
    assert!(cpu.get_flag(flag::H) && !cpu.get_flag(flag::C) && !cpu.get_flag(flag::Z));
    assert_eq!(cpu.step(&mut bus).expect("ld hl sp+e8"), 12);
    assert_eq!(cpu.hl(), 0x100F);
    assert!(!cpu.get_flag(flag::H) && cpu.get_flag(flag::C));
}

#[test]
fn ei_delay_halt_wake_and_interrupt_dispatch() {
    let mut bus = FlatBus::new();
    bus.load(0x0100, &[0xFB, 0x04, 0x00]);
    bus.load(0x0040, &[0x0C, 0xD9]);
    bus.load(0xFFFF, &[irq::VBLANK | irq::TIMER]);
    bus.load(0xFF0F, &[irq::VBLANK | irq::TIMER]);

    let mut cpu = Sm83::new();
    cpu.b = 0;
    cpu.c = 0;
    cpu.step(&mut bus).expect("ei");
    assert!(!cpu.ime);
    cpu.step(&mut bus).expect("inc b before irq");
    assert_eq!(cpu.b, 1);
    assert!(cpu.ime);
    assert_eq!(cpu.step(&mut bus).expect("irq service"), 20);
    assert_eq!(cpu.pc, 0x0040);
    assert!(!cpu.ime);
    cpu.step(&mut bus).expect("inc c");
    assert_eq!(cpu.c, 1);
    assert_eq!(cpu.step(&mut bus).expect("reti"), 16);
    assert!(cpu.ime);
    bus.load(0xFF0F, &[0]);
    cpu.ime = false;
    cpu.pc = 0x0200;
    bus.load(0x0200, &[0x76, 0x14]);
    cpu.d = 0;
    cpu.step(&mut bus).expect("halt");
    assert!(cpu.halted);
    assert_eq!(cpu.step(&mut bus).expect("halted idle"), 4);
    assert_eq!(cpu.d, 0);
    bus.load(0xFF0F, &[irq::TIMER]);
    cpu.step(&mut bus).expect("wake and run inc d");
    assert!(!cpu.halted);
    assert_eq!(cpu.d, 1);
}

#[test]
fn dmg_harness_serial_output_joypad_and_snapshot() {
    let mut rom = vec![0u8; 0x8000];
    let prog: &[u8] = &[
        0x3E, b'O', 0xE0, 0x01, 0x3E, 0x81, 0xE0, 0x02, 0x3E, b'K', 0xE0, 0x01, 0x3E, 0x81, 0xE0,
        0x02, 0x3E, 0x42, 0xEA, 0x00, 0xC0, 0x3E, 0x10, 0xE0, 0x00, 0xF0, 0x00, 0xEA, 0x01, 0xC0,
        0x76,
    ];
    load_prog(&mut rom, 0x0100, prog);

    let mut m = DmgCoreMachine::new();
    m.load_rom(&rom).expect("load dmg");
    m.set_buttons(ButtonMask::EMPTY.with(ButtonMask::A, true));
    let cycles = m.step_frame().expect("frame");
    assert_eq!(cycles, 70_224);
    assert_eq!(m.serial_output(), b"OK");
    assert_eq!(m.peek_wram(0x00), 0x42);
    assert_eq!(m.peek_wram(0x01) & 0x01, 0);

    let snap = m.snapshot();
    m.reset();
    assert_eq!(m.peek_wram(0x00), 0);
    m.restore(&snap).expect("restore");
    assert_eq!(m.peek_wram(0x00), 0x42);
    assert_eq!(m.serial_output(), b"OK");

    // Reject unsupported cartridge mapper (0x20 = MBC6).
    rom[0x0147] = 0x20;
    assert_eq!(
        m.load_rom(&rom),
        Err(PlatformError::UnsupportedMapper(0x20))
    );
}

#[test]
fn cb_hl_timings_ei_di_override_and_conditional_cycles() {
    let mut bus = FlatBus::new();
    bus.load(0xC000, &[0x81]);
    bus.load(
        0x0100,
        &[
            0x21, 0x00, 0xC0, 0xCB, 0x7E, 0xCB, 0x36, 0xCB, 0x26, 0xCB, 0x2E, 0xCB, 0x3E, 0xCB,
            0x86, 0xCB, 0xC6, 0xFB, 0xF3, 0x08, 0x10, 0xC0, 0xC4, 0x00, 0x02,
        ],
    );
    bus.load(0x0200, &[0xC8, 0xC0]);
    let mut cpu = Sm83::new();
    cpu.step(&mut bus).expect("ld hl");
    assert_eq!(cpu.step(&mut bus).expect("bit (hl)"), 12);
    assert!(!cpu.get_flag(flag::Z) && cpu.get_flag(flag::H));
    assert_eq!(cpu.step(&mut bus).expect("swap (hl)"), 16);
    assert_eq!(bus.peek(0xC000), 0x18);
    assert_eq!(cpu.step(&mut bus).expect("sla (hl)"), 16);
    assert_eq!(bus.peek(0xC000), 0x30);
    assert_eq!(cpu.step(&mut bus).expect("sra (hl)"), 16);
    assert_eq!(cpu.step(&mut bus).expect("srl (hl)"), 16);
    assert_eq!(bus.peek(0xC000), 0x0C);
    assert_eq!(cpu.step(&mut bus).expect("res (hl)"), 16);
    assert_eq!(cpu.step(&mut bus).expect("set (hl)"), 16);
    assert_eq!(bus.peek(0xC000), 0x0D);
    cpu.step(&mut bus).expect("ei");
    cpu.step(&mut bus).expect("di");
    assert!(!cpu.ime);
    assert_eq!(cpu.step(&mut bus).expect("ld (a16), sp"), 20);
    assert_eq!(
        u16::from_le_bytes([bus.peek(0xC010), bus.peek(0xC011)]),
        0xFFFE
    );
    assert_eq!(cpu.step(&mut bus).expect("call nz taken"), 24);
    assert_eq!(cpu.step(&mut bus).expect("ret z not taken"), 8);
    assert_eq!(cpu.step(&mut bus).expect("ret nz taken"), 20);
}

#[test]
fn ppu_dmg_bg_window_and_obj_rendering() {
    let mut rom = vec![0u8; 0x8000];
    let mut a = Asm::new();
    // Disable LCD while populating VRAM/OAM cleanly.
    a.ldh_to(0x40, 0x00);
    // Tile 1 = color 1, Tile 2 = color 2, Tile 3 = color 3, Tile 4 = left-half color 3.
    a.fill_tile(0x8010, 0xFF, 0x00);
    a.fill_tile(0x8020, 0x00, 0xFF);
    a.fill_tile(0x8030, 0xFF, 0xFF);
    a.fill_tile(0x8040, 0xF0, 0xF0);
    // BG tiles (0,0) and (1,0) = tile 1; (5,2) = tile 1 (behind-BG test).
    a.write_u8(0x9800, 1);
    a.write_u8(0x9801, 1);
    a.write_u8(0x9800 + 2 * 32 + 5, 1);
    // Window map at 0x9C00: tile (0,0) = tile 2.
    a.write_u8(0x9C00, 2);
    // Palettes: BGP=0xE4, OBP0=0xE4, OBP1=0x1B (inverted).
    a.ldh_to(0x47, 0xE4);
    a.ldh_to(0x48, 0xE4);
    a.ldh_to(0x49, 0x1B);
    // Window at screen (16, 16) -> WY=16, WX=23.
    a.ldh_to(0x4A, 16);
    a.ldh_to(0x4B, 23);
    // Sprite 0: screen (40, 0), tile 3, OBP0, front.
    a.write_bytes(0xFE00, &[16, 48, 3, 0x00]);
    // Sprite 1: screen (8, 0), tile 3, behind non-zero BG -> hidden by BG tile 1.
    a.write_bytes(0xFE04, &[16, 16, 3, 0x80]);
    // Sprite 2: screen (64, 0), tile 3, behind BG color 0 -> visible!
    a.write_bytes(0xFE08, &[16, 72, 3, 0x80]);
    // Sprite 3: screen (80, 0), tile 4, H-flip -> right half opaque, left transparent.
    a.write_bytes(0xFE0C, &[16, 88, 4, 0x20]);
    // Sprite 4: screen (96, 0), tile 1, OBP1 -> color 1 maps to shade 2.
    a.write_bytes(0xFE10, &[16, 104, 1, 0x10]);
    // 12 sprites on scanline y=40 (OAM 5..16): only first 10 should draw!
    for i in 0..12u8 {
        let oam_addr = 0xFE00 + u16::from(5 + i) * 4;
        a.write_bytes(oam_addr, &[16 + 40, 8 + i * 10, 3, 0x00]);
    }
    // Turn on LCD: bit7=on, bit6=win map 0x9C00, bit5=win on, bit4=unsigned, bit1=OBJ, bit0=BG.
    a.ldh_to(0x40, 0xF3);
    a.halt();
    load_prog(&mut rom, 0x0200, &a.finish());
    load_prog(&mut rom, 0x0100, &[0xC3, 0x00, 0x02]); // JP 0x0200

    let mut m = GameBoyMachine::new();
    m.load_rom(&rom).expect("load");
    m.step_frame().expect("frame 1");

    assert_eq!(pixel(&m, 0, 0), DMG_SHADE_1); // BG tile 1
    assert_eq!(pixel(&m, 24, 0), DMG_SHADE_0); // BG tile 0
    assert_eq!(pixel(&m, 16, 16), DMG_SHADE_2); // Window tile 2
    assert_eq!(pixel(&m, 15, 16), DMG_SHADE_0); // Just left of window
    assert_eq!(pixel(&m, 40, 0), DMG_SHADE_3); // Sprite 0
    assert_eq!(pixel(&m, 8, 0), DMG_SHADE_1); // Sprite 1 hidden behind BG color 1
    assert_eq!(pixel(&m, 64, 0), DMG_SHADE_3); // Sprite 2 visible over BG color 0
    assert_eq!(pixel(&m, 80, 0), DMG_SHADE_0); // Sprite 3 H-flipped left (transparent)
    assert_eq!(pixel(&m, 87, 0), DMG_SHADE_3); // Sprite 3 H-flipped right (opaque)
    assert_eq!(pixel(&m, 96, 0), DMG_SHADE_2); // Sprite 4 OBP1
    for i in 0..10usize {
        assert_eq!(pixel(&m, i * 10, 40), DMG_SHADE_3, "sprite {i} visible");
    }
    assert_eq!(pixel(&m, 100, 40), DMG_SHADE_0, "11th sprite clipped");
    assert_eq!(pixel(&m, 110, 40), DMG_SHADE_0, "12th sprite clipped");
}

#[test]
fn ppu_8x16_vflip_and_oam_dma() {
    let mut rom = vec![0u8; 0x8000];
    let mut a = Asm::new();
    a.ldh_to(0x40, 0x00);
    // Tile 2 top pair = color 3, Tile 3 bottom pair = color 0 (default).
    a.fill_tile(0x8020, 0xFF, 0xFF);
    a.ldh_to(0x47, 0xE4);
    a.ldh_to(0x48, 0xE4);
    // Populate OAM shadow buffer at 0xC100: sprite at (20, 20), tile 3 (masked to 2), V-flip.
    a.write_bytes(0xC100, &[16 + 20, 8 + 20, 3, 0x40]);
    a.write_u8(0xC19F, 0xAB); // Last byte of 160-byte DMA
    // Trigger OAM DMA from 0xC100.
    a.ldh_to(0x46, 0xC1);
    // Read back 0xFE9F -> 0xC000.
    a.ld_a_from(0xFE9F);
    a.st_a(0xC000);
    // Enable LCD + 8x16 sprites (bit 2) + OBJ + BG.
    a.ldh_to(0x40, 0x97);
    a.halt();
    load_prog(&mut rom, 0x0200, &a.finish());
    load_prog(&mut rom, 0x0100, &[0xC3, 0x00, 0x02]);

    let mut m = GameBoyMachine::new();
    m.load_rom(&rom).expect("load");
    m.step_frame().expect("frame");
    assert_eq!(m.peek_wram(0x00), 0xAB);
    // Because of V-flip on 8x16, top 8 rows (20..27) come from tile 3 (transparent),
    // bottom 8 rows (28..35) come from tile 2 (color 3).
    assert_eq!(pixel(&m, 20, 20), DMG_SHADE_0);
    assert_eq!(pixel(&m, 20, 28), DMG_SHADE_3);
}

#[test]
fn ppu_vblank_and_stat_irqs() {
    let mut rom = vec![0u8; 0x8000];
    // VBlank ISR at 0x0040: increment 0xC000; RETI.
    load_prog(&mut rom, 0x0040, &[0x21, 0x00, 0xC0, 0x34, 0xD9]);
    // STAT ISR at 0x0048: increment 0xC001; RETI.
    load_prog(&mut rom, 0x0048, &[0x21, 0x01, 0xC0, 0x34, 0xD9]);

    let mut a = Asm::new();
    a.ldh_to(0x45, 50); // LYC = 50
    a.ldh_to(0x41, 0x40); // STAT: LYC=LY IRQ
    a.ldh_to(0x0F, 0x00); // Clear IF
    a.ldh_to(0xFF, irq::VBLANK | irq::STAT);
    a.emit(&[0xFB]); // EI
    a.halt_loop();
    load_prog(&mut rom, 0x0100, &a.finish());

    let mut m = GameBoyMachine::new();
    m.load_rom(&rom).expect("load");
    for _ in 0..3 {
        m.step_frame().expect("frame");
    }
    assert_eq!(m.peek_wram(0x00), 3);
    assert_eq!(m.peek_wram(0x01), 3);

    // Also test Mode 0 (HBlank), Mode 1 (VBlank), and Mode 2 (OAM) STAT IRQs.
    let mut rom2 = vec![0u8; 0x8000];
    load_prog(&mut rom2, 0x0048, &[0x21, 0x00, 0xC0, 0x34, 0xD9]);
    let mut a2 = Asm::new();
    a2.ldh_to(0x41, 0x08); // Mode 0 HBlank
    a2.ldh_to(0x0F, 0x00);
    a2.ldh_to(0xFF, irq::STAT);
    a2.emit(&[0xFB]);
    a2.halt_loop();
    load_prog(&mut rom2, 0x0100, &a2.finish());
    m.load_rom(&rom2).expect("load hblank");
    m.step_frame().expect("hblank frame");
    assert_eq!(m.peek_wram(0x00), 144);

    // Mode 2 (OAM) fires 144 times/frame; Mode 1 (VBlank) fires once/frame.
    let mut rom3 = vec![0u8; 0x8000];
    load_prog(&mut rom3, 0x0048, &[0x21, 0x00, 0xC0, 0x34, 0xD9]);
    let mut a3 = Asm::new();
    a3.ldh_to(0x0F, 0x00);
    a3.ldh_to(0x41, 0x20); // Mode 2 OAM (includes line 0 already in mode 2)
    a3.ldh_to(0xFF, irq::STAT);
    a3.emit(&[0xFB]);
    a3.halt_loop();
    load_prog(&mut rom3, 0x0100, &a3.finish());
    m.load_rom(&rom3).expect("load oam irq");
    m.step_frame().expect("oam irq frame");
    assert_eq!(m.peek_wram(0x00), 144);

    let mut rom4 = vec![0u8; 0x8000];
    load_prog(&mut rom4, 0x0048, &[0x21, 0x00, 0xC0, 0x34, 0xD9]);
    let mut a4 = Asm::new();
    a4.ldh_to(0x41, 0x10); // Mode 1 VBlank STAT
    a4.ldh_to(0x0F, 0x00);
    a4.ldh_to(0xFF, irq::STAT);
    a4.emit(&[0xFB]);
    a4.halt_loop();
    load_prog(&mut rom4, 0x0100, &a4.finish());
    m.load_rom(&rom4).expect("load vblank stat");
    m.step_frame().expect("vblank stat frame");
    assert_eq!(m.peek_wram(0x00), 1);
}

#[test]
fn timer_div_tima_tma_and_irq() {
    let mut rom = vec![0u8; 0x8000];
    // Timer ISR at 0x0050: INC BC; RETI (counts overflows without 8-bit wrap).
    load_prog(&mut rom, 0x0050, &[0x03, 0xD9]);
    let mut a = Asm::new();
    a.emit(&[0x01, 0x00, 0x00]); // LD BC, 0
    a.ldh_to(0x04, 0x00); // Reset DIV
    a.emit(&[0xF0, 0x04]); // Read DIV immediately -> should be 0
    a.st_a(0xC000);
    a.ldh_to(0x06, 0x00); // TMA = 0
    a.ldh_to(0x05, 0x00); // TIMA = 0
    a.ldh_to(0x07, 0x05); // TAC = enable + 262,144 Hz (16 T-cycles/tick -> overflow every 4096 T)
    a.ldh_to(0x0F, 0x00);
    a.ldh_to(0xFF, irq::TIMER);
    a.emit(&[0xFB]); // EI
    a.halt_loop();
    load_prog(&mut rom, 0x0100, &a.finish());

    let mut m = GameBoyMachine::new();
    m.load_rom(&rom).expect("load");
    m.step_frame().expect("frame");
    assert_eq!(m.peek_wram(0x00), 0);
    // 70,224 / 4,096 = 17 overflows.
    assert_eq!(m.cpu().bc(), 17);
}

#[test]
fn apu_generates_non_silent_pcm_for_all_channels() {
    // Silent ROM first.
    let mut silent_rom = vec![0u8; 0x8000];
    load_prog(&mut silent_rom, 0x0100, &[0x76]);
    let mut m = GameBoyMachine::new();
    m.load_rom(&silent_rom).expect("load silent");
    m.step_frame().expect("frame");
    let silent = m.drain_audio_i16();
    assert!((800..=810).contains(&silent.len()));
    assert!(silent.iter().all(|&s| s == 0));

    // CH1 pulse + sweep.
    let mut a1 = Asm::new();
    a1.ldh_to(0x26, 0x80);
    a1.ldh_to(0x24, 0x77);
    a1.ldh_to(0x25, 0xFF);
    a1.ldh_to(0x10, 0x19); // downward sweep (period 1, shift 1)
    a1.ldh_to(0x11, 0x80); // 50% duty
    a1.ldh_to(0x12, 0xF0); // vol 15, no fade
    a1.ldh_to(0x13, 0x00);
    a1.ldh_to(0x14, 0x86); // trigger, freq 0x600
    a1.halt();

    // CH2 pulse.
    let mut a2 = Asm::new();
    a2.ldh_to(0x26, 0x80);
    a2.ldh_to(0x24, 0x77);
    a2.ldh_to(0x25, 0xFF);
    a2.ldh_to(0x16, 0x80);
    a2.ldh_to(0x17, 0xF0);
    a2.ldh_to(0x18, 0x00);
    a2.ldh_to(0x19, 0x86);
    a2.halt();

    // CH3 wave RAM.
    let mut a3 = Asm::new();
    a3.ldh_to(0x26, 0x80);
    a3.ldh_to(0x24, 0x77);
    a3.ldh_to(0x25, 0xFF);
    a3.ldh_to(0x1A, 0x80); // DAC on
    a3.write_bytes(0xFF30, &[0xF0; 16]);
    a3.ldh_to(0x1C, 0x20); // 100% volume
    a3.ldh_to(0x1D, 0x00);
    a3.ldh_to(0x1E, 0x86); // trigger
    a3.halt();

    // CH4 LFSR noise.
    let mut a4 = Asm::new();
    a4.ldh_to(0x26, 0x80);
    a4.ldh_to(0x24, 0x77);
    a4.ldh_to(0x25, 0xFF);
    a4.ldh_to(0x21, 0xF0);
    a4.ldh_to(0x22, 0x31);
    a4.ldh_to(0x23, 0x80); // trigger
    a4.halt();

    let progs = [a1.finish(), a2.finish(), a3.finish(), a4.finish()];
    for (idx, prog) in progs.iter().enumerate() {
        let mut rom = vec![0u8; 0x8000];
        load_prog(&mut rom, 0x0200, prog);
        load_prog(&mut rom, 0x0100, &[0xC3, 0x00, 0x02]);
        m.load_rom(&rom).expect("load ch");
        m.step_frame().expect("frame");
        let pcm = m.drain_audio_i16();
        assert!((800..=810).contains(&pcm.len()));
        assert!(pcm.len() <= MAX_GDAU_SAMPLES);
        let has_pos = pcm.iter().any(|&s| s > 0);
        let has_neg = pcm.iter().any(|&s| s < 0);
        assert!(has_pos && has_neg, "channel {} should oscillate", idx + 1);
    }

    // Powering off APU silences output and reports 0x70 on NR52.
    let mut a_off = Asm::new();
    a_off.ldh_to(0x26, 0x00);
    a_off.emit(&[0xF0, 0x26]);
    a_off.st_a(0xC000);
    a_off.halt();
    let mut rom_off = vec![0u8; 0x8000];
    load_prog(&mut rom_off, 0x0100, &a_off.finish());
    m.load_rom(&rom_off).expect("load off");
    m.step_frame().expect("frame");
    assert_eq!(m.peek_wram(0x00), 0x70);
    assert!(m.drain_audio_i16().iter().all(|&s| s == 0));
}

#[test]
fn mbc0_mbc1_mbc3_rtc_and_mbc5_banking() {
    let mut m = GameBoyMachine::new();

    // Small ROM (< 32 KiB) zero-padding and ROM size bounds.
    let mut tiny = vec![0u8; 512];
    tiny[0x0100] = 0x76;
    m.load_rom(&tiny).expect("tiny ROM padded");
    assert!(m.load_rom(&[]).is_err());
    let oversized = vec![0u8; 8 * 1024 * 1024 + 1];
    assert!(m.load_rom(&oversized).is_err());

    // MBC1 (0x03): 8 ROM banks (128 KiB), 4 RAM banks (32 KiB).
    let mut mbc1 = vec![0u8; 8 * 16_384];
    mbc1[0x0147] = 0x03;
    mbc1[0x0149] = 0x03;
    for bank in 0..8usize {
        mbc1[bank * 16_384] = (0xA0 + bank) as u8;
    }
    let mut a1 = Asm::new();
    a1.write_u8(0x2000, 0); // 0 -> bank 1
    a1.ld_a_from(0x4000);
    a1.st_a(0xC000);
    a1.write_u8(0x2000, 5); // bank 5
    a1.ld_a_from(0x4000);
    a1.st_a(0xC001);
    a1.write_u8(0x2000, 7); // bank 7
    a1.ld_a_from(0x4000);
    a1.st_a(0xC002);
    // RAM banking (mode 1).
    a1.write_u8(0x0000, 0x0A);
    a1.write_u8(0x6000, 0x01);
    a1.write_u8(0x4000, 0x00);
    a1.write_u8(0xA000, 0x11);
    a1.write_u8(0x4000, 0x02);
    a1.write_u8(0xA000, 0x22);
    a1.write_u8(0x4000, 0x00);
    a1.ld_a_from(0xA000);
    a1.st_a(0xC003);
    a1.write_u8(0x4000, 0x02);
    a1.ld_a_from(0xA000);
    a1.st_a(0xC004);
    a1.write_u8(0x0000, 0x00); // disable RAM
    a1.ld_a_from(0xA000);
    a1.st_a(0xC005);
    a1.halt();
    load_prog(&mut mbc1, 0x0200, &a1.finish());
    load_prog(&mut mbc1, 0x0100, &[0xC3, 0x00, 0x02]);
    m.load_rom(&mbc1).expect("load mbc1");
    m.step_frame().expect("mbc1 frame");
    assert_eq!(m.peek_wram(0), 0xA1);
    assert_eq!(m.peek_wram(1), 0xA5);
    assert_eq!(m.peek_wram(2), 0xA7);
    assert_eq!(m.peek_wram(3), 0x11);
    assert_eq!(m.peek_wram(4), 0x22);
    assert_eq!(m.peek_wram(5), 0xFF);

    // MBC3 (0x10): 32 ROM banks + RTC latch.
    let mut mbc3 = vec![0u8; 32 * 16_384];
    mbc3[0x0147] = 0x10;
    mbc3[0x0149] = 0x02;
    for bank in 0..32usize {
        mbc3[bank * 16_384] = (0x40 + bank) as u8;
    }
    let mut a3 = Asm::new();
    a3.write_u8(0x2000, 0); // 0 -> 1
    a3.ld_a_from(0x4000);
    a3.st_a(0xC000);
    a3.write_u8(0x2000, 29);
    a3.ld_a_from(0x4000);
    a3.st_a(0xC001);
    // Enable RTC, set 23:59:59 day 511, latch, then wait for VBlank 60 times and re-latch.
    a3.write_u8(0x0000, 0x0A);
    a3.write_u8(0x4000, 0x08);
    a3.write_u8(0xA000, 59);
    a3.write_u8(0x4000, 0x09);
    a3.write_u8(0xA000, 59);
    a3.write_u8(0x4000, 0x0A);
    a3.write_u8(0xA000, 23);
    a3.write_u8(0x4000, 0x0B);
    a3.write_u8(0xA000, 0xFF);
    a3.write_u8(0x4000, 0x0C);
    a3.write_u8(0xA000, 0x01);
    a3.write_u8(0x6000, 0x00);
    a3.write_u8(0x6000, 0x01);
    a3.write_u8(0x4000, 0x08);
    a3.ld_a_from(0xA000);
    a3.st_a(0xC002); // latched 59
    // Wait 60 VBlanks using HALT (IME=0 wakes when IE&IF != 0).
    a3.ldh_to(0xFF, irq::VBLANK);
    a3.emit(&[0x06, 60]); // LD B, 60
    a3.emit(&[0xAF, 0xE0, 0x0F, 0x76, 0x05, 0x20, 0xF9]);
    // Before re-latch, reading 0xA000 still returns 59!
    a3.ld_a_from(0xA000);
    a3.st_a(0xC003);
    // Re-latch -> should roll over to 00:00:00 day 0 with carry bit 7 set!
    a3.write_u8(0x6000, 0x00);
    a3.write_u8(0x6000, 0x01);
    a3.ld_a_from(0xA000);
    a3.st_a(0xC004); // seconds = 0
    a3.write_u8(0x4000, 0x0C);
    a3.ld_a_from(0xA000);
    a3.st_a(0xC005); // days_hi = 0x80
    a3.ldh_to(0xFF, 0x00);
    a3.halt();
    load_prog(&mut mbc3, 0x0200, &a3.finish());
    load_prog(&mut mbc3, 0x0100, &[0xC3, 0x00, 0x02]);
    m.load_rom(&mbc3).expect("load mbc3");
    for _ in 0..61 {
        m.step_frame().expect("mbc3 frame");
    }
    assert_eq!(m.peek_wram(0), 0x41);
    assert_eq!(m.peek_wram(1), 0x40 + 29);
    assert_eq!(m.peek_wram(2), 59);
    assert_eq!(m.peek_wram(3), 59);
    assert_eq!(m.peek_wram(4), 0);
    assert_eq!(m.peek_wram(5), 0x80);

    // MBC5 (0x1E, rumble + RAM): 270 ROM banks (> 256 to exercise 9th bank bit) + 64 KiB RAM.
    let mut mbc5 = vec![0u8; 270 * 16_384];
    mbc5[0x0147] = 0x1E;
    mbc5[0x0149] = 0x05;
    mbc5[0] = 0x33;
    mbc5[0x105 * 16_384] = 0x77;
    let mut a5 = Asm::new();
    a5.write_u8(0x3000, 0x00);
    a5.write_u8(0x2000, 0x00); // MBC5 allows bank 0 at 0x4000!
    a5.ld_a_from(0x4000);
    a5.st_a(0xC000);
    a5.write_u8(0x3000, 0x01);
    a5.write_u8(0x2000, 0x05); // bank 0x105
    a5.ld_a_from(0x4000);
    a5.st_a(0xC001);
    // RAM bank 2 with rumble bit 3 set (0x0A) maps to same bank 2.
    a5.write_u8(0x0000, 0x0A);
    a5.write_u8(0x4000, 0x02);
    a5.write_u8(0xA000, 0x99);
    a5.write_u8(0x4000, 0x0A);
    a5.ld_a_from(0xA000);
    a5.st_a(0xC002);
    a5.halt();
    load_prog(&mut mbc5, 0x0200, &a5.finish());
    load_prog(&mut mbc5, 0x0100, &[0xC3, 0x00, 0x02]);
    m.load_rom(&mbc5).expect("load mbc5");
    m.step_frame().expect("mbc5 frame");
    assert_eq!(m.peek_wram(0), 0x33);
    assert_eq!(m.peek_wram(1), 0x77);
    assert_eq!(m.peek_wram(2), 0x99);
}

#[test]
fn cgb_vram_bank1_cram_palettes_wram_bank_and_gdma() {
    let mut rom = vec![0u8; 0x8000];
    rom[0x0143] = 0xC0; // CGB only
    // 16-byte source tile at ROM 0x0400 (all color 1: lo=0xFF, hi=0x00).
    for row in 0..8usize {
        rom[0x0400 + row * 2] = 0xFF;
        rom[0x0400 + row * 2 + 1] = 0x00;
    }

    let mut a = Asm::new();
    a.ldh_to(0x40, 0x00); // LCD off
    // Verify WRAM banking via SVBK (0xFF70): 0 maps to 1, 5 is independent.
    a.ldh_to(0x70, 0x00);
    a.write_u8(0xD000, 0x1A);
    a.ldh_to(0x70, 0x05);
    a.write_u8(0xD000, 0x5B);
    a.ldh_to(0x70, 0x01);
    a.ld_a_from(0xD000);
    a.st_a(0xC000);
    // GDMA 16 bytes from 0x0400 into VRAM bank 1 at 0x8010 (tile 1).
    a.ldh_to(0x4F, 0x01);
    a.ldh_to(0x51, 0x04);
    a.ldh_to(0x52, 0x00);
    a.ldh_to(0x53, 0x00);
    a.ldh_to(0x54, 0x10);
    a.ldh_to(0x55, 0x00); // 1 block = 16 bytes, GDMA
    a.emit(&[0xF0, 0x55]); // HDMA5 should read 0xFF after completion
    a.st_a(0xC001);
    // Set BG tile (0,0) = tile 1 (bank 0), attribute = palette 3 | bank 1 | BG-to-OAM prio (0x8B).
    a.ldh_to(0x4F, 0x00);
    a.write_u8(0x9800, 1);
    a.ldh_to(0x4F, 0x01);
    a.write_u8(0x9800, 0x8B);
    // Also place BG tile (1,0) = tile 1 with palette 3 | bank 1 (no BG priority: 0x0B).
    a.ldh_to(0x4F, 0x00);
    a.write_u8(0x9801, 1);
    a.ldh_to(0x4F, 0x01);
    a.write_u8(0x9801, 0x0B);
    // BG palette 3: color 1 = pure red BGR555 (0x001F).
    a.ldh_to(0x68, 0x80 | (3 * 8));
    a.ldh_to(0x69, 0x00);
    a.ldh_to(0x69, 0x00);
    a.ldh_to(0x69, 0x1F);
    a.ldh_to(0x69, 0x00);
    // OBJ palette 5: color 1 = pure blue BGR555 (0x7C00).
    a.ldh_to(0x6A, 0x80 | (5 * 8));
    a.ldh_to(0x6B, 0x00);
    a.ldh_to(0x6B, 0x00);
    a.ldh_to(0x6B, 0x00);
    a.ldh_to(0x6B, 0x7C);
    // Sprite 0 at (0,0): tile 1, bank 1, palette 5 -> hidden behind BG (0,0) because attr bit 7!
    a.write_bytes(0xFE00, &[16, 8, 1, 0x08 | 5]);
    // Sprite 1 at (8,0): tile 1, bank 1, palette 5 -> visible in front of BG (1,0)!
    a.write_bytes(0xFE04, &[16, 16, 1, 0x08 | 5]);
    // Turn on LCD + OBJ + CGB master BG priority (bit 0 = 1).
    a.ldh_to(0x40, 0x93);
    a.halt();
    load_prog(&mut rom, 0x0200, &a.finish());
    load_prog(&mut rom, 0x0100, &[0xC3, 0x00, 0x02]);

    let mut m = GameBoyMachine::new_cgb();
    assert_eq!(m.spec().id, PlatformId::GameBoyColor);
    assert_eq!(m.cpu().a, 0x11);
    m.load_rom(&rom).expect("load cgb");
    assert_eq!(m.cpu().a, 0x11);
    let cycles = m.step_frame().expect("cgb frame");
    assert_eq!(cycles, 70_224);

    assert_eq!(m.peek_wram(0x00), 0x1A);
    assert_eq!(m.peek_wram(5 * 0x1000), 0x5B);
    assert_eq!(m.peek_wram(0x01), 0xFF);
    assert_eq!(pixel(&m, 0, 0), [0xFF, 0x00, 0x00, 0xFF]); // Red BG wins via attr bit 7
    assert_eq!(pixel(&m, 8, 0), [0x00, 0x00, 0xFF, 0xFF]); // Blue OBJ wins via VRAM bank 1
}

#[test]
fn cgb_double_speed_key1_and_cycle_counts() {
    let mut rom = vec![0u8; 0x8000];
    rom[0x0143] = 0xC0;
    // Timer ISR at 0x0050: INC BC; RETI.
    load_prog(&mut rom, 0x0050, &[0x03, 0xD9]);
    let mut a = Asm::new();
    // Arm KEY1 and execute STOP 0 -> toggles to double-speed without staying stopped!
    a.ldh_to(0x4D, 0x01);
    a.emit(&[0x10, 0x00]); // STOP 0
    a.emit(&[0xF0, 0x4D]); // Read KEY1 -> bit 7 = 1, bit 0 = 0
    a.st_a(0xC000);
    // Start timer at 262,144 Hz (in double-speed, runs at 2x = 524,288 Hz -> ~34 overflows/frame).
    a.emit(&[0x01, 0x00, 0x00]); // LD BC, 0
    a.ldh_to(0x04, 0x00);
    a.ldh_to(0x06, 0x00);
    a.ldh_to(0x05, 0x00);
    a.ldh_to(0x07, 0x05);
    a.ldh_to(0xFF, irq::TIMER);
    a.emit(&[0xFB]);
    a.halt_loop();
    load_prog(&mut rom, 0x0100, &a.finish());

    let mut m = GameBoyMachine::new_cgb();
    m.load_rom(&rom).expect("load cgb ds");
    let first = m.step_frame().expect("frame 1");
    assert!(first > 70_224 && first < 140_448);
    assert!(!m.cpu().stopped);
    assert_eq!(m.peek_wram(0x00), 0xFE);
    let audio1 = m.drain_audio_i16();
    assert!((800..=810).contains(&audio1.len()));

    let before_bc = m.cpu().bc();
    let second = m.step_frame().expect("frame 2");
    assert_eq!(second, 140_448);
    let overflows = m.cpu().bc().wrapping_sub(before_bc);
    // 140,448 / 4,096 = 34 (2x the single-speed count of 17).
    assert!((33..=35).contains(&overflows));
    let audio2 = m.drain_audio_i16();
    assert!((800..=810).contains(&audio2.len()));

    // Unarmed STOP stays stopped.
    let mut stop_rom = vec![0u8; 0x8000];
    load_prog(&mut stop_rom, 0x0100, &[0x10, 0x00]);
    m.load_rom(&stop_rom).expect("load stop");
    m.step_frame().expect("stop frame");
    assert!(m.cpu().stopped);
}

#[test]
fn joypad_dpad_and_irq_on_press() {
    let mut rom = vec![0u8; 0x8000];
    // Joypad ISR at 0x0060: write 0x5A to 0xC000; RETI.
    load_prog(&mut rom, 0x0060, &[0x3E, 0x5A, 0xEA, 0x00, 0xC0, 0xD9]);
    let mut a = Asm::new();
    a.ldh_to(0x00, 0x20); // Select D-pad (bit 4 = 0)
    a.ldh_to(0x0F, 0x00);
    a.ldh_to(0xFF, irq::JOYPAD);
    a.emit(&[0xFB]);
    a.halt_loop();
    load_prog(&mut rom, 0x0100, &a.finish());

    let mut m = GameBoyMachine::new();
    m.load_rom(&rom).expect("load joy");
    m.step_frame().expect("frame before press");
    assert_eq!(m.peek_wram(0x00), 0x00);
    m.set_buttons(ButtonMask::EMPTY.with(ButtonMask::UP, true));
    m.step_frame().expect("frame after press");
    assert_eq!(m.peek_wram(0x00), 0x5A);
}

#[test]
fn snapshot_restore_determinism_framebuffer_and_validation() {
    let mut rom = vec![0u8; 0x8000];
    let mut a = Asm::new();
    a.ldh_to(0x40, 0x00);
    a.fill_tile(0x8010, 0xAA, 0x55);
    a.write_u8(0x9800, 1);
    a.ldh_to(0x47, 0xE4);
    a.ldh_to(0x40, 0x91);
    // Start CH1 audio so APU state is non-trivial.
    a.ldh_to(0x26, 0x80);
    a.ldh_to(0x24, 0x77);
    a.ldh_to(0x25, 0xFF);
    a.ldh_to(0x11, 0x80);
    a.ldh_to(0x12, 0xF0);
    a.ldh_to(0x13, 0x40);
    a.ldh_to(0x14, 0x85);
    a.ldh_to(0x07, 0x05);
    a.halt_loop();
    load_prog(&mut rom, 0x0200, &a.finish());
    load_prog(&mut rom, 0x0100, &[0xC3, 0x00, 0x02]);

    let mut m = GameBoyMachine::new();
    m.load_rom(&rom).expect("load");
    m.step_frame().expect("f1");
    let snap = m.snapshot();
    let fb_at_snap = m.framebuffer_rgba().to_vec();

    let mut audio_after = Vec::new();
    for _ in 0..3 {
        m.step_frame().expect("advance");
        audio_after.extend(m.drain_audio_i16());
    }
    let fb_after = m.framebuffer_rgba().to_vec();
    let snap_after = m.snapshot();

    // Restore into a fresh machine with the same ROM.
    let mut m2 = GameBoyMachine::new();
    m2.load_rom(&rom).expect("load 2");
    m2.restore(&snap).expect("restore 2");
    assert_eq!(m2.framebuffer_rgba(), fb_at_snap.as_slice());
    assert_eq!(pixel(&m2, 0, 0), DMG_SHADE_1);

    let mut audio_replay = Vec::new();
    for _ in 0..3 {
        m2.step_frame().expect("replay");
        audio_replay.extend(m2.drain_audio_i16());
    }
    assert_eq!(m2.framebuffer_rgba(), fb_after.as_slice());
    assert_eq!(audio_replay, audio_after);
    assert_eq!(m2.snapshot(), snap_after);

    // Reject corrupted hash, truncated data, DMG/CGB mismatch, and wrong ROM.
    let mut bad_hash = snap.clone();
    bad_hash[20] ^= 0x01;
    assert!(matches!(
        m2.restore(&bad_hash),
        Err(PlatformError::InvalidSnapshot(_msg))
    ));
    assert_eq!(m2.snapshot(), snap_after); // Unmodified on error.

    assert!(matches!(
        m2.restore(&snap[..10]),
        Err(PlatformError::InvalidSnapshot(_msg))
    ));

    let mut cgb = GameBoyMachine::new_cgb();
    cgb.load_rom(&rom).expect("load cgb");
    assert!(matches!(
        cgb.restore(&snap),
        Err(PlatformError::InvalidSnapshot(_msg))
    ));

    let mut other_rom = rom.clone();
    other_rom[0x7FFF] = 0x99;
    let mut m3 = GameBoyMachine::new();
    m3.load_rom(&other_rom).expect("load other");
    assert!(matches!(
        m3.restore(&snap),
        Err(PlatformError::InvalidSnapshot(_msg))
    ));
}

#[test]
fn step_cycle_matches_step_frame_bit_identically() {
    let mut rom = vec![0u8; 0x8000];
    let mut a = Asm::new();
    a.ldh_to(0x4D, 0x01);
    a.emit(&[0x10, 0x00]); // Enter double-speed in CGB
    a.ldh_to(0x07, 0x05);
    a.ldh_to(0x11, 0x80);
    a.ldh_to(0x12, 0xF0);
    a.ldh_to(0x13, 0x20);
    a.ldh_to(0x14, 0x86);
    a.halt_loop();
    load_prog(&mut rom, 0x0100, &a.finish());

    let mut mf = GameBoyMachine::new_cgb();
    let mut mc = GameBoyMachine::new_cgb();
    mf.load_rom(&rom).expect("load f");
    mc.load_rom(&rom).expect("load c");
    let frame_cycles = mf.step_frame().expect("step_frame");
    for _ in 0..frame_cycles {
        mc.step_cycle().expect("step_cycle");
    }
    assert_eq!(mf.framebuffer_rgba(), mc.framebuffer_rgba());
    assert_eq!(mf.drain_audio_i16(), mc.drain_audio_i16());
    assert_eq!(mf.snapshot(), mc.snapshot());
}
