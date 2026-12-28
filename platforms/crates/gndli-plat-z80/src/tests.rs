// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit tests for the Zilog Z80A CPU core and integration tests for all 5 platforms.

use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::{ButtonMask, PlatformId, PlatformMachine};

use crate::{
    BASE_CYCLE_TABLE, BusZ80, ColecoVisionMachine, FlatBus, GameGearMachine, Msx1Machine,
    Sg1000Machine, SmsMachine, Z80, flag,
};

struct Rgba {
    r: u8,
    g: u8,
    b: u8,
    a: u8,
}

impl Rgba {
    const fn from_fb(fb: &[u8], width: usize, x: usize, y: usize) -> Self {
        let off = (y * width + x) * 4;
        Self {
            r: fb[off],
            g: fb[off + 1],
            b: fb[off + 2],
            a: fb[off + 3],
        }
    }

    const fn is_non_black(&self) -> bool {
        self.r != 0 || self.g != 0 || self.b != 0
    }
}

/// Minimal Z80 bytecode emitter for readable, offset-safe synthetic test ROMs.
struct Asm {
    base: u16,
    code: Vec<u8>,
}

impl Asm {
    fn new(base: u16) -> Self {
        Self {
            base,
            code: Vec::new(),
        }
    }

    fn here(&self) -> u16 {
        self.base.wrapping_add(self.code.len() as u16)
    }

    fn emit(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    fn emit_u16(&mut self, val: u16) {
        self.code.extend_from_slice(&val.to_le_bytes());
    }

    fn ld_a(&mut self, n: u8) {
        self.emit(&[0x3E, n]);
    }

    fn ld_hl(&mut self, nn: u16) {
        self.code.push(0x21);
        self.emit_u16(nn);
    }

    fn out_n(&mut self, port: u8) {
        self.emit(&[0xD3, port]);
    }

    fn in_n(&mut self, port: u8) {
        self.emit(&[0xDB, port]);
    }

    fn jp(&mut self, addr: u16) {
        self.code.push(0xC3);
        self.emit_u16(addr);
    }

    fn vdp_reg(&mut self, ctrl_port: u8, reg: u8, val: u8) {
        self.ld_a(val);
        self.out_n(ctrl_port);
        self.ld_a(0x80 | (reg & 0x0F));
        self.out_n(ctrl_port);
    }

    fn vdp_vram_write_addr(&mut self, ctrl_port: u8, addr: u16) {
        self.ld_a(addr as u8);
        self.out_n(ctrl_port);
        self.ld_a(0x40 | (((addr >> 8) as u8) & 0x3F));
        self.out_n(ctrl_port);
    }

    fn vdp_cram_write_addr(&mut self, ctrl_port: u8, addr: u8) {
        self.ld_a(addr);
        self.out_n(ctrl_port);
        self.ld_a(0xC0);
        self.out_n(ctrl_port);
    }

    fn sn_tone0(&mut self, psg_port: u8, period: u16, vol: u8) {
        self.ld_a(0x80 | ((period & 0x0F) as u8));
        self.out_n(psg_port);
        self.ld_a(((period >> 4) & 0x3F) as u8);
        self.out_n(psg_port);
        self.ld_a(0x90 | (vol & 0x0F));
        self.out_n(psg_port);
    }
}

fn has_non_black_pixel(fb: &[u8]) -> bool {
    fb.as_chunks::<4>()
        .0
        .iter()
        .any(|px| px[0] != 0 || px[1] != 0 || px[2] != 0)
}

fn has_bipolar_audio(samples: &[i16]) -> bool {
    samples.iter().any(|&s| s > 0) && samples.iter().any(|&s| s < 0)
}

fn assert_snapshot_determinism(m: &mut impl PlatformMachine) {
    let snap = m.snapshot();
    let fb_at_snap = m.framebuffer_rgba().to_vec();
    m.step_frame().expect("step frame 1");
    let fb_after = m.framebuffer_rgba().to_vec();
    let audio_after = m.drain_audio_i16();

    // Advance further and mutate inputs before restoring.
    m.set_buttons(ButtonMask::from_bits(ButtonMask::A | ButtonMask::RIGHT));
    m.step_frame().expect("step frame 2");
    let discarded = m.drain_audio_i16();
    assert!(!discarded.is_empty());

    m.restore(&snap).expect("restore snapshot");
    assert_eq!(m.framebuffer_rgba(), fb_at_snap.as_slice());

    m.step_frame().expect("replay frame 1");
    assert_eq!(m.framebuffer_rgba(), fb_after.as_slice());
    assert_eq!(m.drain_audio_i16(), audio_after);

    // Reject truncated and corrupted snapshots.
    assert!(m.restore(&snap[..snap.len() - 1]).is_err());
    let mut bad_magic = snap.clone();
    bad_magic[0] ^= 0xFF;
    assert!(m.restore(&bad_magic).is_err());
    let mut bad_hash = snap;
    bad_hash[5] ^= 0x01;
    assert!(m.restore(&bad_hash).is_err());
}

#[test]
fn cycle_table_is_non_flat_and_accurate() {
    assert!(BASE_CYCLE_TABLE.is_non_flat());
    assert_eq!(BASE_CYCLE_TABLE.implemented_count(), 256);
    assert_eq!(BASE_CYCLE_TABLE.base(0x00), 4); // NOP
    assert_eq!(BASE_CYCLE_TABLE.base(0x01), 10); // LD BC, nn
    assert_eq!(BASE_CYCLE_TABLE.cycles(0x10, false), 8); // DJNZ not taken
    assert_eq!(BASE_CYCLE_TABLE.cycles(0x10, true), 13); // DJNZ taken
    assert_eq!(BASE_CYCLE_TABLE.cycles(0x20, false), 7); // JR NZ not taken
    assert_eq!(BASE_CYCLE_TABLE.cycles(0x20, true), 12); // JR NZ taken
    assert_eq!(BASE_CYCLE_TABLE.cycles(0xC0, false), 5); // RET NZ not taken
    assert_eq!(BASE_CYCLE_TABLE.cycles(0xC0, true), 11); // RET NZ taken
    assert_eq!(BASE_CYCLE_TABLE.cycles(0xC4, false), 10); // CALL NZ not taken
    assert_eq!(BASE_CYCLE_TABLE.cycles(0xC4, true), 17); // CALL NZ taken
    assert_eq!(BASE_CYCLE_TABLE.cycles(0xC2, true), 10); // JP NZ always 10
    assert_eq!(BASE_CYCLE_TABLE.base(0xE3), 19); // EX (SP), HL
}

#[test]
fn base_alu_flags_and_inc_dec() {
    let mut bus = FlatBus::new();
    bus.write_mem(0x3FFE, 0x5A);
    assert_eq!(bus.read_mem(0x3FFE), 0x5A);
    bus.write_io(0x1234, 0xA5);
    assert_eq!(bus.read_io(0x1234), 0xA5);
    let mut cpu = Z80::new();
    cpu.f = 0;
    bus.load(
        0x0000,
        &[
            0x3E, 0x7F, // LD A, 0x7F
            0xC6, 0x01, // ADD A, 1 -> 0x80 (S=1, H=1, V=1, C=0, N=0)
            0xD6, 0x81, // SUB A, 0x81 -> 0xFF (S=1, H=1, V=1, C=1, N=1)
            0x3C, // INC A -> 0x00 (Z=1, H=1, C preserved = 1)
            0x3D, // DEC A -> 0xFF (S=1, H=1, N=1, C preserved = 1)
            0xE6, 0x0F, // AND 0x0F -> 0x0F (H=1, P=1, C=0)
            0xEE, 0x0F, // XOR 0x0F -> 0x00 (Z=1, P=1)
            0xF6, 0x03, // OR 0x03 -> 0x03 (P=1)
            0xFE, 0x05, // CP 0x05 -> C=1, S=1, N=1, A unchanged
        ],
    );

    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.a, 0x80);
    assert!(cpu.get_flag(flag::S));
    assert!(cpu.get_flag(flag::H));
    assert!(cpu.get_flag(flag::PV));
    assert!(!cpu.get_flag(flag::C));
    assert!(!cpu.get_flag(flag::N));

    cpu.step(&mut bus);
    assert_eq!(cpu.a, 0xFF);
    assert!(cpu.get_flag(flag::C));
    assert!(cpu.get_flag(flag::N));
    assert!(cpu.get_flag(flag::H));
    assert!(!cpu.get_flag(flag::PV));

    cpu.step(&mut bus);
    assert_eq!(cpu.a, 0x00);
    assert!(cpu.get_flag(flag::Z));
    assert!(cpu.get_flag(flag::H));
    assert!(cpu.get_flag(flag::C));

    cpu.step(&mut bus);
    assert_eq!(cpu.a, 0xFF);
    assert!(cpu.get_flag(flag::C));
    assert!(cpu.get_flag(flag::H));
    assert!(cpu.get_flag(flag::N));

    cpu.step(&mut bus);
    assert_eq!(cpu.a, 0x0F);
    assert!(cpu.get_flag(flag::H));
    assert!(cpu.get_flag(flag::PV));
    assert!(!cpu.get_flag(flag::C));

    cpu.step(&mut bus);
    assert_eq!(cpu.a, 0x00);
    assert!(cpu.get_flag(flag::Z));
    assert!(cpu.get_flag(flag::PV));

    cpu.step(&mut bus);
    assert_eq!(cpu.a, 0x03);
    assert!(cpu.get_flag(flag::PV));

    cpu.step(&mut bus);
    assert_eq!(cpu.a, 0x03);
    assert!(cpu.get_flag(flag::C));
    assert!(cpu.get_flag(flag::N));
}

#[test]
fn daa_bcd_add_and_sub() {
    let mut bus = FlatBus::new();
    let mut cpu = Z80::new();
    bus.load(
        0x0000,
        &[
            0x3E, 0x15, 0xC6, 0x27, 0x27, // 15 + 27 = 42
            0x3E, 0x99, 0xC6, 0x01, 0x27, // 99 + 01 = 00 (C=1, Z=1)
            0x3E, 0x42, 0xD6, 0x27, 0x27, // 42 - 27 = 15
            0x3E, 0x00, 0xD6, 0x01, 0x27, // 00 - 01 = 99 (C=1)
        ],
    );

    for _ in 0..3 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.a, 0x42);
    assert!(!cpu.get_flag(flag::C));

    for _ in 0..3 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.a, 0x00);
    assert!(cpu.get_flag(flag::C));
    assert!(cpu.get_flag(flag::Z));

    for _ in 0..3 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.a, 0x15);
    assert!(!cpu.get_flag(flag::C));

    for _ in 0..3 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.a, 0x99);
    assert!(cpu.get_flag(flag::C));
}

#[test]
fn rotates_and_cb_ops() {
    let mut bus = FlatBus::new();
    let mut cpu = Z80::new();
    cpu.f = 0;
    bus.poke(0x2000, 0x81);
    bus.load(
        0x0000,
        &[
            0x21, 0x00, 0x20, // LD HL, 0x2000
            0xCB, 0x06, // RLC (HL) -> 0x03, C=1, 15T
            0xCB, 0x4E, // BIT 1, (HL) -> Z=0, 12T
            0xCB, 0xFE, // SET 7, (HL) -> 0x83, 15T
            0xCB, 0x86, // RES 0, (HL) -> 0x82, 15T
            0xCB, 0x2E, // SRA (HL) -> 0xC1, C=0, 15T
            0xCB, 0x3E, // SRL (HL) -> 0x60, C=1, 15T
            0x3E, 0x80, // LD A, 0x80
            0x17, // RLA -> 0x01, C=1 (using prior C=1)
        ],
    );

    cpu.step(&mut bus);
    assert_eq!(cpu.step(&mut bus), 15);
    assert_eq!(bus.peek(0x2000), 0x03);
    assert!(cpu.get_flag(flag::C));

    assert_eq!(cpu.step(&mut bus), 12);
    assert!(!cpu.get_flag(flag::Z));

    assert_eq!(cpu.step(&mut bus), 15);
    assert_eq!(bus.peek(0x2000), 0x83);

    assert_eq!(cpu.step(&mut bus), 15);
    assert_eq!(bus.peek(0x2000), 0x82);

    assert_eq!(cpu.step(&mut bus), 15);
    assert_eq!(bus.peek(0x2000), 0xC1);
    assert!(!cpu.get_flag(flag::C));

    assert_eq!(cpu.step(&mut bus), 15);
    assert_eq!(bus.peek(0x2000), 0x60);
    assert!(cpu.get_flag(flag::C));

    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.a, 0x01);
    assert!(cpu.get_flag(flag::C));
}

#[test]
fn exchange_djnz_and_stack() {
    let mut bus = FlatBus::new();
    let mut cpu = Z80::new();
    bus.load(
        0x0000,
        &[
            0x31, 0x00, 0x40, // LD SP, 0x4000
            0x3E, 0xAA, // LD A, 0xAA
            0x08, // EX AF, AF'
            0x01, 0x11, 0x22, // LD BC, 0x2211
            0xD9, // EXX
            0x06, 0x05, // LD B, 5
            0x3E, 0x00, // LD A, 0
            0x80, // loop: ADD A, B
            0x10, 0xFD, // DJNZ loop (-3)
            0x21, 0x34, 0x12, // LD HL, 0x1234
            0xE5, // PUSH HL
            0x21, 0x78, 0x56, // LD HL, 0x5678
            0xE3, // EX (SP), HL
            0xD9, // EXX
            0x08, // EX AF, AF'
        ],
    );

    let mut steps = 0usize;
    while cpu.pc < 27 && steps < 64 {
        cpu.step(&mut bus);
        steps += 1;
    }
    assert_eq!(cpu.pc, 27);
    assert_eq!(cpu.a, 0xAA);
    assert_eq!(cpu.a_alt, 15);
    assert_eq!(cpu.bc(), 0x2211);
    assert_eq!(cpu.hl(), 0x0000);
    assert_eq!(u16::from_be_bytes([cpu.h_alt, cpu.l_alt]), 0x1234);
    assert_eq!(bus.peek(0x3FFE), 0x78);
    assert_eq!(bus.peek(0x3FFF), 0x56);
}

#[test]
fn ed_block_ops_and_io() {
    let mut bus = FlatBus::new();
    let mut cpu = Z80::new();
    bus.load(0x1000, &[0x11, 0x22, 0x33, 0x44]);
    bus.poke_io(0x0242, 0x7A);
    bus.load(
        0x0000,
        &[
            // LDIR 4 bytes from 0x1000 to 0x1100
            0x21, 0x00, 0x10, // LD HL, 0x1000
            0x11, 0x00, 0x11, // LD DE, 0x1100
            0x01, 0x04, 0x00, // LD BC, 4
            0xED, 0xB0, // LDIR
            // CPIR for 0x33 starting at 0x1100
            0x21, 0x00, 0x11, // LD HL, 0x1100
            0x01, 0x04, 0x00, // LD BC, 4
            0x3E, 0x33, // LD A, 0x33
            0xED, 0xB1, // CPIR
            // IN D, (C) from BC = 0x0242 and OUT (C), D to BC = 0x0243
            0x01, 0x42, 0x02, // LD BC, 0x0242
            0xED, 0x50, // IN D, (C)
            0x0C, // INC C
            0xED, 0x51, // OUT (C), D
            // RLD / RRD
            0x21, 0x00, 0x12, // LD HL, 0x1200
            0x3E, 0x12, // LD A, 0x12
            0xED, 0x6F, // RLD
            // NEG
            0xED, 0x44, // NEG
            // ADC HL, BC & SBC HL, DE
            0x21, 0x00, 0x80, // LD HL, 0x8000
            0x01, 0x00, 0x80, // LD BC, 0x8000
            0x37, // SCF
            0xED, 0x4A, // ADC HL, BC -> 0x0001, C=1, V=1
            0x76, // HALT
        ],
    );
    bus.poke(0x1200, 0x34);

    for _ in 0..64 {
        if cpu.halted {
            break;
        }
        cpu.step(&mut bus);
    }
    assert!(cpu.halted);
    assert_eq!(bus.peek(0x1100), 0x11);
    assert_eq!(bus.peek(0x1103), 0x44);
    assert_eq!(cpu.d, 0x7A);
    assert_eq!(bus.peek_io(0x0243), 0x7A);
    // Before RLD: A=0x12, (0x1200)=0x34 -> after RLD: A=0x13, (0x1200)=0x42.
    assert_eq!(bus.peek(0x1200), 0x42);
    // After NEG on 0x13: A = 0xED.
    assert_eq!(cpu.a, 0xED);
    assert_eq!(cpu.hl(), 0x0001);
    assert!(cpu.get_flag(flag::C));
    assert!(cpu.get_flag(flag::PV));

    // Also test OTIR and INIR across ports.
    let mut cpu2 = Z80::new();
    let mut bus2 = FlatBus::new();
    bus2.load(0x3000, &[0x51, 0x52]);
    bus2.poke_io(0x0190, 0xA1);
    bus2.poke_io(0x0290, 0xA2);
    bus2.load(
        0x0000,
        &[
            0x21, 0x00, 0x30, 0x01, 0x80, 0x02, 0xED, 0xB3, // OTIR 2 bytes
            0x21, 0x10, 0x30, 0x01, 0x90, 0x02, 0xED, 0xB2, // INIR 2 bytes
            0x76,
        ],
    );
    for _ in 0..16 {
        cpu2.step(&mut bus2);
    }
    assert_eq!(bus2.peek_io(0x0180), 0x51);
    assert_eq!(bus2.peek_io(0x0080), 0x52);
    assert_eq!(bus2.peek(0x3010), 0xA2);
    assert_eq!(bus2.peek(0x3011), 0xA1);
}

#[test]
fn ix_iy_ddcb_fdcb_and_chained_prefixes() {
    let mut bus = FlatBus::new();
    let mut cpu = Z80::new();
    bus.poke(0x20FE, 0x99);
    bus.load(
        0x0000,
        &[
            0xDD, 0x21, 0x00, 0x20, // LD IX, 0x2000
            0xFD, 0x21, 0x00, 0x21, // LD IY, 0x2100
            0x26, 0xAB, // LD H, 0xAB
            0xDD, 0x74, 0x05, // LD (IX+5), H -> writes real H (0xAB), not IXH (0x20)
            0xFD, 0x7E, 0xFE, // LD A, (IY-2) -> 0x99
            0xDD, 0xCB, 0x05, 0xFE, // SET 7, (IX+5) (23T)
            0xDD, 0xCB, 0x05, 0x86, // RES 0, (IX+5) -> 0xAA (23T)
            0xFD, 0xCB, 0xFE, 0x3E, // SRL (IY-2) -> 0x4C, C=1 (23T)
            0xDD, 0xFD, 0x21, 0x34, 0x12, // chained DD FD -> LD IY, 0x1234 (18T)
            0x76,
        ],
    );

    assert_eq!(cpu.step(&mut bus), 14);
    assert_eq!(cpu.step(&mut bus), 14);
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.step(&mut bus), 19);
    assert_eq!(bus.peek(0x2005), 0xAB);
    assert_eq!(cpu.step(&mut bus), 19);
    assert_eq!(cpu.a, 0x99);
    assert_eq!(cpu.step(&mut bus), 23);
    assert_eq!(cpu.step(&mut bus), 23);
    assert_eq!(bus.peek(0x2005), 0xAA);
    assert_eq!(cpu.step(&mut bus), 23);
    assert_eq!(bus.peek(0x20FE), 0x4C);
    assert!(cpu.get_flag(flag::C));
    assert_eq!(cpu.step(&mut bus), 18);
    assert_eq!(cpu.iy, 0x1234);

    // Ensure an infinite run of 0xDD prefix bytes terminates in bounded cycles.
    let mut prefix_bus = FlatBus::new();
    prefix_bus.load(0x0000, &[0xDD; 256]);
    let mut prefix_cpu = Z80::new();
    let cycles = prefix_cpu.step(&mut prefix_bus);
    assert!(cycles > 0 && cycles <= 512);
}

#[test]
fn interrupts_nmi_im0_im1_im2_and_ei_delay() {
    let mut bus = FlatBus::new();
    let mut cpu = Z80::new();
    bus.load(
        0x0000,
        &[
            0x31, 0x00, 0x50, // LD SP, 0x5000
            0xED, 0x56, // IM 1
            0xFB, // EI (1-instruction delay)
            0x00, // NOP
            0x76, // HALT
        ],
    );
    bus.load(0x0038, &[0x3E, 0x11, 0xFB, 0xED, 0x4D]); // IM1 ISR
    bus.load(0x0066, &[0x3E, 0x22, 0xED, 0x45]); // NMI ISR -> RETN
    bus.load(0x0300, &[0x3E, 0x33, 0xFB, 0xED, 0x4D]); // IM2 ISR
    bus.poke(0x4010, 0x00);
    bus.poke(0x4011, 0x03);

    cpu.step(&mut bus); // LD SP
    cpu.step(&mut bus); // IM 1
    cpu.step(&mut bus); // EI
    assert_eq!(cpu.trigger_irq(&mut bus, 0xFF), 0); // blocked by EI delay
    cpu.step(&mut bus); // NOP
    assert_eq!(cpu.trigger_irq(&mut bus, 0xFF), 13);
    assert_eq!(cpu.pc, 0x0038);
    assert!(!cpu.iff1);

    // Run IM 1 ISR back to HALT.
    for _ in 0..3 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.a, 0x11);
    assert!(cpu.iff1);
    cpu.step(&mut bus); // HALT
    assert!(cpu.halted);

    // NMI wakes from HALT, preserves IFF1 in IFF2, and RETN restores IFF1.
    assert_eq!(cpu.trigger_nmi(&mut bus), 11);
    assert!(!cpu.halted);
    assert_eq!(cpu.pc, 0x0066);
    assert!(!cpu.iff1);
    assert!(cpu.iff2);
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.a, 0x22);
    assert!(cpu.iff1);

    // IM 2 uses (I << 8) | data_bus as vector pointer.
    cpu.im = 2;
    cpu.i = 0x40;
    assert_eq!(cpu.trigger_irq(&mut bus, 0x10), 19);
    assert_eq!(cpu.pc, 0x0300);

    // IM 0 with RST 0x10 (0xD7).
    cpu.im = 0;
    cpu.iff1 = true;
    cpu.ei_delay = 0;
    assert_eq!(cpu.trigger_irq(&mut bus, 0xD7), 13);
    assert_eq!(cpu.pc, 0x0010);
}

#[test]
fn cpu_encode_decode_roundtrip() {
    let mut cpu = Z80::new();
    cpu.a = 0x12;
    cpu.f = 0x34;
    cpu.set_bc(0x5678);
    cpu.set_de(0x9ABC);
    cpu.set_hl(0xDEF0);
    cpu.a_alt = 0xFE;
    cpu.f_alt = 0xDC;
    cpu.b_alt = 0xBA;
    cpu.c_alt = 0x98;
    cpu.ix = 0x1357;
    cpu.iy = 0x2468;
    cpu.sp = 0xC123;
    cpu.pc = 0x4567;
    cpu.i = 0x89;
    cpu.r = 0xAB;
    cpu.iff1 = true;
    cpu.iff2 = false;
    cpu.im = 2;
    cpu.ei_delay = 1;
    cpu.halted = true;
    cpu.cycles = 987_654_321;

    let encoded = cpu.encode_state();
    let mut restored = Z80::new();
    restored.decode_state(&encoded).expect("decode state");
    assert_eq!(restored, cpu);

    assert!(restored.decode_state(&encoded[..10]).is_err());
    let mut bad_im = encoded;
    bad_im[28] = 3;
    assert!(restored.decode_state(&bad_im).is_err());
    let mut bad_bool = encoded;
    bad_bool[26] = 2;
    assert!(restored.decode_state(&bad_bool).is_err());
}

#[test]
fn sg1000_full_rom_video_audio_input_snapshot() {
    let mut a = Asm::new(0x0000);
    a.emit(&[0xF3]); // DI
    a.vdp_reg(0xBF, 0, 0x00); // Graphics I
    a.vdp_reg(0xBF, 1, 0x40); // Display on
    a.vdp_reg(0xBF, 2, 0x06); // Name table 0x1800
    a.vdp_reg(0xBF, 3, 0x80); // Color table 0x2000
    a.vdp_reg(0xBF, 4, 0x00); // Pattern table 0x0000
    a.vdp_reg(0xBF, 7, 0x02); // Backdrop: medium green
    // Pattern 0: solid 8x8 foreground.
    a.vdp_vram_write_addr(0xBF, 0x0000);
    for _ in 0..8 {
        a.ld_a(0xFF);
        a.out_n(0xBE);
    }
    // Name table (0, 0) = tile 0 (already 0).
    a.vdp_vram_write_addr(0xBF, 0x2000);
    a.ld_a(0xF2); // White fg, green bg
    a.out_n(0xBE);
    // Audible SN76489 tone on channel 0.
    a.sn_tone0(0x7F, 0x018, 0);

    let loop_addr = a.here();
    a.in_n(0xDC);
    a.emit(&[0xE6, 0x01]); // AND 0x01 (UP active-low)
    let jz_pos = a.code.len();
    a.emit(&[0x28, 0x00]); // JR Z, pressed
    a.vdp_vram_write_addr(0xBF, 0x2000);
    a.ld_a(0x22); // Green
    a.out_n(0xBE);
    a.jp(loop_addr);

    let pressed_off = (a.code.len() - (jz_pos + 2)) as u8;
    a.code[jz_pos + 1] = pressed_off;
    a.vdp_vram_write_addr(0xBF, 0x2000);
    a.ld_a(0x88); // Medium red
    a.out_n(0xBE);
    a.jp(loop_addr);

    let mut m = Sg1000Machine::new();
    assert_eq!(m.spec().id, PlatformId::Sg1000);
    assert_eq!(m.framebuffer_rgba().len(), 256 * 192 * 4);
    m.load_rom(&a.code).expect("load sg1000 rom");
    m.step_frame().expect("frame 1");

    assert!(has_non_black_pixel(m.framebuffer_rgba()));
    let green_px = Rgba::from_fb(m.framebuffer_rgba(), 256, 0, 0);
    assert_eq!(green_px.r, 33);
    assert_eq!(green_px.g, 200);
    assert_eq!(green_px.a, 255);

    let audio = m.drain_audio_i16();
    assert!(audio.len() >= 799 && audio.len() <= 802);
    assert!(has_bipolar_audio(&audio));

    m.set_buttons(ButtonMask::from_bits(ButtonMask::UP));
    m.step_frame().expect("frame 2");
    let red_px = Rgba::from_fb(m.framebuffer_rgba(), 256, 0, 0);
    assert_eq!(red_px.r, 252);
    assert_eq!(red_px.g, 85);

    assert_snapshot_determinism(&mut m);
}

#[test]
fn sms_full_rom_mode4_mapper_nmi_and_copier_header() {
    let mut rom = vec![0u8; 48 * 1024];
    // Put TMR SEGA header at 0x7FF0.
    rom[0x7FF0..0x7FF8].copy_from_slice(b"TMR SEGA");
    rom[0x7FFF] = 0x4C; // Export SMS, 32 KiB code
    // Marker byte in ROM bank 2 (offset 0x8000): 6-bit bright cyan (0x3C).
    rom[0x8000] = 0x3C;

    // Boot at 0x0000: DI; JP 0x0100.
    rom[0x0000..0x0004].copy_from_slice(&[0xF3, 0xC3, 0x00, 0x01]);
    // NMI at 0x0066: write CRAM[16] = 0x3F (white) and RETN.
    let mut nmi = Asm::new(0x0066);
    nmi.vdp_cram_write_addr(0xBF, 16);
    nmi.ld_a(0x3F);
    nmi.out_n(0xBE);
    nmi.emit(&[0xED, 0x45]); // RETN
    rom[0x0066..0x0066 + nmi.code.len()].copy_from_slice(&nmi.code);

    let mut main = Asm::new(0x0100);
    main.vdp_reg(0xBF, 0, 0x24); // Mode 4 + mask col 0 with backdrop CRAM[16]
    main.vdp_reg(0xBF, 1, 0x40); // Display on
    main.vdp_reg(0xBF, 2, 0x0E); // Nametable 0x3800
    main.vdp_reg(0xBF, 5, 0x7E); // SAT 0x3F00
    main.vdp_reg(0xBF, 7, 0x00); // Backdrop CRAM[16]
    main.vdp_reg(0xBF, 8, 0x00);
    main.vdp_reg(0xBF, 9, 0x00);
    // Select bank 2 into slot 2 ($FFFF = 2) and read marker from $8000.
    main.ld_a(0x02);
    main.emit(&[0x32, 0xFF, 0xFF]); // LD (0xFFFF), A
    main.emit(&[0x3A, 0x00, 0x80]); // LD A, (0x8000)
    main.emit(&[0x47]); // LD B, A
    // CRAM[1] = B (cyan 0x3C), CRAM[16] = 0x03 (red backdrop).
    main.vdp_cram_write_addr(0xBF, 1);
    main.emit(&[0x78]); // LD A, B
    main.out_n(0xBE);
    main.vdp_cram_write_addr(0xBF, 16);
    main.ld_a(0x03);
    main.out_n(0xBE);
    // Tile 1 at VRAM 0x0020: plane 0 = 0xFF, planes 1..3 = 0 -> color index 1 everywhere.
    main.vdp_vram_write_addr(0xBF, 0x0020);
    for _ in 0..8 {
        main.ld_a(0xFF);
        main.out_n(0xBE);
        main.ld_a(0x00);
        main.out_n(0xBE);
        main.out_n(0xBE);
        main.out_n(0xBE);
    }
    // Nametable (1, 0) = tile 1 (0x0001) at screen x=8..15 so column 0 stays backdrop.
    main.vdp_vram_write_addr(0xBF, 0x3802);
    main.ld_a(0x01);
    main.out_n(0xBE);
    main.ld_a(0x00);
    main.out_n(0xBE);
    // Nametable (1, 0) = tile 1 with palette bank 1 (0x0801) -> CRAM[17]. Set CRAM[16] via tile 0 at (2, 0).
    main.vdp_cram_write_addr(0xBF, 0);
    main.ld_a(0x03);
    main.out_n(0xBE);
    // Hide sprites (SAT[0] = 0xD0).
    main.vdp_vram_write_addr(0xBF, 0x3F00);
    main.ld_a(0xD0);
    main.out_n(0xBE);
    // Audio tone.
    main.sn_tone0(0x7F, 0x014, 1);
    let spin = main.here();
    main.jp(spin);
    rom[0x0100..0x0100 + main.code.len()].copy_from_slice(&main.code);

    // Prepend 512-byte copier header.
    let mut with_copier = vec![0xAAu8; 512];
    with_copier.extend_from_slice(&rom);

    let mut m = SmsMachine::new();
    assert_eq!(m.spec().id, PlatformId::Sms);
    m.load_rom(&with_copier).expect("load sms rom");
    assert!(m.has_tmr_header());
    // Step one frame for VRAM upload, then verify the complete rendered frame.
    m.step_frame().expect("frame 1");
    m.step_frame().expect("frame 2");

    let tile_px = Rgba::from_fb(m.framebuffer_rgba(), 256, 10, 2);
    assert_eq!(tile_px.r, 0);
    assert_eq!(tile_px.g, 255);
    assert_eq!(tile_px.b, 255);
    let border_before = Rgba::from_fb(m.framebuffer_rgba(), 256, 0, 0);
    assert_eq!(border_before.r, 255);
    assert_eq!(border_before.g, 0);
    assert!(has_bipolar_audio(&m.drain_audio_i16()));

    // Verify Pause NMI fires on START rising edge and sets CRAM[16] (col 0 backdrop) to white.
    let before_nmi = m.snapshot();
    m.set_buttons(ButtonMask::from_bits(ButtonMask::START));
    m.step_frame().expect("frame 2 after START NMI");
    let border_after = Rgba::from_fb(m.framebuffer_rgba(), 256, 0, 0);
    assert_eq!(border_after.r, 255);
    assert_eq!(border_after.g, 255);
    assert_eq!(border_after.b, 255);

    // Cross-platform snapshot restore must fail.
    let mut gg = GameGearMachine::new();
    assert!(gg.restore(&before_nmi).is_err());

    assert_snapshot_determinism(&mut m);
}

#[test]
fn game_gear_full_rom_crop_12bit_cram_and_start() {
    let mut a = Asm::new(0x0000);
    a.emit(&[0xF3]); // DI
    a.vdp_reg(0xBF, 0, 0x24); // Mode 4 + mask col 0
    a.vdp_reg(0xBF, 1, 0x40); // Display on
    a.vdp_reg(0xBF, 2, 0x0E); // Nametable 0x3800
    a.vdp_reg(0xBF, 5, 0x7E); // SAT 0x3F00
    a.vdp_reg(0xBF, 7, 0x00); // Backdrop CRAM[16]
    // Tile 0 uses CRAM[0] = #FF8822 (r=F, g=8, b=2 -> lo=0x8F, hi=0x02).
    a.vdp_cram_write_addr(0xBF, 0);
    a.ld_a(0x8F);
    a.out_n(0xBE);
    a.ld_a(0x02);
    a.out_n(0xBE);
    // CRAM[1] = #22FFAA (r=2, g=F, b=A -> lo=0xF2, hi=0x0A).
    a.ld_a(0xF2);
    a.out_n(0xBE);
    a.ld_a(0x0A);
    a.out_n(0xBE);
    // Tile 1 = solid color 1.
    a.vdp_vram_write_addr(0xBF, 0x0020);
    for _ in 0..8 {
        a.ld_a(0xFF);
        a.out_n(0xBE);
        a.ld_a(0x00);
        a.out_n(0xBE);
        a.out_n(0xBE);
        a.out_n(0xBE);
    }
    // Place tile 1 at tile (6, 3) => screen (48, 24) => Game Gear crop (0, 0).
    let crop_origin_entry = 0x3800 + (3 * 32 + 6) * 2;
    a.vdp_vram_write_addr(0xBF, crop_origin_entry);
    a.ld_a(0x01);
    a.out_n(0xBE);
    a.ld_a(0x00);
    a.out_n(0xBE);
    // Hide sprites.
    a.vdp_vram_write_addr(0xBF, 0x3F00);
    a.ld_a(0xD0);
    a.out_n(0xBE);
    a.sn_tone0(0x7F, 0x01A, 0);

    let loop_addr = a.here();
    a.in_n(0x00); // GG START is bit 7 active-low
    a.emit(&[0xE6, 0x80]);
    let jz_pos = a.code.len();
    a.emit(&[0x28, 0x00]); // JR Z, start_pressed
    a.jp(loop_addr);

    let off = (a.code.len() - (jz_pos + 2)) as u8;
    a.code[jz_pos + 1] = off;
    a.vdp_cram_write_addr(0xBF, 2); // CRAM entry 1 = byte offset 2
    a.ld_a(0x0F); // #FF00FF -> lo=0x0F, hi=0x0F
    a.out_n(0xBE);
    a.ld_a(0x0F);
    a.out_n(0xBE);
    a.jp(loop_addr);

    let mut m = GameGearMachine::new();
    assert_eq!(m.spec().id, PlatformId::GameGear);
    assert_eq!(m.framebuffer_rgba().len(), 160 * 144 * 4);
    m.load_rom(&a.code).expect("load gg rom");
    m.step_frame().expect("frame 1");

    let origin = Rgba::from_fb(m.framebuffer_rgba(), 160, 0, 0);
    assert_eq!(origin.r, 0x22);
    assert_eq!(origin.g, 0xFF);
    assert_eq!(origin.b, 0xAA);
    let corner = Rgba::from_fb(m.framebuffer_rgba(), 160, 159, 143);
    assert_eq!(corner.r, 0xFF);
    assert_eq!(corner.g, 0x88);
    assert_eq!(corner.b, 0x22);
    assert!(has_bipolar_audio(&m.drain_audio_i16()));

    m.set_buttons(ButtonMask::from_bits(ButtonMask::START));
    m.step_frame().expect("frame 2");
    let after = Rgba::from_fb(m.framebuffer_rgba(), 160, 0, 0);
    assert_eq!(after.r, 0xFF);
    assert_eq!(after.g, 0x00);
    assert_eq!(after.b, 0xFF);

    assert_snapshot_determinism(&mut m);
}

#[test]
fn colecovision_full_rom_bios_nmi_audio_input_snapshot() {
    let mut rom = vec![0x00u8; 0x0200];
    rom[0x00..0x02].copy_from_slice(&[0x55, 0xAA]); // Skip title screen header
    rom[0x0A..0x0C].copy_from_slice(&0x8060u16.to_le_bytes()); // start_addr

    // NMI handler at 0x8021 (called by BIOS 0x0066 -> JP 0x8021).
    let mut nmi = Asm::new(0x8021);
    nmi.in_n(0xBF); // Acknowledge VDP status
    nmi.out_n(0xC0); // Select joystick mode
    nmi.in_n(0xFC); // Read player 1
    nmi.emit(&[0xE6, 0x40]); // Bit 6 = fire A (active-low)
    let jz_pos = nmi.code.len();
    nmi.emit(&[0x28, 0x00]); // JR Z, fire_pressed
    nmi.vdp_reg(0xBF, 7, 0x0F); // White backdrop (proves NMI ran)
    nmi.emit(&[0xED, 0x45]); // RETN
    let off = (nmi.code.len() - (jz_pos + 2)) as u8;
    nmi.code[jz_pos + 1] = off;
    nmi.vdp_reg(0xBF, 7, 0x0D); // Magenta backdrop when fire A pressed
    nmi.emit(&[0xED, 0x45]); // RETN
    rom[0x21..0x21 + nmi.code.len()].copy_from_slice(&nmi.code);

    // Entry at 0x8060.
    let mut main = Asm::new(0x8060);
    main.vdp_reg(0xBF, 0, 0x00);
    main.vdp_reg(0xBF, 1, 0x20); // Display blank (shows backdrop), VBlank NMI enabled
    main.vdp_reg(0xBF, 7, 0x07); // Initial cyan backdrop
    main.sn_tone0(0xFF, 0x01C, 0);
    let spin = main.here();
    main.emit(&[0x76]); // HALT
    main.jp(spin);
    rom[0x60..0x60 + main.code.len()].copy_from_slice(&main.code);

    let mut m = ColecoVisionMachine::new();
    assert_eq!(m.spec().id, PlatformId::ColecoVision);
    assert!(m.load_rom(&[]).is_err());
    assert!(m.load_rom(&[0x00; 32]).is_err());
    assert!(m.load_rom(&vec![0x55; 40_000]).is_err());

    m.load_rom(&rom).expect("load coleco rom");
    m.step_frame().expect("frame 1");
    let px1 = Rgba::from_fb(m.framebuffer_rgba(), 256, 100, 100);
    assert_eq!(px1.r, 66); // Cyan on frame 1 before NMI at scanline 192
    assert_eq!(px1.g, 235);
    assert!(has_bipolar_audio(&m.drain_audio_i16()));

    // Frame 2 reflects white backdrop written by the VBlank NMI handler.
    m.step_frame().expect("frame 2");
    let px2 = Rgba::from_fb(m.framebuffer_rgba(), 256, 100, 100);
    assert_eq!(px2.r, 255);
    assert_eq!(px2.g, 255);
    assert_eq!(px2.b, 255);

    // Pressing A makes NMI set magenta backdrop on the following frame.
    m.set_buttons(ButtonMask::from_bits(ButtonMask::A));
    m.step_frame().expect("frame 3");
    m.step_frame().expect("frame 4");
    let px4 = Rgba::from_fb(m.framebuffer_rgba(), 256, 100, 100);
    assert_eq!(px4.r, 201);
    assert_eq!(px4.g, 91);
    assert_eq!(px4.b, 186);

    assert_snapshot_determinism(&mut m);
}

#[test]
fn msx1_full_rom_bios_irq_ay_and_input_snapshot() {
    let mut rom = vec![0x00u8; 0x0200];
    rom[0x00..0x02].copy_from_slice(b"AB");
    rom[0x02..0x04].copy_from_slice(&0x4020u16.to_le_bytes()); // init_addr
    // Reserved bytes 0x0A..0x10 stay zero.

    let mut main = Asm::new(0x4020);
    // Install H.TIMI hook at 0xFD9F: JP 0x40A0.
    main.ld_hl(0xFD9F);
    main.emit(&[0x36, 0xC3, 0x23, 0x36, 0xA0, 0x23, 0x36, 0x40]);
    // Configure TMS9918A Graphics II with VBlank IRQ enabled.
    main.vdp_reg(0x99, 0, 0x02);
    main.vdp_reg(0x99, 1, 0x20); // Backdrop only, VBlank IRQ enabled
    main.vdp_reg(0x99, 7, 0x0A); // Dark yellow
    // Configure AY-3-8910 tone A: period = 0x0018, mixer = 0x3E, volume = 0x0F.
    main.ld_a(0);
    main.out_n(0xA0);
    main.ld_a(0x18);
    main.out_n(0xA1);
    main.ld_a(1);
    main.out_n(0xA0);
    main.ld_a(0x00);
    main.out_n(0xA1);
    main.ld_a(7);
    main.out_n(0xA0);
    main.ld_a(0x3E);
    main.out_n(0xA1);
    main.ld_a(8);
    main.out_n(0xA0);
    main.ld_a(0x0F);
    main.out_n(0xA1);
    // Enable interrupts and loop HALTing.
    main.emit(&[0xFB]); // EI
    let spin = main.here();
    main.emit(&[0x76]); // HALT
    main.jp(spin);
    rom[0x20..0x20 + main.code.len()].copy_from_slice(&main.code);

    // H.TIMI hook at 0x40A0: poll AY reg 14 bit 2 (LEFT active-low).
    let mut hook = Asm::new(0x40A0);
    hook.ld_a(14);
    hook.out_n(0xA0);
    hook.in_n(0xA2);
    hook.emit(&[0xE6, 0x04]); // LEFT active-low
    let jz_pos = hook.code.len();
    hook.emit(&[0x28, 0x00]); // JR Z, left_pressed
    hook.vdp_reg(0x99, 7, 0x04); // Dark blue (proves H.TIMI executed)
    hook.emit(&[0xC9]); // RET
    let off = (hook.code.len() - (jz_pos + 2)) as u8;
    hook.code[jz_pos + 1] = off;
    hook.vdp_reg(0x99, 7, 0x0D); // Magenta when LEFT pressed
    hook.emit(&[0xC9]); // RET
    rom[0xA0..0xA0 + hook.code.len()].copy_from_slice(&hook.code);

    let mut m = Msx1Machine::new();
    assert_eq!(m.spec().id, PlatformId::Msx1);
    assert!(m.load_rom(&[]).is_err());
    assert!(m.load_rom(b"NOPE0123456789AB").is_err());
    assert!(m.load_rom(&vec![b'A'; 40_000]).is_err());

    m.load_rom(&rom).expect("load msx1 rom");
    m.step_frame().expect("frame 1");
    let px1 = Rgba::from_fb(m.framebuffer_rgba(), 256, 64, 64);
    assert_eq!(px1.r, 212); // Dark yellow
    assert_eq!(px1.g, 193);
    assert!(has_bipolar_audio(&m.drain_audio_i16()));

    m.step_frame().expect("frame 2");
    let px2 = Rgba::from_fb(m.framebuffer_rgba(), 256, 64, 64);
    assert_eq!(px2.r, 84); // Dark blue after H.TIMI
    assert_eq!(px2.b, 237);

    m.set_buttons(ButtonMask::from_bits(ButtonMask::LEFT));
    m.step_frame().expect("frame 3");
    m.step_frame().expect("frame 4");
    let px4 = Rgba::from_fb(m.framebuffer_rgba(), 256, 64, 64);
    assert_eq!(px4.r, 201);
    assert_eq!(px4.b, 186);

    assert_snapshot_determinism(&mut m);
}

#[test]
fn tms9918a_text_multicolor_and_sprites() {
    // Text mode (mode 1): char 0 solid 6x8 white on dark blue.
    let mut text = Asm::new(0x0000);
    text.vdp_reg(0xBF, 0, 0x00);
    text.vdp_reg(0xBF, 1, 0x50); // Display on + M1
    text.vdp_reg(0xBF, 2, 0x06); // Name table 0x1800 (separate from pattern table 0x0000)
    text.vdp_reg(0xBF, 7, 0xF4); // White fg, dark blue bg
    text.vdp_vram_write_addr(0xBF, 0x0000);
    for _ in 0..8 {
        text.ld_a(0xFC);
        text.out_n(0xBE);
    }
    text.emit(&[0x76]);
    let mut m = Sg1000Machine::new();
    m.load_rom(&text.code).expect("load text rom");
    m.step_frame().expect("text frame");
    // Left 8px border is backdrop (dark blue); x=8 is foreground (white).
    assert_eq!(Rgba::from_fb(m.framebuffer_rgba(), 256, 0, 0).b, 237);
    assert_eq!(Rgba::from_fb(m.framebuffer_rgba(), 256, 8, 0).r, 255);

    // Multicolor mode (mode 3) + 8x8 white sprite at (16, 16).
    let mut mc = Asm::new(0x0000);
    mc.vdp_reg(0xBF, 0, 0x00);
    mc.vdp_reg(0xBF, 1, 0x48); // Display on + M2
    mc.vdp_reg(0xBF, 2, 0x06); // Name table 0x1800
    mc.vdp_reg(0xBF, 4, 0x00); // Pattern table 0x0000
    mc.vdp_reg(0xBF, 5, 0x36); // SAT 0x1B00
    mc.vdp_reg(0xBF, 6, 0x01); // Sprite patterns 0x0800
    mc.vdp_vram_write_addr(0xBF, 0x0000);
    mc.ld_a(0x28); // Left green (2), right red (8)
    mc.out_n(0xBE);
    mc.vdp_vram_write_addr(0xBF, 0x0800);
    for _ in 0..8 {
        mc.ld_a(0xFF);
        mc.out_n(0xBE);
    }
    mc.vdp_vram_write_addr(0xBF, 0x1B00);
    mc.ld_a(15); // y = 15 + 1 = 16
    mc.out_n(0xBE);
    mc.ld_a(16); // x = 16
    mc.out_n(0xBE);
    mc.ld_a(0); // pattern 0
    mc.out_n(0xBE);
    mc.ld_a(15); // white
    mc.out_n(0xBE);
    mc.ld_a(0xD0); // end of SAT
    mc.out_n(0xBE);
    mc.emit(&[0x76]);
    m.load_rom(&mc.code).expect("load multicolor rom");
    m.step_frame().expect("multicolor frame");
    assert_eq!(Rgba::from_fb(m.framebuffer_rgba(), 256, 1, 1).g, 200);
    assert_eq!(Rgba::from_fb(m.framebuffer_rgba(), 256, 5, 1).r, 252);
    assert!(Rgba::from_fb(m.framebuffer_rgba(), 256, 18, 18).is_non_black());
    assert_eq!(Rgba::from_fb(m.framebuffer_rgba(), 256, 18, 18).r, 255);
}

#[test]
fn step_cycle_matches_step_frame_and_rejects_bad_sega_roms() {
    let mut a = Asm::new(0x0000);
    a.vdp_reg(0xBF, 0, 0x04);
    a.vdp_reg(0xBF, 1, 0x40);
    a.vdp_cram_write_addr(0xBF, 0);
    a.ld_a(0x2B);
    a.out_n(0xBE);
    a.sn_tone0(0x7F, 0x022, 2);
    let spin = a.here();
    a.emit(&[0x3C]); // INC A
    a.jp(spin);

    let mut by_frame = SmsMachine::new();
    let mut by_cycle = SmsMachine::new();
    assert!(by_frame.load_rom(&[]).is_err());
    assert!(by_frame.load_rom(&vec![0u8; 5 * 1024 * 1024]).is_err());
    assert!(Sg1000Machine::new().load_rom(&[]).is_err());
    assert!(GameGearMachine::new().load_rom(&[]).is_err());

    by_frame.load_rom(&a.code).expect("load frame machine");
    by_cycle.load_rom(&a.code).expect("load cycle machine");

    let cycles = by_frame.step_frame().expect("step frame");
    assert_eq!(cycles, 59_736);
    for _ in 0..cycles {
        assert_eq!(by_cycle.step_cycle().expect("step cycle"), 1);
    }
    assert_eq!(by_frame.snapshot(), by_cycle.snapshot());
    assert_eq!(by_frame.drain_audio_i16(), by_cycle.drain_audio_i16());
}
