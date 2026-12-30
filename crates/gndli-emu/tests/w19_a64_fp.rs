// SPDX-License-Identifier: MIT OR Apache-2.0
//! Regression tests for AArch64 scalar & NEON FP emulation (`frint*`, `fmadd`/`fmsub`/`fnmadd`/
//! `fnmsub`, NEON `fmla`/`fmls`, `fcvt*`, fixed-point `scvtf`/`ucvtf`/`fcvtzs`/`fcvtzu`,
//! `fjcvtzs`, FP16/NEON `fmov`, `fmin*`/`fmax*`, `mrs`/`msr fpcr`/`fpsr`, and compiler-generated
//! `libm` kernels) across `enable_hot_isa = false`, `enable_hot_isa = true`, and `exec_only = true`.

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use gndli_core::Address;
use gndli_emu::{EmuExit, Emulator, FpFlags, PagePerm, RoundingMode, Value};
use gndli_sleigh::{CompiledIsa, LanguageRegistry, RegistryLoadOptions};

const CODE_ADDR: u64 = 0x10_000;
const DATA_ADDR: u64 = 0x20_000;
const STACK_TOP: u64 = 0x30_800;
const PAGE_BYTES: u64 = 0x1_000;
const POISON_Q: [u8; 16] = [0xaa; 16];
const MIX_K: u64 = 0x9e37_79b9_7f4a_7c15;
const EXPECTED_A64_LIBM_HASH: u64 = 0x6177_d736_25d1_76bc;

// Compiler-generated (`clang --target=aarch64-linux-gnu -O2`) `a64_fp_libm_hash` exercising
// `ldp d`, `ldr d`, `fsqrt`, Cody-Waite `sin`/`cos` via `fmadd`, `frintm`/`frintp`/`frintz`/
// `frintx`, catastrophic-cancellation `fma(1+2^-52, 1-2^-52, -1)`, `fmov x, d`, and `ret`.
const A64_FP_LIBM_HASH_WORDS: &[u32] = &[
    0x6d47_8003,
    0xd27f_002a,
    0x6d40_0801,
    0x5280_00a8,
    0x6d41_1404,
    0xca08_0028,
    0x6d44_9c06,
    0xd240_002e,
    0x1e61_3801,
    0x1e61_c000,
    0xd27f_0430,
    0x1e62_3821,
    0x1e61_0822,
    0x1f44_1444,
    0x1f46_1c45,
    0x6d42_4006,
    0x1f44_1844,
    0x6d45_9807,
    0x1f45_1c45,
    0x1f44_4044,
    0x9e66_000f,
    0x1f45_1845,
    0x6d43_4006,
    0x1f44_1844,
    0x6d46_9807,
    0x1f45_1c45,
    0x6d48_c407,
    0x1f44_4044,
    0x1e65_40f2,
    0x1f45_1845,
    0x1e64_c0e6,
    0x1e65_c0e7,
    0x1e64_0844,
    0x9e66_0249,
    0x1f45_0c42,
    0x1e67_4223,
    0x9e66_00cb,
    0x9e66_00ec,
    0x1f44_0421,
    0xfd40_5406,
    0x9b09_7d49,
    0xd240_042a,
    0x6d49_9404,
    0x9b0b_7d4a,
    0xd27e_002b,
    0x9e66_006d,
    0x9b0c_7d6b,
    0x9e66_004c,
    0x1f45_1882,
    0x9b0d_7d08,
    0x9e66_002d,
    0x9b0c_7c2c,
    0xd241_01ad,
    0x9b0d_7dcd,
    0x9e66_004e,
    0xca0c_01ec,
    0x9b0e_7e0e,
    0xca09_0189,
    0xca0a_0129,
    0xca0b_0129,
    0xca08_0128,
    0xca08_01a8,
    0xca0e_0100,
    0xd65f_03c0,
];

#[derive(Clone, Copy)]
struct Mode {
    hot: bool,
    exec_only: bool,
}

const MODES: [Mode; 3] = [
    Mode {
        hot: false,
        exec_only: false,
    },
    Mode {
        hot: true,
        exec_only: false,
    },
    Mode {
        hot: true,
        exec_only: true,
    },
];

fn load_a64(mode: Mode) -> Arc<CompiledIsa> {
    static REF_FULL: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    static HOT_FULL: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    static HOT_EXEC: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    let slot = match (mode.hot, mode.exec_only) {
        (false, _) => &REF_FULL,
        (true, false) => &HOT_FULL,
        (true, true) => &HOT_EXEC,
    };
    Arc::clone(slot.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
        let mut reg = LanguageRegistry::new();
        assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
        let opts = match (mode.hot, mode.exec_only) {
            (false, _) => RegistryLoadOptions::default(),
            (true, false) => RegistryLoadOptions::with_hot_isa(),
            (true, true) => RegistryLoadOptions::fast_exec(),
        };
        let isa = reg
            .load_language_with_options("AARCH64:LE:64:v8A", Some("default"), opts)
            .expect("load aarch64");
        Arc::new(isa)
    }))
}

fn pack_words(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn new_emu(isa: Arc<CompiledIsa>, words: &[u32]) -> Emulator {
    let ram = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(isa);
    for (base, perm) in [
        (CODE_ADDR, PagePerm::RWX | PagePerm::INIT),
        (DATA_ADDR, PagePerm::RW | PagePerm::INIT),
        (STACK_TOP - 0x800, PagePerm::RW | PagePerm::INIT),
    ] {
        emu.mmu_mut()
            .map_range(Address::new(ram, base), PAGE_BYTES, perm)
            .expect("map");
    }
    let code = pack_words(words);
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, CODE_ADDR), &code, true)
        .expect("write code");
    emu.set_pc(Address::new(ram, CODE_ADDR));
    emu.set_reg("sp", u128::from(STACK_TOP)).expect("sp");
    for (i, &w) in words.iter().enumerate() {
        if w == 0xd420_0000 {
            emu.add_breakpoint(Address::new(ram, CODE_ADDR + (i as u64) * 4));
        }
    }
    emu
}

fn write_q(emu: &mut Emulator, idx: usize, bytes: [u8; 16]) {
    let name = format!("q{idx}");
    let vn = emu
        .isa_info()
        .registers
        .varnode_by_name(&name)
        .expect(&name);
    let val = Value::from_le_bytes(&bytes).expect("q16");
    emu.cpu_mut().write_varnode(vn, &val).expect("write q");
}

fn write_q_u64s(emu: &mut Emulator, idx: usize, lo: u64, hi: u64) {
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&lo.to_le_bytes());
    b[8..].copy_from_slice(&hi.to_le_bytes());
    write_q(emu, idx, b);
}

fn write_q_u32s(emu: &mut Emulator, idx: usize, lanes: [u32; 4]) {
    let mut b = [0u8; 16];
    for (i, w) in lanes.iter().enumerate() {
        b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    write_q(emu, idx, b);
}

fn write_q_u16s(emu: &mut Emulator, idx: usize, lanes: [u16; 8]) {
    let mut b = [0u8; 16];
    for (i, h) in lanes.iter().enumerate() {
        b[i * 2..i * 2 + 2].copy_from_slice(&h.to_le_bytes());
    }
    write_q(emu, idx, b);
}

fn read_q_u64s(emu: &Emulator, idx: usize) -> [u64; 2] {
    let name = format!("q{idx}");
    let vn = emu
        .isa_info()
        .registers
        .varnode_by_name(&name)
        .expect(&name);
    let val = emu.cpu().read_varnode(vn).expect(&name);
    let b = val.as_le_bytes();
    [
        u64::from_le_bytes(b[..8].try_into().expect("lo")),
        u64::from_le_bytes(b[8..16].try_into().expect("hi")),
    ]
}

fn read_q_u32s(emu: &Emulator, idx: usize) -> [u32; 4] {
    let [lo, hi] = read_q_u64s(emu, idx);
    [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32]
}

fn read_q_u16s(emu: &Emulator, idx: usize) -> [u16; 8] {
    let name = format!("q{idx}");
    let vn = emu
        .isa_info()
        .registers
        .varnode_by_name(&name)
        .expect(&name);
    let val = emu.cpu().read_varnode(vn).expect(&name);
    let b = val.as_le_bytes();
    let mut out = [0u16; 8];
    for i in 0..8 {
        out[i] = u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]);
    }
    out
}

fn poison_qs(emu: &mut Emulator, range: core::ops::Range<usize>) {
    for i in range {
        write_q(emu, i, POISON_Q);
    }
}

#[test]
fn aarch64_scalar_frint_all_modes_and_edges() {
    // frintn d1,d0; frintp d2,d0; frintm d3,d0; frintz d4,d0; frinta d5,d0;
    // frintx d6,d0; frinti d7,d0; frint32z d8,d0; frint32x d9,d0;
    // frint64z d10,d0; frint64x d11,d0; brk #0
    const FRINT_D: &[u32] = &[
        0x1e64_4001,
        0x1e64_c002,
        0x1e65_4003,
        0x1e65_c004,
        0x1e66_4005,
        0x1e67_4006,
        0x1e67_c007,
        0x1e68_4008,
        0x1e68_c009,
        0x1e69_400a,
        0x1e69_c00b,
        0xd420_0000,
    ];
    // Same sequence on s0 -> s1..s11
    const FRINT_S: &[u32] = &[
        0x1e24_4001,
        0x1e24_c002,
        0x1e25_4003,
        0x1e25_c004,
        0x1e26_4005,
        0x1e27_4006,
        0x1e27_c007,
        0x1e28_4008,
        0x1e28_c009,
        0x1e29_400a,
        0x1e29_c00b,
        0xd420_0000,
    ];
    // frint{n,p,m,z,a,x,i} h1..h7, h0; brk #0
    const FRINT_H: &[u32] = &[
        0x1ee4_4001,
        0x1ee4_c002,
        0x1ee5_4003,
        0x1ee5_c004,
        0x1ee6_4005,
        0x1ee7_4006,
        0x1ee7_c007,
        0xd420_0000,
    ];

    for mode in MODES {
        let isa = load_a64(mode);

        // 1) f64: -2.75 under RNE (and verify qN upper [127:64] zeroed!)
        let mut emu = new_emu(Arc::clone(&isa), FRINT_D);
        poison_qs(&mut emu, 1..12);
        write_q_u64s(&mut emu, 0, (-2.75f64).to_bits(), 0xdead_beef_cafe_babe);
        assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));
        let want_d = [
            -3.0f64, -2.0, -3.0, -2.0, -3.0, -3.0, -3.0, -2.0, -3.0, -2.0, -3.0,
        ];
        for (i, w) in want_d.iter().enumerate() {
            assert_eq!(read_q_u64s(&emu, i + 1), [w.to_bits(), 0], "d{}", i + 1);
        }
        assert!(emu.cpu().fp.flags.contains(FpFlags::INEXACT));
        assert!(!emu.cpu().fp.flags.contains(FpFlags::INVALID_OP));

        // 2) Signed-zero & tie-breaking on -0.5 and -2.5 (ties-to-even vs ties-away)
        let mut emu = new_emu(Arc::clone(&isa), FRINT_D);
        write_q_u64s(&mut emu, 0, (-0.5f64).to_bits(), 0);
        assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));
        assert_eq!(read_q_u64s(&emu, 1)[0], (-0.0f64).to_bits()); // frintn(-0.5) == -0.0
        assert_eq!(read_q_u64s(&emu, 2)[0], (-0.0f64).to_bits()); // frintp(-0.5) == -0.0
        assert_eq!(read_q_u64s(&emu, 3)[0], (-1.0f64).to_bits()); // frintm(-0.5) == -1.0
        assert_eq!(read_q_u64s(&emu, 4)[0], (-0.0f64).to_bits()); // frintz(-0.5) == -0.0
        assert_eq!(read_q_u64s(&emu, 5)[0], (-1.0f64).to_bits()); // frinta(-0.5) == -1.0

        // 3) frint{n,p,m,z,a,i} MUST NOT set IXC; frintx MUST set IXC!
        let only_non_ixc = &[
            0x1e64_4001,
            0x1e64_c002,
            0x1e65_4003,
            0x1e65_c004,
            0x1e66_4005,
            0x1e67_c007,
            0xd420_0000,
        ];
        let mut emu = new_emu(Arc::clone(&isa), only_non_ixc);
        write_q_u64s(&mut emu, 0, (-2.5f64).to_bits(), 0);
        assert!(matches!(emu.run(32), EmuExit::Breakpoint(_)));
        assert_eq!(read_q_u64s(&emu, 1)[0], (-2.0f64).to_bits()); // frintn(-2.5) == -2.0
        assert_eq!(read_q_u64s(&emu, 5)[0], (-3.0f64).to_bits()); // frinta(-2.5) == -3.0
        assert_eq!(emu.cpu().fp.flags, FpFlags::empty());

        // 4) Out-of-range +1e20 & sNaN on FRINT* + FRINT{32,64}* + FPCR.DN=1
        let mut emu = new_emu(Arc::clone(&isa), FRINT_D);
        write_q_u64s(&mut emu, 0, 1.0e20f64.to_bits(), 0);
        assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));
        assert_eq!(read_q_u64s(&emu, 1)[0], 1.0e20f64.to_bits());
        assert_eq!(read_q_u64s(&emu, 8)[0], (-2_147_483_648.0f64).to_bits());
        assert_eq!(read_q_u64s(&emu, 10)[0], (-(2.0f64.powi(63))).to_bits());
        assert!(emu.cpu().fp.flags.contains(FpFlags::INVALID_OP));

        let mut emu = new_emu(Arc::clone(&isa), FRINT_D);
        emu.cpu_mut().fp.default_nan = true;
        write_q_u64s(&mut emu, 0, 0x7ff0_0000_0000_0007, 0); // sNaN
        assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));
        assert_eq!(read_q_u64s(&emu, 1)[0], 0x7ff8_0000_0000_0000);
        assert_eq!(read_q_u64s(&emu, 8)[0], (-2_147_483_648.0f64).to_bits());
        assert!(emu.cpu().fp.flags.contains(FpFlags::INVALID_OP));

        // 5) f32 (-3.5) verifying [127:32] upper-bit zeroing
        let mut emu = new_emu(Arc::clone(&isa), FRINT_S);
        poison_qs(&mut emu, 1..12);
        write_q_u32s(&mut emu, 0, [(-3.5f32).to_bits(), 0x1111_2222, 0, 0]);
        assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));
        assert_eq!(read_q_u32s(&emu, 1), [(-4.0f32).to_bits(), 0, 0, 0]); // frintn(-3.5) == -4
        assert_eq!(read_q_u32s(&emu, 2), [(-3.0f32).to_bits(), 0, 0, 0]); // frintp(-3.5) == -3
        assert_eq!(read_q_u32s(&emu, 3), [(-4.0f32).to_bits(), 0, 0, 0]); // frintm(-3.5) == -4
        assert_eq!(read_q_u32s(&emu, 4), [(-3.0f32).to_bits(), 0, 0, 0]); // frintz(-3.5) == -3
        assert_eq!(read_q_u32s(&emu, 5), [(-4.0f32).to_bits(), 0, 0, 0]); // frinta(-3.5) == -4

        // 6) f16 (-2.75 = 0xc180) verifying [127:16] upper-bit zeroing
        let mut emu = new_emu(Arc::clone(&isa), FRINT_H);
        poison_qs(&mut emu, 1..8);
        write_q_u16s(&mut emu, 0, [0xc180, 0xbeef, 0, 0, 0, 0, 0, 0]);
        assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));
        assert_eq!(read_q_u16s(&emu, 1), [0xc200, 0, 0, 0, 0, 0, 0, 0]); // -3.0h
        assert_eq!(read_q_u16s(&emu, 2), [0xc000, 0, 0, 0, 0, 0, 0, 0]); // -2.0h
        assert_eq!(read_q_u16s(&emu, 3), [0xc200, 0, 0, 0, 0, 0, 0, 0]); // -3.0h
        assert_eq!(read_q_u16s(&emu, 4), [0xc000, 0, 0, 0, 0, 0, 0, 0]); // -2.0h
    }
}

#[test]
fn aarch64_neon_frint_and_upper_zeroing() {
    // frint{n,p,m,z,a,x,i} v1..v7.2d, v0.2d; frint32z v8.2d, v0.2d; frint64x v9.2d, v0.2d;
    // frintm v10.2s, v12.2s; frintp v11.4s, v12.4s; frintz v13.4h, v14.4h; frintx v15.8h, v14.8h;
    const CODE: &[u32] = &[
        0x4e61_8801,
        0x4ee1_8802,
        0x4e61_9803,
        0x4ee1_9804,
        0x6e61_8805,
        0x6e61_9806,
        0x6ee1_9807,
        0x4e61_e808,
        0x6e61_f809,
        0x0e21_998a,
        0x4ea1_898b,
        0x0ef9_99cd,
        0x6e79_99cf,
        0xd420_0000,
    ];
    for mode in MODES {
        let mut emu = new_emu(load_a64(mode), CODE);
        poison_qs(&mut emu, 1..16);
        write_q_u64s(&mut emu, 0, (-2.5f64).to_bits(), 2.5f64.to_bits());
        write_q_u32s(
            &mut emu,
            12,
            [
                (-2.75f32).to_bits(),
                (-0.5f32).to_bits(),
                0.25f32.to_bits(),
                (-0.0f32).to_bits(),
            ],
        );
        // -2.75h=0xc180, +2.75h=0x4180, -0.5h=0xb800, +1.5h=0x3e00
        write_q_u16s(
            &mut emu,
            14,
            [0xc180, 0x4180, 0xb800, 0x3e00, 0xc180, 0, 0, 0],
        );
        assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));

        assert_eq!(
            read_q_u64s(&emu, 1),
            [(-2.0f64).to_bits(), 2.0f64.to_bits()]
        );
        assert_eq!(
            read_q_u64s(&emu, 2),
            [(-2.0f64).to_bits(), 3.0f64.to_bits()]
        );
        assert_eq!(
            read_q_u64s(&emu, 3),
            [(-3.0f64).to_bits(), 2.0f64.to_bits()]
        );
        assert_eq!(
            read_q_u64s(&emu, 4),
            [(-2.0f64).to_bits(), 2.0f64.to_bits()]
        );
        assert_eq!(
            read_q_u64s(&emu, 5),
            [(-3.0f64).to_bits(), 3.0f64.to_bits()]
        );
        assert_eq!(
            read_q_u64s(&emu, 8),
            [(-2.0f64).to_bits(), 2.0f64.to_bits()]
        );
        assert_eq!(
            read_q_u64s(&emu, 9),
            [(-2.0f64).to_bits(), 2.0f64.to_bits()]
        );
        // 64-bit .2s MUST zero upper 64 bits [127:64]!
        assert_eq!(
            read_q_u32s(&emu, 10),
            [(-3.0f32).to_bits(), (-1.0f32).to_bits(), 0, 0]
        );
        assert_eq!(
            read_q_u32s(&emu, 11),
            [
                (-2.0f32).to_bits(),
                (-0.0f32).to_bits(),
                1.0f32.to_bits(),
                (-0.0f32).to_bits()
            ]
        );
        // 64-bit .4h MUST zero upper 64 bits [127:64]!
        assert_eq!(
            read_q_u16s(&emu, 13),
            [0xc000, 0x4000, 0x8000, 0x3c00, 0, 0, 0, 0]
        );
        assert_eq!(
            read_q_u16s(&emu, 15),
            [0xc200, 0x4200, 0x8000, 0x4000, 0xc200, 0, 0, 0]
        );
    }
}

#[test]
fn aarch64_scalar_and_neon_fma_single_rounding() {
    // fmadd d4,d1,d2,d3; fmsub d5,d1,d2,d3; fnmadd d6,d1,d2,d3; fnmsub d7,d1,d2,d3;
    // fmadd..fnmsub s8..s11, s1,s2,s3; fmadd h12,h1,h2,h3; fnmsub h13,h1,h2,h3; brk #0
    const SCALAR_FMA: &[u32] = &[
        0x1f42_0c24,
        0x1f42_8c25,
        0x1f62_0c26,
        0x1f62_8c27,
        0x1f02_0c28,
        0x1f02_8c29,
        0x1f22_0c2a,
        0x1f22_8c2b,
        0x1fc2_0c2c,
        0x1fe2_8c2d,
        0xd420_0000,
    ];
    // Vector & indexed NEON fmla/fmls (.2d, .2s, .4s, .4h, scalar d/s/h)
    const NEON_FMA: &[u32] = &[
        0x4e62_cc24,
        0x4ee2_cc25,
        0x0e28_cce6,
        0x4ea8_cce9,
        0x4fc2_182a,
        0x4fc2_502b,
        0x4fa8_18ec,
        0x5fc2_582d,
        0x5f88_18ee,
        0x0e51_0e0f,
        0x5f3f_5212,
        0xd420_0000,
    ];
    let p_hi = 1.0f64 + 2.0f64.powi(-52);
    let p_lo = 1.0f64 - 2.0f64.powi(-52);
    let neg_2m104 = (-2.0f64.powi(-104)).to_bits(); // 0xb970_0000_0000_0000
    let pos_2m104 = (2.0f64.powi(-104)).to_bits(); // 0x3970_0000_0000_0000

    for mode in MODES {
        let isa = load_a64(mode);

        // 1) Scalar catastrophic cancellation & all 4 ARMv8 sign definitions
        let mut emu = new_emu(Arc::clone(&isa), SCALAR_FMA);
        poison_qs(&mut emu, 4..14);
        write_q_u64s(&mut emu, 1, p_hi.to_bits(), 0);
        write_q_u64s(&mut emu, 2, p_lo.to_bits(), 0);
        write_q_u64s(&mut emu, 3, (-1.0f64).to_bits(), 0);
        assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));
        // FMADD(n,m,a) = a + n*m = -1 + (1 - 2^-104) = -2^-104
        assert_eq!(read_q_u64s(&emu, 4), [neg_2m104, 0]);
        // FMSUB(n,m,a) = a - n*m = -1 - (1 - 2^-104) = -2.0 (rounded)
        assert_eq!(read_q_u64s(&emu, 5), [(-2.0f64).to_bits(), 0]);
        // FNMADD(n,m,a) = -(a + n*m) = +2^-104
        assert_eq!(read_q_u64s(&emu, 6), [pos_2m104, 0]);
        // FNMSUB(n,m,a) = -(a - n*m) = +2.0
        assert_eq!(read_q_u64s(&emu, 7), [2.0f64.to_bits(), 0]);

        // Scalar exact sign-check on (n=2.0, m=3.0, a=10.0) for f64, f32, f16
        let mut emu = new_emu(Arc::clone(&isa), SCALAR_FMA);
        poison_qs(&mut emu, 4..14);
        write_q_u64s(&mut emu, 1, 2.0f64.to_bits(), 0);
        write_q_u64s(&mut emu, 2, 3.0f64.to_bits(), 0);
        write_q_u64s(&mut emu, 3, 10.0f64.to_bits(), 0);
        assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));
        assert_eq!(read_q_u64s(&emu, 4), [16.0f64.to_bits(), 0]); //  10 + 6 =  16
        assert_eq!(read_q_u64s(&emu, 5), [4.0f64.to_bits(), 0]); //  10 - 6 =   4
        assert_eq!(read_q_u64s(&emu, 6), [(-16.0f64).to_bits(), 0]); // -10 - 6 = -16
        assert_eq!(read_q_u64s(&emu, 7), [(-4.0f64).to_bits(), 0]); // -10 + 6 =  -4

        let mut emu = new_emu(Arc::clone(&isa), SCALAR_FMA);
        poison_qs(&mut emu, 8..14);
        let s_hi = 1.0f32 + 2.0f32.powi(-23);
        let s_lo = 1.0f32 - 2.0f32.powi(-23);
        write_q_u32s(&mut emu, 1, [s_hi.to_bits(), 0, 0, 0]);
        write_q_u32s(&mut emu, 2, [s_lo.to_bits(), 0, 0, 0]);
        write_q_u32s(&mut emu, 3, [(-1.0f32).to_bits(), 0, 0, 0]);
        assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));
        assert_eq!(
            read_q_u32s(&emu, 8),
            [(-2.0f32.powi(-46)).to_bits(), 0, 0, 0]
        );
        assert_eq!(
            read_q_u32s(&emu, 10),
            [(2.0f32.powi(-46)).to_bits(), 0, 0, 0]
        );

        // 2) NEON vector & indexed FMLA/FMLS (incl. catastrophic cancellation + upper-zeroing)
        let mut emu = new_emu(Arc::clone(&isa), NEON_FMA);
        poison_qs(&mut emu, 4..19);
        write_q_u64s(&mut emu, 1, p_hi.to_bits(), 2.0f64.to_bits());
        write_q_u64s(&mut emu, 2, p_lo.to_bits(), 3.0f64.to_bits());
        write_q_u64s(&mut emu, 4, (-1.0f64).to_bits(), 10.0f64.to_bits());
        write_q_u64s(&mut emu, 5, 1.0f64.to_bits(), 10.0f64.to_bits());
        write_q_u32s(
            &mut emu,
            6,
            [1.0f32.to_bits(), 2.0f32.to_bits(), 0xdead, 0xbeef],
        );
        write_q_u32s(
            &mut emu,
            7,
            [
                2.0f32.to_bits(),
                3.0f32.to_bits(),
                4.0f32.to_bits(),
                5.0f32.to_bits(),
            ],
        );
        write_q_u32s(
            &mut emu,
            8,
            [
                10.0f32.to_bits(),
                20.0f32.to_bits(),
                30.0f32.to_bits(),
                40.0f32.to_bits(),
            ],
        );
        write_q_u32s(&mut emu, 9, [100.0f32.to_bits(); 4]);
        write_q_u64s(&mut emu, 10, 1.0f64.to_bits(), 2.0f64.to_bits());
        write_q_u64s(&mut emu, 11, 1.0f64.to_bits(), 2.0f64.to_bits());
        write_q_u32s(&mut emu, 12, [1.0f32.to_bits(); 4]);
        write_q_u64s(&mut emu, 13, 10.0f64.to_bits(), 0xaaaa_bbbb_cccc_dddd);
        write_q_u32s(&mut emu, 14, [5.0f32.to_bits(), 0x1234_5678, 0, 0]);
        // FP16: 1.0h=0x3c00, 2.0h=0x4000, 3.0h=0x4200, 4.0h=0x4400
        write_q_u16s(
            &mut emu,
            15,
            [0x3c00, 0x3c00, 0x3c00, 0x4000, 0xffff, 0xffff, 0, 0],
        );
        write_q_u16s(&mut emu, 16, [0x4000, 0x4200, 0x4000, 0x4200, 0, 0, 0, 0]);
        write_q_u16s(&mut emu, 17, [0x4200, 0x4000, 0x3c00, 0x4000, 0, 0, 0, 0]);
        write_q_u16s(&mut emu, 18, [0x4900, 0xdead, 0, 0, 0, 0, 0, 0]); // 10.0h = 0x4900
        assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));

        // v4.2d = fmla: [-2^-104, 16.0]
        assert_eq!(read_q_u64s(&emu, 4), [neg_2m104, 16.0f64.to_bits()]);
        // v5.2d = fmls: [+2^-104, 4.0] (catches Ghidra's v1*v0 typo!)
        assert_eq!(read_q_u64s(&emu, 5), [pos_2m104, 4.0f64.to_bits()]);
        // v6.2s = fmla: [21.0, 62.0, 0, 0] (upper 64 bits zeroed!)
        assert_eq!(
            read_q_u32s(&emu, 6),
            [21.0f32.to_bits(), 62.0f32.to_bits(), 0, 0]
        );
        // v9.4s = fmls: [80, 40, -20, -100]
        assert_eq!(
            read_q_u32s(&emu, 9),
            [
                80.0f32.to_bits(),
                40.0f32.to_bits(),
                (-20.0f32).to_bits(),
                (-100.0f32).to_bits()
            ]
        );
        // v10.2d = fmla v1.2d, v2.d[1]=3.0: [1 + 3*(1+2^-52), 2 + 6 = 8]
        assert_eq!(
            read_q_u64s(&emu, 10),
            [p_hi.mul_add(3.0, 1.0).to_bits(), 8.0f64.to_bits()]
        );
        // v11.2d = fmls v1.2d, v2.d[0]=1-2^-52: [1 - (1-2^-104) = +2^-104, 2 - 2*(1-2^-52)]
        assert_eq!(
            read_q_u64s(&emu, 11),
            [pos_2m104, (-2.0f64).mul_add(p_lo, 2.0).to_bits()]
        );
        // v12.4s = fmla v7.4s, v8.s[3]=40.0: [81, 121, 161, 201]
        assert_eq!(
            read_q_u32s(&emu, 12),
            [
                81.0f32.to_bits(),
                121.0f32.to_bits(),
                161.0f32.to_bits(),
                201.0f32.to_bits()
            ]
        );
        // d13 = fmls d1, v2.d[1]=3.0: [10 - 3*(1+2^-52), 0]
        assert_eq!(
            read_q_u64s(&emu, 13),
            [(-p_hi).mul_add(3.0, 10.0).to_bits(), 0]
        );
        // s14 = fmla s7=2.0, v8.s[2]=30.0: [65.0, 0, 0, 0]
        assert_eq!(read_q_u32s(&emu, 14), [65.0f32.to_bits(), 0, 0, 0]);
        // v15.4h = fmla: [1+2*3=7 (0x4700), 1+3*2=7 (0x4700), 1+2*1=3 (0x4200), 2+3*2=8 (0x4800), 0..0]
        assert_eq!(
            read_q_u16s(&emu, 15),
            [0x4700, 0x4700, 0x4200, 0x4800, 0, 0, 0, 0]
        );
        // h18 = fmls h18=10, h16=2, v15.h[3]=8 (updated by previous insn!) -> 10 - 16 = -6.0h (0xc600)
        assert_eq!(read_q_u16s(&emu, 18), [0xc600, 0, 0, 0, 0, 0, 0, 0]);
    }
}

#[test]
fn aarch64_fcvt_fixed_fmov_and_fjcvtzs() {
    const FCVT_ALL: &[u32] = &[
        0x9e60_0000,
        0x9e61_0001,
        0x9e68_0002,
        0x9e69_0003,
        0x9e70_0004,
        0x9e71_0005,
        0x9e78_0006,
        0x9e79_0007,
        0x9e64_0008,
        0x9e65_0009,
        0x1e20_002a,
        0x1e31_002b,
        0x1ef8_004c,
        0x9ee9_004d,
        0x4ee1_b803,
        0x6e61_b804,
        0x5ee1_a805,
        0x7ea1_b826,
        0x4e61_d867,
        0x2e21_d928,
        0x5e61_d8aa,
        0x7e21_d8cb,
        0xd420_0000,
    ];
    const FIXED_FMOV_FJ: &[u32] = &[
        0x9e58_e000,
        0x1e19_f021,
        0x9e58_0002,
        0x9e42_0063,
        0x9e43_0484,
        0x4f78_e4c5,
        0x4f78_fca7,
        0x1ee6_0048,
        0x1ee7_0129,
        0x0f03_f68a,
        0x4f04_f48b,
        0x6f03_f68c,
        0x0f03_fe8d,
        0x1e7e_01ce,
        0xd420_0000,
    ];
    for mode in MODES {
        let isa = load_a64(mode);

        // 1) All 10 FCVT{N,P,M,Z,A}{S,U} on +2.5 and -2.5 + NaN->0 check
        let mut emu = new_emu(Arc::clone(&isa), FCVT_ALL);
        poison_qs(&mut emu, 3..12);
        write_q_u64s(&mut emu, 0, 2.5f64.to_bits(), (-2.75f64).to_bits());
        write_q_u32s(&mut emu, 1, [3.5f32.to_bits(), 0, 0, 0]);
        write_q_u16s(&mut emu, 2, [0xc180, 0, 0, 0, 0, 0, 0, 0]); // -2.75h
        write_q_u32s(&mut emu, 9, [42u32, 0xffff_fffe, 0, 0]);
        assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));
        assert_eq!(emu.get_reg("x0").expect("x0"), 2); // fcvtns(2.5) == 2
        assert_eq!(emu.get_reg("x1").expect("x1"), 2); // fcvtnu(2.5) == 2
        assert_eq!(emu.get_reg("x2").expect("x2"), 3); // fcvtps(2.5) == 3
        assert_eq!(emu.get_reg("x3").expect("x3"), 3); // fcvtpu(2.5) == 3
        assert_eq!(emu.get_reg("x4").expect("x4"), 2); // fcvtms(2.5) == 2
        assert_eq!(emu.get_reg("x5").expect("x5"), 2); // fcvtmu(2.5) == 2
        assert_eq!(emu.get_reg("x6").expect("x6"), 2); // fcvtzs(2.5) == 2
        assert_eq!(emu.get_reg("x7").expect("x7"), 2); // fcvtzu(2.5) == 2
        assert_eq!(emu.get_reg("x8").expect("x8"), 3); // fcvtas(2.5) == 3
        assert_eq!(emu.get_reg("x9").expect("x9"), 3); // fcvtau(2.5) == 3
        assert_eq!(emu.get_reg("x10").expect("x10"), 4); // fcvtns w10, s1 (3.5 -> 4)
        assert_eq!(emu.get_reg("x11").expect("x11"), 3); // fcvtmu w11, s1 (3.5 -> 3)
        assert_eq!(
            emu.get_reg("x12").expect("x12") as u64,
            u64::from((-2i32) as u32)
        );
        assert_eq!(emu.get_reg("x13").expect("x13"), 0); // fcvtpu x13, -2.75h -> clamped 0
        assert_eq!(read_q_u64s(&emu, 3), [2, (-2i64) as u64]); // fcvtzs v3.2d
        assert_eq!(read_q_u64s(&emu, 4), [2, 0]); // fcvtmu v4.2d (-2.75 -> 0)
        assert_eq!(read_q_u64s(&emu, 5), [3, 0]); // fcvtps d5, d0
        assert_eq!(read_q_u32s(&emu, 6), [3, 0, 0, 0]); // fcvtzu s6, s1
        assert_eq!(
            read_q_u64s(&emu, 7),
            [2.0f64.to_bits(), (-2.0f64).to_bits()]
        );
        assert_eq!(
            read_q_u32s(&emu, 8),
            [42.0f32.to_bits(), (0xffff_fffeu32 as f32).to_bits(), 0, 0]
        );
        assert_eq!(read_q_u64s(&emu, 10), [3.0f64.to_bits(), 0]);
        assert_eq!(read_q_u32s(&emu, 11), [3.0f32.to_bits(), 0, 0, 0]);

        // NaN -> 0 + IOC for fcvtzs/fcvtzu
        let mut emu = new_emu(Arc::clone(&isa), &[0x9e78_0000, 0x9e79_0001, 0xd420_0000]);
        write_q_u64s(&mut emu, 0, 0x7ff8_0000_0000_0001, 0);
        assert!(matches!(emu.run(16), EmuExit::Breakpoint(_)));
        assert_eq!(emu.get_reg("x0").expect("x0"), 0);
        assert_eq!(emu.get_reg("x1").expect("x1"), 0);
        assert!(emu.cpu().fp.flags.contains(FpFlags::INVALID_OP));

        // 2) Fixed-point (#8, #4, #63, #64), FP16 fmov, NEON fmov #imm, FJCVTZS
        let mut emu = new_emu(Arc::clone(&isa), FIXED_FMOV_FJ);
        poison_qs(&mut emu, 3..14);
        write_q_u64s(&mut emu, 0, 0.25f64.to_bits(), 0);
        write_q_u32s(&mut emu, 1, [(-1.5f32).to_bits(), 0, 0, 0]); // catches Ghidra FloatAbs bug!
        write_q_u16s(&mut emu, 2, [0x3d00, 0, 0, 0, 0, 0, 0, 0]); // 1.25h
        emu.set_reg("x3", u128::from((-1i64) as u64)).expect("x3");
        emu.set_reg("x4", u128::from(1u64 << 63)).expect("x4");
        write_q_u64s(&mut emu, 6, 512, (-256i64) as u64);
        emu.set_reg("x9", 0xdead_3d00).expect("x9");
        write_q_u64s(&mut emu, 14, (4_294_967_296.0 + 7.5f64).to_bits(), 0);
        assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));
        assert_eq!(emu.get_reg("x0").expect("fcvtzs #8"), 64); // 0.25 * 256 = 64
        assert_eq!(emu.get_reg("x1").expect("fcvtzu #4 neg"), 0); // -1.5 * 16 clamped to 0
        assert_eq!(
            emu.get_reg("x2").expect("fcvtzs #64"),
            u128::from(1u64 << 62)
        );
        assert_eq!(read_q_u64s(&emu, 3), [(-2.0f64.powi(-64)).to_bits(), 0]);
        assert_eq!(read_q_u64s(&emu, 4), [1.0f64.to_bits(), 0]); // 2^63 / 2^63 = 1.0
        assert_eq!(
            read_q_u64s(&emu, 5),
            [2.0f64.to_bits(), (-1.0f64).to_bits()]
        );
        assert_eq!(read_q_u64s(&emu, 7), [512, (-256i64) as u64]);
        assert_eq!(emu.get_reg("x8").expect("fmov w8, h2"), 0x3d00);
        assert_eq!(read_q_u16s(&emu, 9), [0x3d00, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            read_q_u32s(&emu, 10),
            [1.25f32.to_bits(), 1.25f32.to_bits(), 0, 0]
        );
        assert_eq!(read_q_u32s(&emu, 11), [(-2.5f32).to_bits(); 4]);
        assert_eq!(read_q_u64s(&emu, 12), [1.25f64.to_bits(); 2]);
        assert_eq!(
            read_q_u16s(&emu, 13),
            [0x3d00, 0x3d00, 0x3d00, 0x3d00, 0, 0, 0, 0]
        );
        assert_eq!(emu.get_reg("x14").expect("fjcvtzs"), 7);
        assert_eq!(emu.get_reg("ZR").expect("ZR"), 0); // out-of-range + fractional -> Z=0

        // FJCVTZS exact in-range +42.0 -> Z=1; -0.0 -> Z=0; finite out-of-range -> IOC-only;
        // in-range fractional -> IXC-only; FZ=1 positive subnormal -> Z=0 + IDC-only!
        let fj_run = |bits: u64, fz: bool| {
            let mut e = new_emu(Arc::clone(&isa), &[0x1e7e_01ce, 0xd420_0000]);
            e.cpu_mut().fp.daz = fz;
            e.cpu_mut().fp.ftz = fz;
            write_q_u64s(&mut e, 14, bits, 0);
            assert!(matches!(e.run(16), EmuExit::Breakpoint(_)));
            e
        };
        let e = fj_run(42.0f64.to_bits(), false);
        assert_eq!(e.get_reg("x14").expect("x14"), 42);
        assert_eq!(e.get_reg("ZR").expect("ZR"), 1);
        assert_eq!(e.cpu().fp.flags, FpFlags::empty());

        let e = fj_run((-0.0f64).to_bits(), false);
        assert_eq!(e.get_reg("x14").expect("x14"), 0);
        assert_eq!(e.get_reg("ZR").expect("ZR"), 0);
        assert_eq!(e.cpu().fp.flags, FpFlags::empty());

        // Finite out-of-range: 2^31, -2^31-1, 2^32+7.5, 2^60 -> IOC-only (NO IXC), Z=0
        for (val, want_w) in [
            (2_147_483_648.0f64, 0x8000_0000u128),
            (-2_147_483_649.0f64, 0x7fff_ffffu128),
            (4_294_967_296.0 + 7.5f64, 7u128),
            (2.0f64.powi(60), 0u128),
        ] {
            let e = fj_run(val.to_bits(), false);
            assert_eq!(e.get_reg("x14").expect("x14"), want_w);
            assert_eq!(e.get_reg("ZR").expect("ZR"), 0);
            assert_eq!(e.cpu().fp.flags, FpFlags::INVALID_OP);
        }
        // In-range fractional 7.5 -> IXC-only, Z=0
        let e = fj_run(7.5f64.to_bits(), false);
        assert_eq!(e.get_reg("x14").expect("x14"), 7);
        assert_eq!(e.get_reg("ZR").expect("ZR"), 0);
        assert_eq!(e.cpu().fp.flags, FpFlags::INEXACT);

        // Positive subnormal (+2^-1074) with FPCR.FZ=1 -> Z=0 + DENORMAL (IDC)-only!
        let e = fj_run(0x0000_0000_0000_0001, true);
        assert_eq!(e.get_reg("x14").expect("x14"), 0);
        assert_eq!(e.get_reg("ZR").expect("ZR"), 0);
        assert_eq!(e.cpu().fp.flags, FpFlags::DENORMAL);

        // NEON fmulx subnormal output with FPCR.FZ=1 flushes to zero + UFC|IXC
        let mut e_mx = new_emu(Arc::clone(&isa), &[0x4e61_dc14, 0xd420_0000]);
        e_mx.cpu_mut().fp.ftz = true;
        e_mx.cpu_mut().fp.daz = true;
        write_q_u64s(&mut e_mx, 0, 2.0f64.powi(-600).to_bits(), 0);
        write_q_u64s(&mut e_mx, 1, 2.0f64.powi(-450).to_bits(), 0);
        assert!(matches!(e_mx.run(16), EmuExit::Breakpoint(_)));
        assert_eq!(read_q_u64s(&e_mx, 20), [0.0f64.to_bits(), 0.0f64.to_bits()]);
        assert_eq!(e_mx.cpu().fp.flags, FpFlags::UNDERFLOW | FpFlags::INEXACT);
    }
}

#[test]
fn aarch64_minmax_neon_fp_and_fpcr_fpsr() {
    const MINMAX: &[u32] = &[
        0x1e61_5802,
        0x1e61_4803,
        0x1e61_7804,
        0x1e61_6805,
        0x1e21_5806,
        0x1e21_6807,
        0x4ee1_f408,
        0x4e61_f409,
        0x0ead_c58a,
        0x4e2d_c58b,
        0x6e30_f98e,
        0x6eb0_f98f,
        0x6e30_c990,
        0x6eb0_c991,
        0x7ef0_f812,
        0x7e70_c813,
        0x4e61_dc14,
        0xd420_0000,
    ];
    const FPCR_FPSR: &[u32] = &[
        0xd53b_4400,
        0xd53b_4421,
        0xd51b_4402,
        0x1e67_4001,
        0x1e64_2862,
        0xd53b_4405,
        0xd53b_4426,
        0xd51b_443f,
        0xd53b_4427,
        0xd51b_441f,
        0xd420_0000,
    ];
    const QNAN_D: u64 = 0x7ff8_0000_0000_0042;
    const QNAN_S: u32 = 0x7fc0_0007;

    for mode in MODES {
        let isa = load_a64(mode);

        // 1) FMIN/FMAX/FMINNM/FMAXNM signed zero & qNaN & companion NEON_f* upper-zeroing
        let mut emu = new_emu(Arc::clone(&isa), MINMAX);
        poison_qs(&mut emu, 2..21);
        write_q_u64s(&mut emu, 0, (-0.0f64).to_bits(), QNAN_D);
        write_q_u64s(&mut emu, 1, 0.0f64.to_bits(), 5.0f64.to_bits());
        write_q_u32s(
            &mut emu,
            12,
            [
                QNAN_S,
                (-0.0f32).to_bits(),
                3.0f32.to_bits(),
                (-2.0f32).to_bits(),
            ],
        );
        write_q_u32s(
            &mut emu,
            13,
            [7.0f32.to_bits(), 0.0f32.to_bits(), QNAN_S, 4.0f32.to_bits()],
        );
        assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));
        assert_eq!(read_q_u64s(&emu, 2), [(-0.0f64).to_bits(), 0]);
        assert_eq!(read_q_u64s(&emu, 3), [0.0f64.to_bits(), 0]);
        assert_eq!(read_q_u64s(&emu, 4), [(-0.0f64).to_bits(), 0]);
        assert_eq!(read_q_u64s(&emu, 5), [0.0f64.to_bits(), 0]);
        // v8.2d = fmin: [-0.0, QNAN_D]; v9.2d = fmax: [+0.0, QNAN_D]
        assert_eq!(read_q_u64s(&emu, 8), [(-0.0f64).to_bits(), QNAN_D]);
        assert_eq!(read_q_u64s(&emu, 9), [0.0f64.to_bits(), QNAN_D]);
        // v10.2s = fminnm: [7.0, -0.0, 0, 0] (qNaN ignored + upper 64 bits zeroed!)
        assert_eq!(
            read_q_u32s(&emu, 10),
            [7.0f32.to_bits(), (-0.0f32).to_bits(), 0, 0]
        );
        // v11.4s = fmaxnm: [7.0, +0.0, 3.0, 4.0]
        assert_eq!(
            read_q_u32s(&emu, 11),
            [
                7.0f32.to_bits(),
                0.0f32.to_bits(),
                3.0f32.to_bits(),
                4.0f32.to_bits()
            ]
        );
        // fmaxv/fminv propagate qNaN; fmaxnmv/fminnmv ignore qNaN + zero upper [127:32]!
        assert_eq!(read_q_u32s(&emu, 14), [QNAN_S, 0, 0, 0]);
        assert_eq!(read_q_u32s(&emu, 15), [QNAN_S, 0, 0, 0]);
        assert_eq!(read_q_u32s(&emu, 16), [3.0f32.to_bits(), 0, 0, 0]);
        assert_eq!(read_q_u32s(&emu, 17), [(-2.0f32).to_bits(), 0, 0, 0]);
        assert_eq!(read_q_u64s(&emu, 18), [QNAN_D, 0]); // fminp d18, v0.2d
        assert_eq!(read_q_u64s(&emu, 19), [(-0.0f64).to_bits(), 0]); // fmaxnmp d19, v0.2d

        // 2) MRS/MSR FPCR & FPSR live effect (switch RMode -> RM=2, run frintx + fadd)
        let mut emu = new_emu(Arc::clone(&isa), FPCR_FPSR);
        // RMode = 2 (TowardNegative = bit 23), FZ = 0, DN = 1 (bit 25)
        let new_fpcr = (2u64 << 22) | (1u64 << 25);
        emu.set_reg("x2", u128::from(new_fpcr)).expect("x2");
        write_q_u64s(&mut emu, 0, (-2.25f64).to_bits(), 0);
        write_q_u64s(&mut emu, 3, 1.0f64.to_bits(), 0);
        write_q_u64s(&mut emu, 4, (-2.0f64.powi(-60)).to_bits(), 0);
        assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));
        assert_eq!(emu.get_reg("x0").expect("init fpcr"), 0);
        assert_eq!(emu.get_reg("x1").expect("init fpsr"), 0);
        assert_eq!(read_q_u64s(&emu, 1), [(-3.0f64).to_bits(), 0]); // frintx(-2.25, RM) == -3.0
        // 1.0 + (-2^-60) rounded TowardNegative == 1.0 - 2^-53 (0x3fef_ffff_ffff_ffff)!
        assert_eq!(read_q_u64s(&emu, 2), [0x3fef_ffff_ffff_ffff, 0]);
        assert_eq!(
            emu.get_reg("x5").expect("fpcr after msr"),
            u128::from(new_fpcr)
        );
        assert_eq!(emu.get_reg("x6").expect("fpsr ixc") & 0x10, 0x10);
        assert_eq!(emu.get_reg("x7").expect("fpsr cleared"), 0);
        assert_eq!(emu.cpu().fp.rounding_mode, RoundingMode::NearestTiesToEven);
        assert!(!emu.cpu().fp.default_nan);

        // 3) FPCR.FZ=1 (subnormal input -> signed zero + IDC; subnormal FMA output -> FTZ + UFC|IXC),
        //    FMADD signed zero (-0*+0 + -0 -> -0), 0*inf+qNaN -> IOC,
        //    FMINNM(sNaN, 5.0) -> quieted sNaN + IOC vs FMINNM(qNaN, 5.0) -> 5.0 (no IOC),
        //    FCVTZU(-0.5) -> 0 + IXC (no IOC) vs FCVTMU(-0.5) -> 0 + IOC!
        let mut emu_fz_in = new_emu(Arc::clone(&isa), &[0x1e64_4001, 0xd420_0000]);
        emu_fz_in.cpu_mut().fp.daz = true;
        write_q_u64s(&mut emu_fz_in, 0, 0x8000_0000_0000_0001, 0);
        assert!(matches!(emu_fz_in.run(16), EmuExit::Breakpoint(_)));
        assert_eq!(read_q_u64s(&emu_fz_in, 1), [(-0.0f64).to_bits(), 0]);
        assert!(emu_fz_in.cpu().fp.flags.contains(FpFlags::DENORMAL));

        let mut emu_fz_out = new_emu(Arc::clone(&isa), &[0x1f42_0c24, 0xd420_0000]);
        emu_fz_out.cpu_mut().fp.ftz = true;
        write_q_u64s(&mut emu_fz_out, 1, 2.0f64.powi(-600).to_bits(), 0);
        write_q_u64s(&mut emu_fz_out, 2, 2.0f64.powi(-450).to_bits(), 0);
        write_q_u64s(&mut emu_fz_out, 3, 0.0f64.to_bits(), 0);
        assert!(matches!(emu_fz_out.run(16), EmuExit::Breakpoint(_)));
        assert_eq!(read_q_u64s(&emu_fz_out, 4), [0.0f64.to_bits(), 0]);
        assert!(
            emu_fz_out
                .cpu()
                .fp
                .flags
                .contains(FpFlags::UNDERFLOW | FpFlags::INEXACT)
        );

        // fmadd(0.0, +inf, qNaN) -> default qNaN + IOC; fmadd(-0.0, +0.0, -0.0) -> -0.0
        let mut emu_inv = new_emu(Arc::clone(&isa), &[0x1f42_0c24, 0xd420_0000]);
        write_q_u64s(&mut emu_inv, 1, 0.0f64.to_bits(), 0);
        write_q_u64s(&mut emu_inv, 2, f64::INFINITY.to_bits(), 0);
        write_q_u64s(&mut emu_inv, 3, QNAN_D, 0);
        assert!(matches!(emu_inv.run(16), EmuExit::Breakpoint(_)));
        assert_eq!(read_q_u64s(&emu_inv, 4), [0x7ff8_0000_0000_0000, 0]);
        assert!(emu_inv.cpu().fp.flags.contains(FpFlags::INVALID_OP));

        let mut emu_sz = new_emu(Arc::clone(&isa), &[0x1f42_0c24, 0xd420_0000]);
        write_q_u64s(&mut emu_sz, 1, (-0.0f64).to_bits(), 0);
        write_q_u64s(&mut emu_sz, 2, 0.0f64.to_bits(), 0);
        write_q_u64s(&mut emu_sz, 3, (-0.0f64).to_bits(), 0);
        assert!(matches!(emu_sz.run(16), EmuExit::Breakpoint(_)));
        assert_eq!(read_q_u64s(&emu_sz, 4), [(-0.0f64).to_bits(), 0]);

        // fminnm(sNaN, 5.0) -> quieted sNaN + IOC; fminnm(qNaN, 5.0) -> 5.0 + no IOC
        let snan_d: u64 = 0x7ff0_0000_0000_0009;
        let mut emu_sn = new_emu(Arc::clone(&isa), &[0x1e61_7804, 0xd420_0000]);
        write_q_u64s(&mut emu_sn, 0, snan_d, 0);
        write_q_u64s(&mut emu_sn, 1, 5.0f64.to_bits(), 0);
        assert!(matches!(emu_sn.run(16), EmuExit::Breakpoint(_)));
        assert_eq!(read_q_u64s(&emu_sn, 4), [snan_d | (1u64 << 51), 0]);
        assert!(emu_sn.cpu().fp.flags.contains(FpFlags::INVALID_OP));

        let mut emu_qn = new_emu(Arc::clone(&isa), &[0x1e61_7804, 0xd420_0000]);
        write_q_u64s(&mut emu_qn, 0, QNAN_D, 0);
        write_q_u64s(&mut emu_qn, 1, 5.0f64.to_bits(), 0);
        assert!(matches!(emu_qn.run(16), EmuExit::Breakpoint(_)));
        assert_eq!(read_q_u64s(&emu_qn, 4), [5.0f64.to_bits(), 0]);
        assert_eq!(emu_qn.cpu().fp.flags, FpFlags::empty());

        // fcvtzu(-0.5) -> 0 + IXC (no IOC); fcvtmu(-0.5) -> 0 + IOC
        let mut emu_zu = new_emu(Arc::clone(&isa), &[0x9e79_0000, 0xd420_0000]);
        write_q_u64s(&mut emu_zu, 0, (-0.5f64).to_bits(), 0);
        assert!(matches!(emu_zu.run(16), EmuExit::Breakpoint(_)));
        assert_eq!(emu_zu.get_reg("x0").expect("x0"), 0);
        assert_eq!(emu_zu.cpu().fp.flags, FpFlags::INEXACT);

        let mut emu_mu = new_emu(Arc::clone(&isa), &[0x9e71_0000, 0xd420_0000]);
        write_q_u64s(&mut emu_mu, 0, (-0.5f64).to_bits(), 0);
        assert!(matches!(emu_mu.run(16), EmuExit::Breakpoint(_)));
        assert_eq!(emu_mu.get_reg("x0").expect("x0"), 0);
        assert_eq!(emu_mu.cpu().fp.flags, FpFlags::INVALID_OP);
    }
}

#[test]
fn aarch64_compiler_generated_fp_libm_hash_bit_exact() {
    let tbl: [u64; 22] = [
        0x3ff9_21fb_5444_2d18,
        0x3c91_a626_3314_5c07,
        (1.0f64 / 6_227_020_800.0).to_bits(),
        (-1.0f64 / 39_916_800.0).to_bits(),
        (1.0f64 / 362_880.0).to_bits(),
        (-1.0f64 / 5_040.0).to_bits(),
        (1.0f64 / 120.0).to_bits(),
        (-1.0f64 / 6.0).to_bits(),
        1.0f64.to_bits(),
        (1.0f64 / 479_001_600.0).to_bits(),
        (-1.0f64 / 3_628_800.0).to_bits(),
        (1.0f64 / 40_320.0).to_bits(),
        (-1.0f64 / 720.0).to_bits(),
        (1.0f64 / 24.0).to_bits(),
        (-0.5f64).to_bits(),
        1.0f64.to_bits(),
        1.25f64.to_bits(),
        (-2.75f64).to_bits(),
        (-2.5f64).to_bits(),
        (1.0f64 + 2.0f64.powi(-52)).to_bits(),
        (1.0f64 - 2.0f64.powi(-52)).to_bits(),
        (-1.0f64).to_bits(),
    ];
    let mut tbl_bytes = Vec::with_capacity(tbl.len() * 8);
    for w in tbl {
        tbl_bytes.extend_from_slice(&w.to_le_bytes());
    }
    // Caller stub: bl +0x8 (into A64_FP_LIBM_HASH_WORDS); brk #0
    let mut words = vec![0x9400_0002, 0xd420_0000];
    words.extend_from_slice(A64_FP_LIBM_HASH_WORDS);

    for mode in MODES {
        let mut emu = new_emu(load_a64(mode), &words);
        let ram = emu.isa_info().default_space;
        emu.mmu_mut()
            .write_bytes_raw(Address::new(ram, DATA_ADDR), &tbl_bytes, true)
            .expect("write tbl");
        emu.set_reg("x0", u128::from(DATA_ADDR)).expect("x0");
        emu.set_reg("x1", u128::from(MIX_K)).expect("x1");
        assert!(matches!(emu.run(512), EmuExit::Breakpoint(_)));
        assert_eq!(
            emu.get_reg("x0").expect("x0") as u64,
            EXPECTED_A64_LIBM_HASH,
            "mode hot={} exec_only={}",
            mode.hot,
            mode.exec_only
        );
    }
}
