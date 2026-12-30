// SPDX-License-Identifier: MIT OR Apache-2.0
//! Differential Tier-0 vs `JitEngine` (Tier-1 + Tier-2 Cranelift) parity tests for AArch64 FP
//! (`frint*`, `fmadd`/`fmsub`/`fnmadd`/`fnmsub`, NEON `fmla`/`fmls`, `fcvt*`, `fmin`/`fmaxnm`,
//! `msr`/`mrs fpcr`/`fpsr` mid-loop rounding switches, and compiler-generated `a64_fp_libm_hash`).

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use gndli_core::Address;
use gndli_emu::{EmuExit, Emulator, PagePerm, RoundingMode, Value};
use gndli_jit::{JitConfig, JitEngine, TierPolicy};
use gndli_sleigh::{CompiledIsa, LanguageRegistry, RegistryLoadOptions};

const CODE_ADDR: u64 = 0x10_000;
const DATA_ADDR: u64 = 0x20_000;
const STACK_TOP: u64 = 0x30_800;
const PAGE_BYTES: u64 = 0x1_000;
const MIX_K: u64 = 0x9e37_79b9_7f4a_7c15;
const EXPECTED_A64_LIBM_HASH: u64 = 0x6177_d736_25d1_76bc;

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

fn load_a64(hot: bool) -> Arc<CompiledIsa> {
    static REF_ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    static HOT_ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    let slot = if hot { &HOT_ISA } else { &REF_ISA };
    Arc::clone(slot.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
        let mut reg = LanguageRegistry::new();
        assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
        let opts = if hot {
            RegistryLoadOptions::fast_exec()
        } else {
            RegistryLoadOptions::default()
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

fn setup_emu(isa: Arc<CompiledIsa>, words: &[u32]) -> Emulator {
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

fn write_q_u64s(emu: &mut Emulator, idx: usize, lo: u64, hi: u64) {
    let name = format!("q{idx}");
    let vn = emu
        .isa_info()
        .registers
        .varnode_by_name(&name)
        .expect(&name);
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&lo.to_le_bytes());
    b[8..].copy_from_slice(&hi.to_le_bytes());
    emu.cpu_mut()
        .write_varnode(vn, &Value::from_le_bytes(&b).expect("q16"))
        .expect("write q");
}

fn write_q_u32s(emu: &mut Emulator, idx: usize, lanes: [u32; 4]) {
    let name = format!("q{idx}");
    let vn = emu
        .isa_info()
        .registers
        .varnode_by_name(&name)
        .expect(&name);
    let mut b = [0u8; 16];
    for (i, w) in lanes.iter().enumerate() {
        b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    emu.cpu_mut()
        .write_varnode(vn, &Value::from_le_bytes(&b).expect("q16"))
        .expect("write q");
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

fn assert_tier0_matches_jit(
    hot: bool,
    words: &[u32],
    init: impl Fn(&mut Emulator),
    budget: u64,
    gprs: &[&str],
    q_regs: &[usize],
) -> Emulator {
    let isa = load_a64(hot);
    let mut t0 = setup_emu(Arc::clone(&isa), words);
    init(&mut t0);
    let t0_exit = t0.run(budget);

    let mut jit_emu = setup_emu(isa, words);
    init(&mut jit_emu);
    let cfg = JitConfig {
        enable_t1: true,
        enable_t2: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: 2,
        },
        ..JitConfig::default()
    };
    let mut engine = JitEngine::new(cfg).expect("jit engine");
    let jit_exit = engine.run(&mut jit_emu, budget).expect("jit run");

    assert!(
        matches!(t0_exit, EmuExit::Breakpoint(_)),
        "expected Breakpoint exit, got {t0_exit:?}"
    );
    assert_eq!(jit_exit, t0_exit, "exit mismatch (hot={hot})");
    assert_eq!(jit_emu.pc(), t0.pc(), "pc mismatch (hot={hot})");
    for &r in gprs {
        assert_eq!(
            jit_emu.get_reg(r).expect(r),
            t0.get_reg(r).expect(r),
            "GPR {r} diverged (hot={hot})"
        );
    }
    for &q in q_regs {
        assert_eq!(
            read_q_u64s(&jit_emu, q),
            read_q_u64s(&t0, q),
            "q{q} diverged (hot={hot})"
        );
    }
    assert_eq!(jit_emu.cpu().fp.rounding_mode, t0.cpu().fp.rounding_mode);
    assert_eq!(jit_emu.cpu().fp.flags, t0.cpu().fp.flags);
    assert_eq!(jit_emu.cpu().fp.ftz, t0.cpu().fp.ftz);
    assert_eq!(jit_emu.cpu().fp.daz, t0.cpu().fp.daz);
    assert_eq!(jit_emu.cpu().fp.default_nan, t0.cpu().fp.default_nan);
    t0
}

#[test]
fn aarch64_fp_loop_matches_tier0_in_jit() {
    // 6-iteration loop exercising scalar & NEON frint*, fmadd/fmsub/fnmadd/fnmsub, NEON fmla/fmls,
    // fcvtms/fcvtpu, fmin/fmaxnm, and dynamic msr fpcr mid-loop affecting fadd + frintx.
    const LOOP_WORDS: &[u32] = &[
        0x1e64_4001,
        0x1e64_c002,
        0x1e65_4003,
        0x1e65_c004,
        0x1e66_4005,
        0x1e67_4006,
        0x1e68_4007,
        0x1e69_c008,
        0x4e61_9809,
        0x0ea1_896a,
        0x1f4e_3dac,
        0x1f4e_bdb0,
        0x1f6e_3db1,
        0x1f6e_bdb2,
        0x4e75_ce93,
        0x4fd5_5a96,
        0x9e70_0001,
        0x9e69_0002,
        0x1e79_5b17,
        0x1e79_6b1a,
        0xd51b_4405,
        0x1e7d_2b9b,
        0x1e67_401e,
        0xd51b_441f,
        0xf100_0400,
        0x54ff_fce1,
        0xd420_0000,
    ];
    let p_hi = 1.0f64 + 2.0f64.powi(-52);
    let p_lo = 1.0f64 - 2.0f64.powi(-52);
    let neg_2m104 = (-2.0f64.powi(-104)).to_bits();
    let pos_2m104 = (2.0f64.powi(-104)).to_bits();
    let q_list: Vec<usize> = (1..=30).collect();

    for hot in [false, true] {
        let t0 = assert_tier0_matches_jit(
            hot,
            LOOP_WORDS,
            |emu| {
                for i in 1..=30 {
                    write_q_u64s(emu, i, 0xaaaa_aaaa_aaaa_aaaa, 0xbbbb_bbbb_bbbb_bbbb);
                }
                emu.set_reg("x0", 6).expect("x0");
                emu.set_reg("x5", u128::from(2u64 << 22)).expect("x5 RM");
                write_q_u64s(emu, 0, (-2.75f64).to_bits(), 2.5f64.to_bits());
                write_q_u32s(emu, 11, [(-2.75f32).to_bits(), 0.25f32.to_bits(), 0, 0]);
                write_q_u64s(emu, 13, p_hi.to_bits(), 0);
                write_q_u64s(emu, 14, p_lo.to_bits(), 0);
                write_q_u64s(emu, 15, (-1.0f64).to_bits(), 0);
                write_q_u64s(emu, 19, 0, 0);
                write_q_u64s(emu, 20, 1.5f64.to_bits(), 2.0f64.to_bits());
                write_q_u64s(emu, 21, 3.0f64.to_bits(), 4.0f64.to_bits());
                write_q_u64s(emu, 22, 100.0f64.to_bits(), 200.0f64.to_bits());
                write_q_u64s(emu, 24, (-0.0f64).to_bits(), 0);
                write_q_u64s(emu, 25, 0.0f64.to_bits(), 0);
                write_q_u64s(emu, 28, 1.0f64.to_bits(), 0);
                write_q_u64s(emu, 29, (-2.0f64.powi(-60)).to_bits(), 0);
            },
            4000,
            &["x0", "x1", "x2"],
            &q_list,
        );
        assert_eq!(read_q_u64s(&t0, 3), [(-3.0f64).to_bits(), 0]); // frintm
        assert_eq!(read_q_u64s(&t0, 4), [(-2.0f64).to_bits(), 0]); // frintz
        assert_eq!(read_q_u64s(&t0, 12), [neg_2m104, 0]); // fmadd cancellation
        assert_eq!(read_q_u64s(&t0, 17), [pos_2m104, 0]); // fnmadd cancellation
        assert_eq!(read_q_u64s(&t0, 23), [(-0.0f64).to_bits(), 0]); // fmin(-0.0, +0.0)
        assert_eq!(read_q_u64s(&t0, 26), [0.0f64.to_bits(), 0]); // fmaxnm(-0.0, +0.0)
        assert_eq!(read_q_u64s(&t0, 27), [0x3fef_ffff_ffff_ffff, 0]); // fadd under RM
        assert_eq!(read_q_u64s(&t0, 30), [(-3.0f64).to_bits(), 0]); // frintx(-2.75, RM)
        assert_eq!(t0.get_reg("x1").expect("x1") as u64, (-3i64) as u64);
        assert_eq!(t0.get_reg("x2").expect("x2"), 0);
        assert_eq!(t0.cpu().fp.rounding_mode, RoundingMode::NearestTiesToEven);
    }
}

#[test]
fn aarch64_fp_libm_hash_loop_matches_tier0_and_jit() {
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
    // Driver loop (padded to 64 bytes) calling A64_FP_LIBM_HASH_WORDS 5 times so Tier-2 compiles.
    let mut words = vec![
        0xaa14_03e0,
        0xaa15_03e1,
        0x9400_000e,
        0xca00_0273,
        0xf100_06d6,
        0x54ff_ff61,
        0xd420_0000,
    ];
    words.resize(16, 0xd503_201f);
    words.extend_from_slice(A64_FP_LIBM_HASH_WORDS);

    for hot in [false, true] {
        let t0 = assert_tier0_matches_jit(
            hot,
            &words,
            |emu| {
                let ram = emu.isa_info().default_space;
                emu.mmu_mut()
                    .write_bytes_raw(Address::new(ram, DATA_ADDR), &tbl_bytes, true)
                    .expect("write tbl");
                emu.set_reg("x19", 0).expect("x19");
                emu.set_reg("x20", u128::from(DATA_ADDR)).expect("x20");
                emu.set_reg("x21", u128::from(MIX_K)).expect("x21");
                emu.set_reg("x22", 5).expect("x22");
            },
            4000,
            &["x0", "x19", "x22"],
            &[0, 1, 2, 3, 4, 5, 6, 7],
        );
        assert_eq!(t0.get_reg("x0").expect("x0") as u64, EXPECTED_A64_LIBM_HASH);
        assert_eq!(
            t0.get_reg("x19").expect("x19") as u64,
            EXPECTED_A64_LIBM_HASH
        );
    }
}

#[test]
fn aarch64_fpcr_all_modes_and_nan_bailout_match_tier0_in_jit() {
    // Hot loop cycling all 4 FPCR.RMode values (RNE=0, RP=1, RM=2, RZ=3) + FZ/DN + NaN fadd
    // bailout across 6 iterations to stress Tier-2 JIT fp_config_allows_jit gating & bailout!
    const FPCR_LOOP: &[u32] = &[
        0xd51b_4401,
        0x1e61_280a,
        0x1e67_404b,
        0xd51b_4402,
        0x1e61_280c,
        0x1e67_404d,
        0xd51b_4403,
        0x1e61_280e,
        0x1e67_404f,
        0xd51b_4404,
        0x1e61_2810,
        0x1e67_4051,
        0xd51b_441f,
        0x1e63_2812,
        0xd53b_4426,
        0xf100_0400,
        0x54ff_fe01,
        0xd420_0000,
    ];
    let q_list = [10, 11, 12, 13, 14, 15, 16, 17, 18];
    for hot in [false, true] {
        let t0 = assert_tier0_matches_jit(
            hot,
            FPCR_LOOP,
            |emu| {
                emu.set_reg("x0", 6).expect("x0");
                emu.set_reg("x1", 0).expect("RNE");
                emu.set_reg("x2", u128::from(1u64 << 22)).expect("RP");
                emu.set_reg("x3", u128::from((2u64 << 22) | (1u64 << 24)))
                    .expect("RM+FZ");
                emu.set_reg("x4", u128::from((3u64 << 22) | (1u64 << 25)))
                    .expect("RZ+DN");
                write_q_u64s(emu, 0, 1.0f64.to_bits(), 0);
                write_q_u64s(emu, 1, 2.0f64.powi(-60).to_bits(), 0);
                write_q_u64s(emu, 2, (-2.25f64).to_bits(), 0);
                write_q_u64s(emu, 3, 0x7ff0_0000_0000_0003, 0); // sNaN -> bailout + IOC
            },
            4000,
            &["x0", "x6"],
            &q_list,
        );
        // RNE: 1.0 + 2^-60 == 1.0; RP: 1.0 + 2^-52; RM: 1.0; RZ: 1.0
        assert_eq!(read_q_u64s(&t0, 10)[0], 1.0f64.to_bits());
        assert_eq!(
            read_q_u64s(&t0, 12)[0],
            (1.0f64 + 2.0f64.powi(-52)).to_bits()
        );
        assert_eq!(read_q_u64s(&t0, 14)[0], 1.0f64.to_bits());
        assert_eq!(read_q_u64s(&t0, 16)[0], 1.0f64.to_bits());
        // frintx(-2.25): RNE=-2, RP=-2, RM=-3, RZ=-2
        assert_eq!(read_q_u64s(&t0, 11)[0], (-2.0f64).to_bits());
        assert_eq!(read_q_u64s(&t0, 13)[0], (-2.0f64).to_bits());
        assert_eq!(read_q_u64s(&t0, 15)[0], (-3.0f64).to_bits());
        assert_eq!(read_q_u64s(&t0, 17)[0], (-2.0f64).to_bits());
        assert_eq!(t0.get_reg("x6").expect("fpsr") & 0x11, 0x11); // IOC | IXC
    }
}
