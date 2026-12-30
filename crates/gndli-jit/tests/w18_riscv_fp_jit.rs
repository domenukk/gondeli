// SPDX-License-Identifier: MIT OR Apache-2.0
//! Differential Tier-0 vs `JitEngine` (Tier-1 + Tier-2 Cranelift) parity tests for RISC-V64 FP
//! (`fmv.x.d`, `fmv.d.x`, `fmv.x.w`, `fmv.w.x`, `fld`, `fsd`, `c.fld`, `c.fsd`, `c.fldsp`,
//! `c.fsdsp`, `flw`, `fsw`, `fli.d`, `fsqrt.d`, `fadd.d`, `fmul.d`, `fmadd.d`, `fmsub.d`,
//! `fmin.d`, `fmax.d`, `fclass.d`, `fcvt.*`, `fcvtmod.w.d`, FP CSRs, and `fp_libm_hash`).

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use gndli_core::Address;
use gndli_emu::{EmuExit, Emulator, FpFlags, PagePerm, RoundingMode};
use gndli_jit::{JitConfig, JitEngine, TierPolicy};
use gndli_sleigh::{CompiledIsa, LanguageRegistry, RegistryLoadOptions};

const CODE_ADDR: u64 = 0x10_000;
const DATA_ADDR: u64 = 0x20_000;
const STACK_TOP: u64 = 0x30_800;
const PAGE_BYTES: u64 = 0x1_000;
const EXPECTED_FP_LIBM_HASH: u64 = 0x19ff_b8cc_56d0_098a;
const MIX_K: u64 = 0x9e37_79b9_7f4a_7c15;

// Compiler-generated (`clang --target=riscv64-linux-gnu -march=rva23u64 -O2`) Cody-Waite
// `sqrt(1.25)` + `sin(1.25) + cos(1.25)` hash function (150 bytes, ends in `ret`).
const RV64_FP_LIBM_HASH_CODE: &[u8] = &[
    0x41, 0x11, 0xd3, 0x87, 0x18, 0xf2, 0x3e, 0xa4, 0xa2, 0x27, 0x18, 0x21, 0x14, 0x25, 0x10, 0x29,
    0x0c, 0x2d, 0x28, 0x21, 0x07, 0x30, 0x85, 0x04, 0x87, 0x30, 0x05, 0x05, 0x07, 0x31, 0x85, 0x05,
    0x53, 0xf7, 0xe7, 0x0a, 0x53, 0x77, 0xd7, 0x0a, 0xd3, 0x76, 0xe7, 0x12, 0x43, 0x76, 0xd6, 0x5a,
    0x0c, 0x31, 0x87, 0x31, 0x85, 0x02, 0x07, 0x32, 0x05, 0x03, 0x87, 0x32, 0x85, 0x03, 0x43, 0x70,
    0xd0, 0x0a, 0x43, 0x76, 0xd6, 0x5a, 0xc3, 0x75, 0xd0, 0x12, 0x43, 0x76, 0xd6, 0x1a, 0x07, 0x30,
    0x05, 0x06, 0x87, 0x30, 0x85, 0x06, 0x07, 0x31, 0x05, 0x07, 0x87, 0x31, 0x85, 0x07, 0xc3, 0xf5,
    0xd5, 0x02, 0x43, 0x76, 0xd6, 0x22, 0xc3, 0xf5, 0xd5, 0x0a, 0x43, 0x76, 0xd6, 0x2a, 0xc3, 0xf5,
    0xd5, 0x12, 0x43, 0x76, 0xd6, 0x52, 0xd3, 0xf7, 0x07, 0x5a, 0xc3, 0xf6, 0xd5, 0x1a, 0x53, 0x77,
    0xc7, 0x12, 0x53, 0xf7, 0xe6, 0x0a, 0x53, 0x85, 0x07, 0xe2, 0x53, 0x06, 0x07, 0xe2, 0xd1, 0x9d,
    0x2d, 0x8d, 0x41, 0x01, 0x82, 0x80,
];

fn load_rv64() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
        let mut reg = LanguageRegistry::new();
        assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
        let isa = reg
            .load_language_with_options(
                "RISCV:LE:64:default",
                Some("gcc"),
                RegistryLoadOptions::fast_exec(),
            )
            .expect("load riscv64");
        Arc::new(isa)
    }))
}

fn setup_emu(isa: Arc<CompiledIsa>, code: &[u8]) -> Emulator {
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
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, CODE_ADDR), code, true)
        .expect("write code");
    emu.set_pc(Address::new(ram, CODE_ADDR));
    emu.set_reg("sp", u128::from(STACK_TOP)).expect("sp");
    emu
}

fn assert_tier0_matches_jit(
    code: &[u8],
    init: impl Fn(&mut Emulator),
    budget: u64,
    regs: &[&str],
) -> Emulator {
    let isa = load_rv64();
    let mut t0 = setup_emu(Arc::clone(&isa), code);
    init(&mut t0);
    let t0_exit = t0.run(budget);

    let mut jit_emu = setup_emu(isa, code);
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
    assert_eq!(jit_exit, t0_exit, "exit mismatch (jit vs tier0)");
    assert_eq!(jit_emu.pc(), t0.pc(), "pc mismatch");
    for &r in regs {
        assert_eq!(
            jit_emu.get_reg(r).expect(r),
            t0.get_reg(r).expect(r),
            "register {r} diverged between Tier-0 and JitEngine"
        );
    }
    assert_eq!(
        jit_emu.cpu().fp.rounding_mode,
        t0.cpu().fp.rounding_mode,
        "rounding_mode diverged"
    );
    assert_eq!(jit_emu.cpu().fp.flags, t0.cpu().fp.flags, "flags diverged");
    assert_eq!(
        jit_emu.cpu().fp.default_nan,
        t0.cpu().fp.default_nan,
        "default_nan diverged"
    );
    t0
}

#[test]
fn riscv64_fp_instructions_match_tier0_in_jit() {
    // Looped FP sequence hitting Tier-2 hot compilation (4 iterations):
    //   0x00: fli.d fa0, 1.25
    //   0x04: c.fsdsp fa0, 0x08(sp)
    //   0x06: c.fldsp fa1, 0x08(sp)
    //   0x08: fsqrt.d fa2, fa1, dyn
    //   0x0c: fadd.d fa3, fa1, fa2, dyn
    //   0x10: fmadd.d fa4, fa1, fa2, fa3, dyn
    //   0x14: fmsub.d fa5, fa1, fa2, fa4, dyn
    //   0x18: fmv.x.d a0, fa4
    //   0x1c: fclass.d a1, fa5
    //   0x20: fcvt.l.d a2, fa4, rne
    //   0x24: fcvt.wu.d a3, fa4, rtz
    //   0x28: fcvtmod.w.d a4, fa4, rtz
    //   0x2c: fmv.w.x ft0, a0
    //   0x30: fmv.x.w a5, ft0
    //   0x34: fsrmi t0, 2 (RDN)
    //   0x38: fadd.d ft1, fa1, fa2, dyn
    //   0x3c: fsrm zero, t0 (restore RNE)
    //   0x40: addi s1, s1, -1
    //   0x44: bne s1, zero, -0x44 (loop back to 0x00)
    //   0x48: ebreak
    let mut code = Vec::new();
    code.extend_from_slice(&0xf218_8553u32.to_le_bytes()); // fli.d fa0, 1.25
    code.extend_from_slice(&0xa42au16.to_le_bytes()); // c.fsdsp fa0, 0x08(sp)
    code.extend_from_slice(&0x25a2u16.to_le_bytes()); // c.fldsp fa1, 0x08(sp)
    code.extend_from_slice(&0x5a05_f653u32.to_le_bytes()); // fsqrt.d fa2, fa1, dyn
    code.extend_from_slice(&0x02c5_f6d3u32.to_le_bytes()); // fadd.d fa3, fa1, fa2, dyn
    code.extend_from_slice(&0x6ac5_f743u32.to_le_bytes()); // fmadd.d fa4, fa1, fa2, fa3, dyn
    code.extend_from_slice(&0x72c5_f7c7u32.to_le_bytes()); // fmsub.d fa5, fa1, fa2, fa4, dyn
    code.extend_from_slice(&0xe207_0553u32.to_le_bytes()); // fmv.x.d a0, fa4
    code.extend_from_slice(&0xe207_95d3u32.to_le_bytes()); // fclass.d a1, fa5
    code.extend_from_slice(&0xc227_0653u32.to_le_bytes()); // fcvt.l.d a2, fa4, rne
    code.extend_from_slice(&0xc217_16d3u32.to_le_bytes()); // fcvt.wu.d a3, fa4, rtz
    code.extend_from_slice(&0xc287_1753u32.to_le_bytes()); // fcvtmod.w.d a4, fa4, rtz
    code.extend_from_slice(&0xf005_0053u32.to_le_bytes()); // fmv.w.x ft0, a0
    code.extend_from_slice(&0xe000_07d3u32.to_le_bytes()); // fmv.x.w a5, ft0
    code.extend_from_slice(&0x0021_52f3u32.to_le_bytes()); // fsrmi t0, 2
    code.extend_from_slice(&0x02c5_f0d3u32.to_le_bytes()); // fadd.d ft1, fa1, fa2, dyn
    code.extend_from_slice(&0x0022_9073u32.to_le_bytes()); // fsrm zero, t0
    code.extend_from_slice(&0xfff4_8493u32.to_le_bytes()); // addi s1, s1, -1
    code.extend_from_slice(&0xfa04_9ee3u32.to_le_bytes()); // bne s1, zero, -0x44
    code.extend_from_slice(&0x0010_0073u32.to_le_bytes()); // ebreak

    let t0 = assert_tier0_matches_jit(
        &code,
        |emu| {
            emu.set_reg("s1", 6).expect("s1");
        },
        2000,
        &[
            "a0", "a1", "a2", "a3", "a4", "a5", "fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "ft0",
            "ft1",
        ],
    );
    let x = 1.25f64;
    let sq = x.sqrt();
    let sum = x + sq;
    let fma_v = x.mul_add(sq, sum);
    assert_eq!(t0.get_reg("a0").expect("a0") as u64, fma_v.to_bits());
    assert_eq!(t0.get_reg("a1").expect("fclass -norm") as u64, 1 << 1);
    assert_eq!(t0.get_reg("a2").expect("fcvt.l.d rne") as u64, 4);
    assert_eq!(t0.get_reg("a3").expect("fcvt.wu.d rtz") as u64, 3);
    assert_eq!(t0.get_reg("a4").expect("fcvtmod.w.d") as u64, 3);
    assert_eq!(
        t0.get_reg("a5").expect("fmv.x.w") as u64,
        i64::from(fma_v.to_bits() as i32) as u64
    );
}

#[test]
fn riscv64_fp_libm_hash_loop_matches_tier0_and_jit() {
    let tbl: [u64; 16] = [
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
    ];
    let mut tbl_bytes = Vec::with_capacity(tbl.len() * 8);
    for w in tbl {
        tbl_bytes.extend_from_slice(&w.to_le_bytes());
    }

    // Driver loop at CODE_ADDR calling RV64_FP_LIBM_HASH_CODE at CODE_ADDR + 0x40 six times
    // so JitEngine promotes the hot FP function to Tier-2 Cranelift!
    let mut code = vec![0u8; 0x40];
    let driver: &[u32] = &[
        0x0009_0513, // mv a0, s2 (tbl ptr)
        0x0009_8593, // mv a1, s3 (MIX_K)
        0x0380_00ef, // jal ra, +0x38 (0x08 + 0x38 = 0x40)
        0x00a4_4433, // xor s0, s0, a0 (accumulate)
        0xfff4_8493, // addi s1, s1, -1
        0xfe04_96e3, // bne s1, zero, -0x14 (back to 0x00)
        0x0010_0073, // ebreak
    ];
    for (i, &w) in driver.iter().enumerate() {
        code[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    code.extend_from_slice(RV64_FP_LIBM_HASH_CODE);

    let t0 = assert_tier0_matches_jit(
        &code,
        |emu| {
            let ram = emu.isa_info().default_space;
            emu.mmu_mut()
                .write_bytes_raw(Address::new(ram, DATA_ADDR), &tbl_bytes, true)
                .expect("write tbl");
            emu.set_reg("s0", 0).expect("s0");
            emu.set_reg("s1", 5).expect("s1 (odd count -> xor == hash)");
            emu.set_reg("s2", u128::from(DATA_ADDR)).expect("s2");
            emu.set_reg("s3", u128::from(MIX_K)).expect("s3");
        },
        4000,
        &["a0", "s0", "s1", "fa4", "fa5"],
    );
    assert_eq!(t0.get_reg("a0").expect("a0") as u64, EXPECTED_FP_LIBM_HASH);
    assert_eq!(t0.get_reg("s0").expect("s0") as u64, EXPECTED_FP_LIBM_HASH);
}

#[test]
fn riscv64_fp_dyn_nan_and_csr_match_tier0_in_jit() {
    const CANON_QNAN_D: u64 = 0x7ff8_0000_0000_0000;
    let qnan_neg5: u64 = 0xfff8_0000_0000_0005;
    let snan_neg1: u64 = 0xfff0_0000_0000_0001;

    // 1) Hot loop exercising Tier-2 dyn-rm float lowering + NaN bailout canonicalization.
    let nan_loop_words: &[u32] = &[
        0x02c5_f553, // fadd.d   fa0, fa1, fa2, dyn
        0x0ac5_f6d3, // fsub.d   fa3, fa1, fa2, dyn
        0x12c5_f753, // fmul.d   fa4, fa1, fa2, dyn
        0x1ac5_f7d3, // fdiv.d   fa5, fa1, fa2, dyn
        0x5a05_f853, // fsqrt.d  fa6, fa1, dyn
        0x22b5_98d3, // fsgnjn.d fa7, fa1, fa1
        0xfff4_8493, // addi     s1, s1, -1
        0xfe04_92e3, // bne      s1, zero, -0x1c (back to 0x00)
        0x0010_0073, // ebreak
    ];
    let mut nan_code = Vec::with_capacity(nan_loop_words.len() * 4);
    for &w in nan_loop_words {
        nan_code.extend_from_slice(&w.to_le_bytes());
    }

    for (nan_in, expect_nv) in [(qnan_neg5, false), (snan_neg1, true)] {
        let t0 = assert_tier0_matches_jit(
            &nan_code,
            |emu| {
                emu.set_reg("s1", 6).expect("s1");
                emu.set_reg("fa1", u128::from(nan_in)).expect("fa1");
                emu.set_reg("fa2", u128::from(1.0f64.to_bits()))
                    .expect("fa2");
            },
            2000,
            &["fa0", "fa3", "fa4", "fa5", "fa6", "fa7", "s1"],
        );
        for reg in ["fa0", "fa3", "fa4", "fa5", "fa6"] {
            assert_eq!(t0.get_reg(reg).expect(reg) as u64, CANON_QNAN_D);
        }
        assert_eq!(
            t0.get_reg("fa7").expect("fa7") as u64,
            nan_in ^ (1u64 << 63)
        );
        assert_eq!(t0.cpu().fp.flags.contains(FpFlags::INVALID_OP), expect_nv);
        assert!(!t0.cpu().fp.default_nan);
    }

    // 2) FP CSR rd == rs1 aliasing + Zicsr no-write rules under JitEngine.
    let csr_words: &[u32] = &[
        0x0035_1573, // fscsr a0, a0
        0x0025_95f3, // fsrm a1, a1
        0x0016_1673, // fsflags a2, a2
        0x0010_36f3, // csrrc a3, fflags, zero (no-write)
        0x0010_6773, // csrrsi a4, fflags, 0   (no-write)
        0x0010_77f3, // csrrci a5, fflags, 0   (no-write)
        0x0010_0073, // ebreak
    ];
    let mut csr_code = Vec::with_capacity(csr_words.len() * 4);
    for &w in csr_words {
        csr_code.extend_from_slice(&w.to_le_bytes());
    }
    let t0_csr = assert_tier0_matches_jit(
        &csr_code,
        |emu| {
            emu.cpu_mut().fp.rounding_mode = RoundingMode::TowardNegative;
            emu.cpu_mut().fp.flags = FpFlags::OVERFLOW | FpFlags::INEXACT;
            emu.set_reg("a0", 0x71).expect("a0");
            emu.set_reg("a1", 1).expect("a1");
            emu.set_reg("a2", 0x05).expect("a2");
        },
        500,
        &["a0", "a1", "a2", "a3", "a4", "a5"],
    );
    assert_eq!(t0_csr.get_reg("a0").expect("a0") as u64, 0x45);
    assert_eq!(t0_csr.get_reg("a1").expect("a1") as u64, 3);
    assert_eq!(t0_csr.get_reg("a2").expect("a2") as u64, 0x11);
    assert_eq!(t0_csr.get_reg("a3").expect("a3") as u64, 0x05);
    assert_eq!(t0_csr.get_reg("a4").expect("a4") as u64, 0x05);
    assert_eq!(t0_csr.get_reg("a5").expect("a5") as u64, 0x05);
    assert_eq!(t0_csr.cpu().fp.rounding_mode, RoundingMode::TowardZero);
    assert_eq!(t0_csr.cpu().fp.flags, FpFlags::OVERFLOW | FpFlags::INEXACT);
}

const fn enc_bne(rs1: u32, rs2: u32, imm: i32) -> u32 {
    let u = (imm as u32) & 0x1ffe;
    (((u >> 12) & 1) << 31)
        | (((u >> 5) & 0x3f) << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (1 << 12)
        | (((u >> 1) & 0xf) << 8)
        | (((u >> 11) & 1) << 7)
        | 0x63
}

#[test]
fn riscv64_zfa_fround_fminm_fleq_match_tier0_in_jit() {
    const NANBOX_HI: u64 = 0xffff_ffff_0000_0000;
    const CANON_QNAN_S: u64 = NANBOX_HI | 0x7fc0_0000;
    const CANON_QNAN_D: u64 = 0x7ff8_0000_0000_0000;

    // Hot loop exercising Zfa fround.{s,d}, froundnx.{s,d} (all 6 modes incl. dyn via fsrmi),
    // fminm/fmaxm (.s/.d), and fleq/fltq (.s/.d, incl. qNaN & rd == x0) in Tier-2 JIT.
    let words: &[u32] = &[
        0x4245_8653,        // 0x00: fround.d   fa2, fa1, rne   (-0.5 -> -0.0, no NX)
        0x4245_96d3,        // 0x04: fround.d   fa3, fa1, rtz   (-0.5 -> -0.0, no NX)
        0x4245_a753,        // 0x08: fround.d   fa4, fa1, rdn   (-0.5 -> -1.0, no NX)
        0x4245_b7d3,        // 0x0c: fround.d   fa5, fa1, rup   (-0.5 -> -0.0, no NX)
        0x4245_c853,        // 0x10: fround.d   fa6, fa1, rmm   (-0.5 -> -1.0, no NX)
        0x0021_52f3,        // 0x14: fsrmi      t0, 2           (RDN)
        0x4255_f8d3,        // 0x18: froundnx.d fa7, fa1, dyn   (-0.5 -> -1.0, sets NX)
        0x0022_9073,        // 0x1c: fsrm       zero, t0        (restore RNE)
        0x4049_8053,        // 0x20: fround.s   ft0, fs3, rne   (boxed -2.5f32 -> boxed -2.0f32)
        0x404a_00d3,        // 0x24: fround.s   ft1, fs4, rne   (unboxed 1.0f32 -> CANON_QNAN_S)
        0x2a89_2153,        // 0x28: fminm.d    ft2, fs2, fs0   (-0.0 vs +0.0 -> -0.0)
        0x2a89_31d3,        // 0x2c: fmaxm.d    ft3, fs2, fs0   (-0.0 vs +0.0 -> +0.0)
        0x2a99_2253,        // 0x30: fminm.d    ft4, fs2, fs1   (-0.0 vs qNaN -> CANON_QNAN_D)
        0xa299_4553,        // 0x34: fleq.d     a0, fs2, fs1    (qNaN -> 0, no NV)
        0xa299_55d3,        // 0x38: fltq.d     a1, fs2, fs1    (qNaN -> 0, no NV)
        0xa289_4653,        // 0x3c: fleq.d     a2, fs2, fs0    (-0.0 <= +0.0 -> 1)
        0xa289_56d3,        // 0x40: fltq.d     a3, fs2, fs0    (-0.0 < +0.0 -> 0)
        0xa299_4053,        // 0x44: fleq.d     zero, fs2, fs1  (rd == x0, qNaN -> no NV)
        0xfff4_8493,        // 0x48: addi       s1, s1, -1
        enc_bne(9, 0, -76), // 0x4c: bne        s1, zero, -0x4c
        0x0010_0073,        // 0x50: ebreak
    ];
    let mut code = Vec::with_capacity(words.len() * 4);
    for &w in words {
        code.extend_from_slice(&w.to_le_bytes());
    }

    let t0 = assert_tier0_matches_jit(
        &code,
        |emu| {
            emu.set_reg("s1", 6).expect("s1");
            emu.set_reg("fa1", u128::from((-0.5f64).to_bits()))
                .expect("fa1");
            emu.set_reg("fs0", u128::from(0.0f64.to_bits()))
                .expect("fs0");
            emu.set_reg("fs1", u128::from(0xfff8_0000_0000_0005u64))
                .expect("fs1");
            emu.set_reg("fs2", u128::from((-0.0f64).to_bits()))
                .expect("fs2");
            emu.set_reg(
                "fs3",
                u128::from(NANBOX_HI | u64::from((-2.5f32).to_bits())),
            )
            .expect("fs3");
            emu.set_reg("fs4", u128::from(u64::from(1.0f32.to_bits())))
                .expect("fs4");
        },
        3000,
        &[
            "a0", "a1", "a2", "a3", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7", "ft0", "ft1", "ft2",
            "ft3", "ft4", "s1",
        ],
    );

    assert_eq!(t0.get_reg("fa2").expect("rne") as u64, (-0.0f64).to_bits());
    assert_eq!(t0.get_reg("fa3").expect("rtz") as u64, (-0.0f64).to_bits());
    assert_eq!(t0.get_reg("fa4").expect("rdn") as u64, (-1.0f64).to_bits());
    assert_eq!(t0.get_reg("fa5").expect("rup") as u64, (-0.0f64).to_bits());
    assert_eq!(t0.get_reg("fa6").expect("rmm") as u64, (-1.0f64).to_bits());
    assert_eq!(t0.get_reg("fa7").expect("dyn") as u64, (-1.0f64).to_bits());
    assert_eq!(
        t0.get_reg("ft0").expect("fround.s") as u64,
        NANBOX_HI | u64::from((-2.0f32).to_bits())
    );
    assert_eq!(t0.get_reg("ft1").expect("unbox") as u64, CANON_QNAN_S);
    assert_eq!(
        t0.get_reg("ft2").expect("fminm") as u64,
        (-0.0f64).to_bits()
    );
    assert_eq!(t0.get_reg("ft3").expect("fmaxm") as u64, 0.0f64.to_bits());
    assert_eq!(t0.get_reg("ft4").expect("fminm qnan") as u64, CANON_QNAN_D);
    assert_eq!(t0.get_reg("a0").expect("fleq qnan") as u64, 0);
    assert_eq!(t0.get_reg("a1").expect("fltq qnan") as u64, 0);
    assert_eq!(t0.get_reg("a2").expect("fleq 0") as u64, 1);
    assert_eq!(t0.get_reg("a3").expect("fltq 0") as u64, 0);
    assert_eq!(t0.cpu().fp.flags, FpFlags::INEXACT);
}

#[test]
fn riscv64_floor_ceil_trunc_rint_fma_match_tier0_in_jit() {
    // Hot loop exercising both Zfa (`fround*`/`fmadd.d`) and RV64GC fallback (`fcvt.l.d`/
    // `fcvt.d.l`/`fsgnj.d`/`fadd.d`/`fsub.d`) for `floor`/`ceil`/`trunc`/`rint`/`fma`, matching
    // `python/tests/test_cross_arch_user.py` inputs (`x = 1.25`, `y = -2.75`, `ep = 1+2^-52`,
    // `em = 1-2^-52`).
    let words: &[u32] = &[
        0x5a05_75d3,        // 0x00: fsqrt.d    fa1, fa0, dyn
        0x4248_a653,        // 0x04: fround.d   fa2, fa7, rdn (floor)
        0x4248_b6d3,        // 0x08: fround.d   fa3, fa7, rup (ceil)
        0x4248_9753,        // 0x0c: fround.d   fa4, fa7, rtz (trunc)
        0x4258_f7d3,        // 0x10: froundnx.d fa5, fa7, dyn (rint)
        0x02d6_7653,        // 0x14: fadd.d     fa2, fa2, fa3, dyn
        0x02e6_7653,        // 0x18: fadd.d     fa2, fa2, fa4, dyn
        0x02f6_7653,        // 0x1c: fadd.d     fa2, fa2, fa5, dyn
        0x02c5_f5d3,        // 0x20: fadd.d     fa1, fa1, fa2, dyn
        0xa329_f843,        // 0x24: fmadd.d    fa6, fs3, fs2, fs4, dyn (-2^-104)
        0xc228_a553,        // 0x28: fcvt.l.d   a0, fa7, rdn       (RV64GC fallback floor)
        0xd225_2053,        // 0x2c: fcvt.d.l   ft0, a0, rdn
        0x2310_0053,        // 0x30: fsgnj.d    ft0, ft0, fa7
        0x231a_80d3,        // 0x34: fsgnj.d    ft1, fs5, fa7      (copysign(2^52, y))
        0x0218_f153,        // 0x38: fadd.d     ft2, fa7, ft1, dyn (RV64GC s_rint)
        0x0a11_7153,        // 0x3c: fsub.d     ft2, ft2, ft1, dyn
        0x2311_0153,        // 0x40: fsgnj.d    ft2, ft2, fa7
        0xfff4_8493,        // 0x44: addi       s1, s1, -1
        enc_bne(9, 0, -72), // 0x48: bne        s1, zero, -0x48
        0x0010_0073,        // 0x4c: ebreak
    ];
    let mut code = Vec::with_capacity(words.len() * 4);
    for &w in words {
        code.extend_from_slice(&w.to_le_bytes());
    }

    let ep = 1.0f64 + f64::from_bits(0x3cb0_0000_0000_0000);
    let em = 1.0f64 - f64::from_bits(0x3cb0_0000_0000_0000);
    let neg_2m104 = (-f64::from_bits(0x3970_0000_0000_0000)).to_bits();
    let y = -2.75f64;
    let want_r = 1.25f64.sqrt() + (y.floor() + y.ceil() + y.trunc() + y.round_ties_even());

    let t0 = assert_tier0_matches_jit(
        &code,
        |emu| {
            emu.set_reg("s1", 6).expect("s1");
            emu.set_reg("fa0", u128::from(1.25f64.to_bits()))
                .expect("fa0");
            emu.set_reg("fa7", u128::from(y.to_bits())).expect("fa7");
            emu.set_reg("fs2", u128::from(em.to_bits())).expect("fs2");
            emu.set_reg("fs3", u128::from(ep.to_bits())).expect("fs3");
            emu.set_reg("fs4", u128::from((-1.0f64).to_bits()))
                .expect("fs4");
            emu.set_reg("fs5", u128::from(((1u64 << 52) as f64).to_bits()))
                .expect("fs5");
        },
        3000,
        &[
            "a0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "ft0", "ft2", "s1",
        ],
    );

    assert_eq!(t0.get_reg("fa1").expect("r") as u64, want_r.to_bits());
    assert_eq!(t0.get_reg("fa6").expect("fma") as u64, neg_2m104);
    assert_eq!(
        t0.get_reg("ft0").expect("fb floor") as u64,
        (-3.0f64).to_bits()
    );
    assert_eq!(
        t0.get_reg("ft2").expect("fb rint") as u64,
        (-3.0f64).to_bits()
    );
}
