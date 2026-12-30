// SPDX-License-Identifier: MIT OR Apache-2.0
//! Regression tests for RISC-V64 FP (`F`, `D`, `C`, `Zfa`, FP CSRs) and RV32F `fmv.x.w`
//! across `enable_hot_isa = false`, `enable_hot_isa = true`, and `exec_only = true`.

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use gndli_core::Address;
use gndli_emu::{EmuExit, Emulator, FpFlags, PagePerm, RoundingMode};
use gndli_sleigh::{CompiledIsa, LanguageRegistry, RegistryLoadOptions};

const CODE_ADDR: u64 = 0x10_000;
const DATA_ADDR: u64 = 0x20_000;
const STACK_TOP: u64 = 0x30_800;
const PAGE_BYTES: u64 = 0x1_000;
const NANBOX_HI: u64 = 0xffff_ffff_0000_0000;
const CANON_QNAN_S: u64 = 0xffff_ffff_7fc0_0000;
const CANON_QNAN_D: u64 = 0x7ff8_0000_0000_0000;
const EXPECTED_FP_LIBM_HASH: u64 = 0x19ff_b8cc_56d0_098a;
const MIX_K: u64 = 0x9e37_79b9_7f4a_7c15;

// Compiler-generated (`clang --target=riscv64-linux-gnu -march=rva23u64 -O2`) Cody-Waite
// `sqrt(1.25)` + `sin(1.25) + cos(1.25)` hash exercising `fli.d`, `c.fsdsp`, `c.fldsp`,
// `c.fld`, `fld`, `fsub.d`, `fmul.d`, `fmadd.d`, `fsqrt.d`, `fmv.x.d`, `c.mul`, `c.xor`, `ret`.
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

fn load_rv64(hot: bool, exec_only: bool) -> Arc<CompiledIsa> {
    static REF_FULL: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    static HOT_FULL: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    static HOT_EXEC: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    let slot = match (hot, exec_only) {
        (false, _) => &REF_FULL,
        (true, false) => &HOT_FULL,
        (true, true) => &HOT_EXEC,
    };
    Arc::clone(slot.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
        let mut reg = LanguageRegistry::new();
        assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
        let opts = match (hot, exec_only) {
            (false, _) => RegistryLoadOptions::default(),
            (true, false) => RegistryLoadOptions::with_hot_isa(),
            (true, true) => RegistryLoadOptions::fast_exec(),
        };
        let isa = reg
            .load_language_with_options("RISCV:LE:64:default", Some("gcc"), opts)
            .expect("load riscv64");
        Arc::new(isa)
    }))
}

fn load_rv32() -> Arc<CompiledIsa> {
    static RV32: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(RV32.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
        let mut reg = LanguageRegistry::new();
        assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
        let isa = reg
            .load_language_with_options(
                "RISCV:LE:32:default",
                Some("gcc"),
                RegistryLoadOptions::default(),
            )
            .expect("load riscv32");
        Arc::new(isa)
    }))
}

fn new_emu(isa: Arc<CompiledIsa>, code: &[u8]) -> Emulator {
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

fn pack_words(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn box_f32(v: f32) -> u64 {
    NANBOX_HI | u64::from(v.to_bits())
}

#[test]
fn riscv64_fp_moves_loads_stores_and_compressed() {
    for (hot, exec_only) in [(false, false), (true, false), (true, true)] {
        let isa = load_rv64(hot, exec_only);
        let mut code = Vec::new();
        // fmv.d.x fa0, a0; fmv.x.d a1, fa0; fmv.x.d zero, fa0
        code.extend_from_slice(&0xf205_0553u32.to_le_bytes());
        code.extend_from_slice(&0xe205_05d3u32.to_le_bytes());
        code.extend_from_slice(&0xe205_0053u32.to_le_bytes());
        // fmv.w.x fa1, a2; fmv.x.w a3, fa1 (negative bit-31 -> sign-extended!)
        code.extend_from_slice(&0xf006_05d3u32.to_le_bytes());
        code.extend_from_slice(&0xe005_86d3u32.to_le_bytes());
        // fmv.w.x fa2, a4; fmv.x.w a5, fa2 (positive bit-31 -> zero upper 32!)
        code.extend_from_slice(&0xf007_0653u32.to_le_bytes());
        code.extend_from_slice(&0xe006_07d3u32.to_le_bytes());
        // c.fsdsp fa0, 0xa8(sp); c.fldsp fa3, 0xa8(sp)
        code.extend_from_slice(&0xb52au16.to_le_bytes());
        code.extend_from_slice(&0x36aau16.to_le_bytes()); // c.fldsp fa3, 0xa8(sp)
        // c.fsd fa3, 0xf8(a0_base=s0); c.fld fa4, 0xf8(s0)
        code.extend_from_slice(&0xbc14u16.to_le_bytes()); // c.fsd fa3, 0xf8(s0)
        code.extend_from_slice(&0x3c18u16.to_le_bytes()); // c.fld fa4, 0xf8(s0)
        // fsw fa1, 0x10(s0); flw fa5, 0x10(s0)
        code.extend_from_slice(&0x00b4_2827u32.to_le_bytes());
        code.extend_from_slice(&0x0104_2787u32.to_le_bytes());
        // fsd fa4, 0x20(s0); fld ft0, 0x20(s0)
        code.extend_from_slice(&0x02e4_3027u32.to_le_bytes());
        code.extend_from_slice(&0x0204_3007u32.to_le_bytes());

        let mut emu = new_emu(isa, &code);
        let d_bits = 1.25f64.to_bits();
        let neg_f32 = (-1.25f32).to_bits();
        let pos_f32 = 1.25f32.to_bits();
        emu.set_reg("a0", u128::from(d_bits)).expect("a0");
        emu.set_reg("a2", u128::from(neg_f32)).expect("a2");
        emu.set_reg("a4", u128::from(pos_f32)).expect("a4");
        emu.set_reg("s0", u128::from(DATA_ADDR)).expect("s0");
        assert_eq!(emu.run(15), EmuExit::StepLimit);

        assert_eq!(emu.get_reg("fa0").expect("fa0") as u64, d_bits);
        assert_eq!(emu.get_reg("a1").expect("fmv.x.d") as u64, d_bits);
        assert_eq!(emu.get_reg("zero").expect("zero") as u64, 0);
        assert_eq!(
            emu.get_reg("fa1").expect("fmv.w.x nanbox") as u64,
            NANBOX_HI | u64::from(neg_f32)
        );
        assert_eq!(
            emu.get_reg("a3").expect("fmv.x.w sext") as u64,
            i64::from(neg_f32 as i32) as u64
        );
        assert_eq!(
            emu.get_reg("a5").expect("fmv.x.w pos") as u64,
            u64::from(pos_f32)
        );
        assert_eq!(emu.get_reg("fa3").expect("c.fldsp") as u64, d_bits);
        assert_eq!(emu.get_reg("fa4").expect("c.fld") as u64, d_bits);
        assert_eq!(
            emu.get_reg("fa5").expect("flw nanbox") as u64,
            NANBOX_HI | u64::from(neg_f32)
        );
        assert_eq!(emu.get_reg("ft0").expect("fld") as u64, d_bits);
    }
}

#[test]
fn riscv64_fclass_all_ten_classes_and_nanboxing() {
    let code = pack_words(&[
        0xe205_1553, // fclass.d a0, fa0
        0xe005_95d3, // fclass.s a1, fa1
    ]);
    let d_cases: &[(u64, u64)] = &[
        (f64::NEG_INFINITY.to_bits(), 1 << 0),
        ((-3.5f64).to_bits(), 1 << 1),
        (0x8000_0000_0000_0001, 1 << 2),
        ((-0.0f64).to_bits(), 1 << 3),
        (0.0f64.to_bits(), 1 << 4),
        (0x0000_0000_0000_0001, 1 << 5),
        (3.5f64.to_bits(), 1 << 6),
        (f64::INFINITY.to_bits(), 1 << 7),
        (0x7ff0_0000_0000_0001, 1 << 8), // sNaN
        (0x7ff8_0000_0000_0000, 1 << 9), // qNaN
        (0xfff8_0000_0000_0001, 1 << 9), // -qNaN -> still bit 9
    ];
    let s_cases: &[(u64, u64)] = &[
        (box_f32(f32::NEG_INFINITY), 1 << 0),
        (box_f32(-2.5f32), 1 << 1),
        (NANBOX_HI | 0x8000_0001, 1 << 2),
        (box_f32(-0.0f32), 1 << 3),
        (box_f32(0.0f32), 1 << 4),
        (NANBOX_HI | 0x0000_0001, 1 << 5),
        (box_f32(2.5f32), 1 << 6),
        (box_f32(f32::INFINITY), 1 << 7),
        (NANBOX_HI | 0x7f80_0001, 1 << 8),     // sNaN
        (NANBOX_HI | 0x7fc0_0000, 1 << 9),     // qNaN
        (u64::from(1.0f32.to_bits()), 1 << 9), // un-NaN-boxed -> canonical qNaN!
    ];
    for hot in [false, true] {
        let isa = load_rv64(hot, false);
        for (&(db, dw), &(sb, sw)) in d_cases.iter().zip(s_cases.iter()) {
            let mut emu = new_emu(Arc::clone(&isa), &code);
            emu.set_reg("fa0", u128::from(db)).expect("fa0");
            emu.set_reg("fa1", u128::from(sb)).expect("fa1");
            assert_eq!(emu.run(2), EmuExit::StepLimit);
            assert_eq!(emu.get_reg("a0").expect("fclass.d") as u64, dw);
            assert_eq!(emu.get_reg("a1").expect("fclass.s") as u64, sw);
        }
    }
}

#[test]
fn riscv64_single_rounding_fma_fminmax_and_sign_inject() {
    // fmadd.d / fmsub.d / fnmsub.d / fnmadd.d + fmin.d / fmax.d + fsgnj*.s
    let code = pack_words(&[
        0x6ac5_f543, // fmadd.d fa0, fa1, fa2, fa3, dyn
        0x6ac5_f547, // fmsub.d fa0, fa1, fa2, fa3, dyn
        0x6ac5_f54b, // fnmsub.d fa0, fa1, fa2, fa3, dyn
        0x6ac5_f54f, // fnmadd.d fa0, fa1, fa2, fa3, dyn
        0x2ac5_8553, // fmin.d fa0, fa1, fa2
        0x2ac5_9553, // fmax.d fa0, fa1, fa2
        0x20c5_8553, // fsgnj.s fa0, fa1, fa2
        0x20c5_9553, // fsgnjn.s fa0, fa1, fa2
        0x20c5_a553, // fsgnjx.s fa0, fa1, fa2
    ]);
    let ep = 1.0f64 + f64::from_bits(0x3cb0_0000_0000_0000); // 1 + 2^-52
    let em = 1.0f64 - f64::from_bits(0x3cb0_0000_0000_0000); // 1 - 2^-52
    let neg_2m104 = (-f64::from_bits(0x3970_0000_0000_0000)).to_bits(); // -2^-104
    let pos_2m104 = f64::from_bits(0x3970_0000_0000_0000).to_bits();

    for hot in [false, true] {
        let mut emu = new_emu(load_rv64(hot, false), &code);
        // fmadd.d(1+2^-52, 1-2^-52, -1.0) == -2^-104 (double rounding yields 0.0!)
        emu.set_reg("fa1", u128::from(ep.to_bits())).expect("fa1");
        emu.set_reg("fa2", u128::from(em.to_bits())).expect("fa2");
        emu.set_reg("fa3", u128::from((-1.0f64).to_bits()))
            .expect("fa3");
        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("fa0").expect("fmadd.d") as u64, neg_2m104);

        // fmsub.d(1+2^-52, 1-2^-52, +1.0) == -2^-104 (Dekker MUL2 error term!)
        emu.set_reg("fa3", u128::from(1.0f64.to_bits()))
            .expect("fa3");
        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("fa0").expect("fmsub.d") as u64, neg_2m104);

        // fnmsub.d(1+2^-52, 1-2^-52, +1.0) == -(ep*em) + 1.0 == +2^-104
        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("fa0").expect("fnmsub.d") as u64, pos_2m104);

        // fnmadd.d(2.0, 3.0, 5.0) == -(2*3) - 5 == -11.0
        emu.set_reg("fa1", u128::from(2.0f64.to_bits()))
            .expect("fa1");
        emu.set_reg("fa2", u128::from(3.0f64.to_bits()))
            .expect("fa2");
        emu.set_reg("fa3", u128::from(5.0f64.to_bits()))
            .expect("fa3");
        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!(
            emu.get_reg("fa0").expect("fnmadd.d") as u64,
            (-11.0f64).to_bits()
        );

        // fmin.d(-0.0, +0.0) == -0.0; fmax.d(-0.0, +0.0) == +0.0
        emu.set_reg("fa1", u128::from((-0.0f64).to_bits()))
            .expect("fa1");
        emu.set_reg("fa2", u128::from(0.0f64.to_bits()))
            .expect("fa2");
        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!(
            emu.get_reg("fa0").expect("fmin.d") as u64,
            (-0.0f64).to_bits()
        );
        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("fa0").expect("fmax.d") as u64, 0.0f64.to_bits());

        // fsgnj.s / fsgnjn.s / fsgnjx.s preserve NaN-boxing
        emu.set_reg("fa1", u128::from(box_f32(3.5f32)))
            .expect("fa1");
        emu.set_reg("fa2", u128::from(box_f32(-1.0f32)))
            .expect("fa2");
        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("fa0").expect("fsgnj.s") as u64, box_f32(-3.5));
        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("fa0").expect("fsgnjn.s") as u64, box_f32(3.5));
        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("fa0").expect("fsgnjx.s") as u64, box_f32(-3.5));
    }

    // fmin.d / fmax.d with NaN operands (IEEE 754-2008 minNum/maxNum).
    let nan_code = pack_words(&[0x2ac5_8553, 0x2ac5_9553]);
    let mut emu = new_emu(load_rv64(false, false), &nan_code);
    emu.set_reg("fa1", u128::from(CANON_QNAN_D)).expect("fa1");
    emu.set_reg("fa2", u128::from(4.25f64.to_bits()))
        .expect("fa2");
    assert_eq!(emu.run(2), EmuExit::StepLimit);
    assert_eq!(
        emu.get_reg("fa0").expect("fmax nan") as u64,
        4.25f64.to_bits()
    );
    let mut emu2 = new_emu(load_rv64(false, false), &nan_code);
    emu2.set_reg("fa1", u128::from(0xfff8_0000_0000_0005u64))
        .expect("fa1");
    emu2.set_reg("fa2", u128::from(0x7ff8_0000_0000_0009u64))
        .expect("fa2");
    assert_eq!(emu2.run(1), EmuExit::StepLimit);
    assert_eq!(
        emu2.get_reg("fa0").expect("fmin both nan") as u64,
        CANON_QNAN_D
    );
}

#[test]
fn riscv64_fcvt_rounding_unsigned_saturation_and_fcvtmod() {
    let code = pack_words(&[
        0xc205_0553, // fcvt.w.d a0, fa0, rne
        0xc205_1553, // fcvt.w.d a0, fa0, rtz
        0xc205_2553, // fcvt.w.d a0, fa0, rdn
        0xc205_3553, // fcvt.w.d a0, fa0, rup
        0xc205_4553, // fcvt.w.d a0, fa0, rmm
        0xc215_1553, // fcvt.wu.d a0, fa0, rtz
        0xc235_1553, // fcvt.lu.d a0, fa0, rtz
        0xc225_0553, // fcvt.l.d a0, fa0, rne
        0xc285_1553, // fcvtmod.w.d a0, fa0, rtz (Zfa)
        0xd205_7553, // fcvt.d.w fa0, a0, dyn (funct3=7!)
        0xd215_7553, // fcvt.d.wu fa0, a0, dyn (funct3=7!)
        0x4205_f553, // fcvt.d.s fa0, fa1, dyn (funct3=7!)
        0x4015_a553, // fcvt.s.d fa0, fa1, rdn (static rm!)
    ]);
    let mut emu = new_emu(load_rv64(true, false), &code);
    // 2.5 -> rne: 2, rtz: 2, rdn: 2, rup: 3, rmm: 3
    emu.set_reg("fa0", u128::from(2.5f64.to_bits()))
        .expect("fa0");
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("rne 2.5") as u64, 2);
    // -2.5 -> rtz: -2, rdn: -3, rup: -2, rmm: -3
    emu.set_reg("fa0", u128::from((-2.5f64).to_bits()))
        .expect("fa0");
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("rtz -2.5") as u64, (-2i64) as u64);
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("rdn -2.5") as u64, (-3i64) as u64);
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("rup -2.5") as u64, (-2i64) as u64);
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("rmm -2.5") as u64, (-3i64) as u64);

    // fcvt.wu.d(3_000_000_000.0) -> sign-extended 0xffff_ffff_b2d0_5e00
    emu.set_reg("fa0", u128::from(3_000_000_000.0f64.to_bits()))
        .expect("fa0");
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(
        emu.get_reg("a0").expect("fcvt.wu.d >2^31") as u64,
        0xffff_ffff_b2d0_5e00
    );

    // fcvt.lu.d(2^63 + 2048.0) -> exact u64 0x8000_0000_0000_0800 (ULP at 2^63 is 2^11 = 2048)
    let big_u64 = (1u64 << 63) + 2048;
    emu.set_reg("fa0", u128::from((big_u64 as f64).to_bits()))
        .expect("fa0");
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("fcvt.lu.d >2^63") as u64, big_u64);

    // fcvt.l.d(NaN) -> i64::MAX
    emu.set_reg("fa0", u128::from(CANON_QNAN_D)).expect("fa0");
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(
        emu.get_reg("a0").expect("fcvt.l.d NaN") as u64,
        i64::MAX as u64
    );

    // fcvtmod.w.d(2^32 + 5.75) -> 5
    emu.set_reg("fa0", u128::from(((1u64 << 32) as f64 + 5.75).to_bits()))
        .expect("fa0");
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("fcvtmod.w.d") as u64, 5);

    // fcvt.d.w (dyn), fcvt.d.wu (dyn), fcvt.d.s (dyn), fcvt.s.d (rdn)
    emu.set_reg("a0", u128::from(0xffff_ffffu64)).expect("a0");
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(
        emu.get_reg("fa0").expect("fcvt.d.w dyn") as u64,
        (-1.0f64).to_bits()
    );
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(
        emu.get_reg("fa0").expect("fcvt.d.wu dyn") as u64,
        4_294_967_295.0f64.to_bits()
    );
    emu.set_reg("fa1", u128::from(box_f32(1.5f32)))
        .expect("fa1");
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(
        emu.get_reg("fa0").expect("fcvt.d.s dyn") as u64,
        1.5f64.to_bits()
    );
    // 1.0 + 2^-24 rounds down to 1.0 in RDN (f32 NaN-boxed)
    emu.set_reg(
        "fa1",
        u128::from((1.0f64 + f64::from_bits(0x3e70_0000_0000_0000)).to_bits()),
    )
    .expect("fa1");
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(
        emu.get_reg("fa0").expect("fcvt.s.d rdn") as u64,
        box_f32(1.0f32)
    );

    // Also verify negative underflow & NaN saturation on unsigned conversions.
    let sat_code = pack_words(&[
        0xc215_0553, // fcvt.wu.d a0, fa0, rne
        0xc235_05d3, // fcvt.lu.d a1, fa0, rne
    ]);
    let mut semu = new_emu(load_rv64(false, false), &sat_code);
    semu.set_reg("fa0", u128::from((-1.5f64).to_bits()))
        .expect("fa0");
    assert_eq!(semu.run(2), EmuExit::StepLimit);
    assert_eq!(semu.get_reg("a0").expect("wu neg") as u64, 0);
    assert_eq!(semu.get_reg("a1").expect("lu neg") as u64, 0);
    assert!(semu.cpu().fp.flags.contains(FpFlags::INVALID_OP));

    let mut nemu = new_emu(load_rv64(false, false), &sat_code);
    nemu.set_reg("fa0", u128::from(CANON_QNAN_D)).expect("fa0");
    assert_eq!(nemu.run(2), EmuExit::StepLimit);
    assert_eq!(nemu.get_reg("a0").expect("wu nan") as u64, u64::MAX);
    assert_eq!(nemu.get_reg("a1").expect("lu nan") as u64, u64::MAX);

    // Single-precision un-NaN-boxed input yields canonical qNaN.
    let unbox_code = pack_words(&[0x00c5_f553]); // fadd.s fa0, fa1, fa2, dyn
    let mut uemu = new_emu(load_rv64(false, false), &unbox_code);
    uemu.set_reg("fa1", u128::from(1.0f32.to_bits()))
        .expect("fa1");
    uemu.set_reg("fa2", u128::from(box_f32(2.0f32)))
        .expect("fa2");
    assert_eq!(uemu.run(1), EmuExit::StepLimit);
    assert_eq!(
        uemu.get_reg("fa0").expect("unbox qnan") as u64,
        CANON_QNAN_S
    );
}

#[test]
fn riscv64_fp_csr_sync_and_static_rounding() {
    let code = pack_words(&[
        0x0021_5573, // fsrmi a0, 2 (RDN)
        0x0020_25f3, // frrm a1
        0x02c5_f553, // fadd.d fa0, fa1, fa2, dyn (uses RDN!)
        0x02c5_b653, // fadd.d fa2, fa1, fa2, rup (static RUP overrides RDN!)
        0x0030_26f3, // frcsr a3
        0x0035_1773, // fscsr a4, a0 (restore RNE + clear flags)
        0x0020_27f3, // frrm a5
    ]);
    let mut emu = new_emu(load_rv64(true, false), &code);
    // 1.0 + 2^-53: in RDN = 1.0, in RUP = 1.0 + 2^-52
    let eps = f64::from_bits(0x3ca0_0000_0000_0000); // 2^-53
    emu.set_reg("fa1", u128::from(1.0f64.to_bits()))
        .expect("fa1");
    emu.set_reg("fa2", u128::from(eps.to_bits())).expect("fa2");
    assert_eq!(emu.run(7), EmuExit::StepLimit);

    assert_eq!(emu.get_reg("a0").expect("old frm") as u64, 0);
    assert_eq!(emu.get_reg("a1").expect("rdn frm") as u64, 2);
    assert_eq!(
        emu.get_reg("fa0").expect("rdn add") as u64,
        1.0f64.to_bits()
    );
    assert_eq!(
        emu.get_reg("fa2").expect("rup add") as u64,
        0x3ff0_0000_0000_0001
    );
    // fcsr = (frm=2 << 5) | NX(1) = 0x41
    assert_eq!(emu.get_reg("a3").expect("fcsr") as u64, 0x41);
    assert_eq!(emu.get_reg("a4").expect("prev fcsr") as u64, 0x41);
    assert_eq!(emu.get_reg("a5").expect("restored frm") as u64, 0);
    assert_eq!(emu.cpu().fp.rounding_mode, RoundingMode::NearestTiesToEven);
    assert!(emu.cpu().fp.flags.is_empty());
}

#[test]
fn riscv64_fp_libm_hash_sin_cos_sqrt_exact_parity() {
    let tbl: [u64; 16] = [
        0x3ff9_21fb_5444_2d18, // pio2_hi
        0x3c91_a626_3314_5c07, // pio2_lo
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
    let sentinel_ret = CODE_ADDR + 0x400;

    for (hot, exec_only) in [(false, false), (true, false), (true, true)] {
        let isa = load_rv64(hot, exec_only);
        let ram = isa.info().default_space;
        let mut emu = new_emu(isa, RV64_FP_LIBM_HASH_CODE);
        emu.mmu_mut()
            .write_bytes_raw(Address::new(ram, DATA_ADDR), &tbl_bytes, true)
            .expect("write tbl");
        emu.mmu_mut()
            .write_bytes_raw(
                Address::new(ram, sentinel_ret),
                &0x0010_0073u32.to_le_bytes(), // ebreak
                true,
            )
            .expect("write ebreak");
        emu.set_reg("a0", u128::from(DATA_ADDR)).expect("a0");
        emu.set_reg("a1", u128::from(MIX_K)).expect("a1");
        emu.set_reg("ra", u128::from(sentinel_ret)).expect("ra");

        assert_eq!(
            emu.run(512),
            EmuExit::Breakpoint(Address::new(ram, sentinel_ret))
        );
        assert_eq!(
            emu.get_reg("a0").expect("fp_libm_hash") as u64,
            EXPECTED_FP_LIBM_HASH
        );
    }
}

#[test]
fn riscv32_fmv_x_w_returns_fp_bits_not_zero() {
    let isa = load_rv32();
    let code = pack_words(&[0xe005_0553]); // fmv.x.w a0, fa0
    let mut emu = new_emu(isa, &code);
    let f_bits = (-1.25f32).to_bits();
    emu.set_reg("fa0", u128::from(f_bits)).expect("fa0");
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("rv32 fmv.x.w") as u32, f_bits);
}

#[test]
fn riscv64_fp_csr_rd_eq_rs1_and_zicsr_nowrite_rules() {
    for (hot, exec_only) in [(false, false), (true, false), (true, true)] {
        let isa = load_rv64(hot, exec_only);

        // Verify `csrrc`/`csrrsi`/`csrrci` with `rs1 == x0`/`uimm == 0` decode via `CallOther`
        // (never emitting a direct `Store` to `csreg`), and test `fscsr`/`fsrm`/`fsflags a0, a0`.
        let code = pack_words(&[
            0x0035_1573, // fscsr a0, a0   (csrrw a0, fcsr, a0)
            0x0025_95f3, // fsrm a1, a1    (csrrw a1, frm, a1)
            0x0016_1673, // fsflags a2, a2 (csrrw a2, fflags, a2)
            0x0010_36f3, // csrrc a3, fflags, zero (no-write)
            0x0010_6773, // csrrsi a4, fflags, 0   (no-write)
            0x0010_77f3, // csrrci a5, fflags, 0   (no-write)
            0x0010_2873, // csrrs a6, fflags, zero (no-write)
            0x0018_a8f3, // csrrs a7, fflags, a7   (rd == rs1 set bits)
            0x0014_3473, // csrrc s0, fflags, s0   (rd == rs1 clear bits)
            0x0034_9073, // csrrw zero, fcsr, s1   (rd == x0 write only)
            0x0010_52f3, // csrrwi t0, fflags, 0   (uimm == 0 DOES write 0)
        ]);
        let mut emu = new_emu(Arc::clone(&isa), &code);

        // Confirm `csrrc`/`csrrsi`/`csrrci` do not emit `PcodeOp::Store` to `csreg`.
        let ram = isa.info().default_space;
        for off in [12u64, 16, 20] {
            let dec = isa
                .decode(
                    Address::new(ram, CODE_ADDR + off),
                    &code[off as usize..off as usize + 4],
                    isa.default_context(),
                )
                .expect("decode fp csr");
            assert!(
                dec.ops
                    .iter()
                    .all(|op| op.op != gndli_sleigh::PcodeOp::Store),
                "no-write CSR at +{off} must not emit Store: {:?}",
                dec.ops
            );
        }

        // Initial fcsr = 0x45 (frm=2 RDN, fflags=0x05 = OF|NX).
        emu.cpu_mut().fp.rounding_mode = RoundingMode::TowardNegative;
        emu.cpu_mut().fp.flags = FpFlags::OVERFLOW | FpFlags::INEXACT;

        // 1) fscsr a0, a0: fcsr 0x45 -> 0x71 (frm=3 RUP, fflags=0x11 = NV|NX), a0 = 0x45.
        emu.set_reg("a0", 0x71).expect("a0");
        // 2) fsrm a1, a1: frm 3 -> 1 (RTZ), fcsr becomes 0x31, a1 = 3.
        emu.set_reg("a1", 1).expect("a1");
        // 3) fsflags a2, a2: fflags 0x11 -> 0x05 (OF|NX), fcsr becomes 0x25, a2 = 0x11.
        emu.set_reg("a2", 0x05).expect("a2");
        // 8) csrrs a7, fflags, a7: fflags 0x05 |= 0x08 (DZ) -> 0x0d, a7 = 0x05.
        emu.set_reg("a7", 0x08).expect("a7");
        // 9) csrrc s0, fflags, s0: fflags 0x0d &= !0x04 (clear OF) -> 0x09, s0 = 0x0d.
        emu.set_reg("s0", 0x04).expect("s0");
        // 10) csrrw zero, fcsr, s1: fcsr -> 0x45 (frm=2 RDN, fflags=0x05), x0 stays 0.
        emu.set_reg("s1", 0x45).expect("s1");

        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("a0").expect("fscsr old") as u64, 0x45);
        assert_eq!(emu.cpu().fp.rounding_mode, RoundingMode::TowardPositive);
        assert_eq!(emu.cpu().fp.flags, FpFlags::INVALID_OP | FpFlags::INEXACT);

        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("a1").expect("fsrm old") as u64, 3);
        assert_eq!(emu.cpu().fp.rounding_mode, RoundingMode::TowardZero);
        assert_eq!(emu.cpu().fp.flags, FpFlags::INVALID_OP | FpFlags::INEXACT);

        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("a2").expect("fsflags old") as u64, 0x11);
        assert_eq!(emu.cpu().fp.rounding_mode, RoundingMode::TowardZero);
        assert_eq!(emu.cpu().fp.flags, FpFlags::OVERFLOW | FpFlags::INEXACT);

        // Steps 4..=7: csrrc/csrrsi/csrrci/csrrs with rs1==0 / uimm==0 must NOT alter fflags/frm.
        assert_eq!(emu.run(4), EmuExit::StepLimit);
        for reg in ["a3", "a4", "a5", "a6"] {
            assert_eq!(emu.get_reg(reg).expect(reg) as u64, 0x05);
        }
        assert_eq!(emu.cpu().fp.rounding_mode, RoundingMode::TowardZero);
        assert_eq!(emu.cpu().fp.flags, FpFlags::OVERFLOW | FpFlags::INEXACT);

        // Steps 8..=9: rd == rs1 for csrrs and csrrc.
        assert_eq!(emu.run(2), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("a7").expect("csrrs old") as u64, 0x05);
        assert_eq!(emu.get_reg("s0").expect("csrrc old") as u64, 0x0d);
        assert_eq!(emu.cpu().fp.flags, FpFlags::DIV_BY_ZERO | FpFlags::INEXACT);

        // Step 10: csrrw zero, fcsr, s1 writes fcsr and leaves x0 == 0.
        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("zero").expect("x0"), 0);
        assert_eq!(emu.cpu().fp.rounding_mode, RoundingMode::TowardNegative);
        assert_eq!(emu.cpu().fp.flags, FpFlags::OVERFLOW | FpFlags::INEXACT);

        // Step 11: csrrwi t0, fflags, 0 DOES clear fflags while preserving frm.
        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("t0").expect("csrrwi old") as u64, 0x05);
        assert_eq!(emu.cpu().fp.rounding_mode, RoundingMode::TowardNegative);
        assert!(emu.cpu().fp.flags.is_empty());
    }
}

#[test]
fn riscv64_fp_dyn_double_ops_canonicalize_nans_without_breaking_fsgnj() {
    let qnan_neg5: u64 = 0xfff8_0000_0000_0005;
    let snan_neg1: u64 = 0xfff0_0000_0000_0001;
    let code = pack_words(&[
        0x02c5_f553, // fadd.d  fa0, fa1, fa2, dyn
        0x0ac5_f6d3, // fsub.d  fa3, fa1, fa2, dyn
        0x12c5_f753, // fmul.d  fa4, fa1, fa2, dyn
        0x1ac5_f7d3, // fdiv.d  fa5, fa1, fa2, dyn
        0x5a05_f853, // fsqrt.d fa6, fa1, dyn
        0x22b5_98d3, // fsgnjn.d fa7, fa1, fa1 (fneg.d: preserves payload, flips sign)
    ]);

    for (hot, exec_only) in [(false, false), (true, false), (true, true)] {
        let isa = load_rv64(hot, exec_only);

        // Quiet NaN input: canonical qNaN output, NV stays clear.
        let mut emu = new_emu(Arc::clone(&isa), &code);
        emu.set_reg("fa1", u128::from(qnan_neg5)).expect("fa1");
        emu.set_reg("fa2", u128::from(1.0f64.to_bits()))
            .expect("fa2");
        assert_eq!(emu.run(6), EmuExit::StepLimit);
        for reg in ["fa0", "fa3", "fa4", "fa5", "fa6"] {
            assert_eq!(
                emu.get_reg(reg).expect(reg) as u64,
                CANON_QNAN_D,
                "{reg} must canonicalize -qNaN5 in dyn mode"
            );
        }
        assert_eq!(
            emu.get_reg("fa7").expect("fneg.d") as u64,
            qnan_neg5 ^ (1u64 << 63)
        );
        assert!(!emu.cpu().fp.flags.contains(FpFlags::INVALID_OP));
        assert!(!emu.cpu().fp.default_nan);

        // Signaling NaN input: canonical qNaN output AND sets NV.
        let mut emu_s = new_emu(isa, &code);
        emu_s.set_reg("fa1", u128::from(snan_neg1)).expect("fa1");
        emu_s
            .set_reg("fa2", u128::from(1.0f64.to_bits()))
            .expect("fa2");
        assert_eq!(emu_s.run(6), EmuExit::StepLimit);
        for reg in ["fa0", "fa3", "fa4", "fa5", "fa6"] {
            assert_eq!(
                emu_s.get_reg(reg).expect(reg) as u64,
                CANON_QNAN_D,
                "{reg} must canonicalize -sNaN1 in dyn mode"
            );
        }
        assert_eq!(
            emu_s.get_reg("fa7").expect("fneg.d") as u64,
            snan_neg1 ^ (1u64 << 63)
        );
        assert!(emu_s.cpu().fp.flags.contains(FpFlags::INVALID_OP));
        assert!(!emu_s.cpu().fp.default_nan);
    }
}

const fn enc_fround(single: bool, nx: bool, rm: u32) -> u32 {
    let f7 = if single { 0x20u32 } else { 0x21u32 };
    let rs2 = if nx { 5u32 } else { 4u32 };
    (f7 << 25) | (rs2 << 20) | (11 << 15) | (rm << 12) | (10 << 7) | 0x53
}

struct FroundCaseD {
    input: u64,
    out: [u64; 5],
    nx: bool,
    nv: bool,
}

impl FroundCaseD {
    const fn new(input: u64, out: [u64; 5], nx: bool, nv: bool) -> Self {
        Self { input, out, nx, nv }
    }
    const fn same(input: u64, want: u64, nv: bool) -> Self {
        Self::new(input, [want; 5], false, nv)
    }
}

struct FroundCaseS {
    inp: u64,
    wants: [u64; 6],
    nx: bool,
    nv: bool,
}

struct BinPairCase {
    a: u64,
    b: u64,
    single: bool,
    w0: u64,
    w1: u64,
    nv: bool,
}

impl BinPairCase {
    const fn new(a: u64, b: u64, single: bool, w0: u64, w1: u64, nv: bool) -> Self {
        Self {
            a,
            b,
            single,
            w0,
            w1,
            nv,
        }
    }
}

#[test]
fn riscv64_zfa_fround_and_froundnx_all_modes_edge_cases() {
    let (qnan_neg5, snan_neg1) = (0xfff8_0000_0000_0005u64, 0xfff0_0000_0000_0001u64);
    let p52 = ((1u64 << 52) as f64).to_bits();
    let p52_m1 = (((1u64 << 52) - 1) as f64).to_bits();
    let [n3, n2, n1, n0, p0, p1, p2, p3] =
        [-3.0f64, -2.0, -1.0, -0.0, 0.0, 1.0, 2.0, 3.0].map(f64::to_bits);
    let (inf, ninf, fmax) = (
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        f64::MAX.to_bits(),
    );
    let d_cases = [
        FroundCaseD::new((-2.75f64).to_bits(), [n3, n2, n3, n2, n3], true, false),
        FroundCaseD::new((-2.5f64).to_bits(), [n2, n2, n3, n2, n3], true, false),
        FroundCaseD::new(2.5f64.to_bits(), [p2, p2, p2, p3, p3], true, false),
        FroundCaseD::new((-0.5f64).to_bits(), [n0, n0, n1, n0, n1], true, false),
        FroundCaseD::new(0.5f64.to_bits(), [p0, p0, p0, p1, p1], true, false),
        FroundCaseD::same(n0, n0, false),
        FroundCaseD::same(p0, p0, false),
        FroundCaseD::same(n3, n3, false),
        FroundCaseD::new(0x8000_0000_0000_0001, [n0, n0, n1, n0, n0], true, false),
        FroundCaseD::new(
            0x432f_ffff_ffff_ffff,
            [p52, p52_m1, p52_m1, p52, p52],
            true,
            false,
        ),
        FroundCaseD::same(1e20f64.to_bits(), 1e20f64.to_bits(), false),
        FroundCaseD::same(fmax, fmax, false),
        FroundCaseD::same(inf, inf, false),
        FroundCaseD::same(ninf, ninf, false),
        FroundCaseD::same(qnan_neg5, CANON_QNAN_D, false),
        FroundCaseD::same(snan_neg1, CANON_QNAN_D, true),
    ];

    for (hot, exec_only) in [(false, false), (true, false), (true, true)] {
        let isa = load_rv64(hot, exec_only);
        let ram = isa.info().default_space;

        // Invalid rm = 5, 6 must be rejected for both fround and froundnx (.s and .d).
        for single in [false, true] {
            for nx in [false, true] {
                for bad_rm in [5u32, 6] {
                    let bytes = enc_fround(single, nx, bad_rm).to_le_bytes();
                    assert!(
                        isa.decode(Address::new(ram, CODE_ADDR), &bytes, isa.default_context())
                            .is_err(),
                        "invalid rm={bad_rm} must be rejected"
                    );
                }
            }
        }

        // All 5 static modes (with frm set to RDN to verify static rm overrides frm) + DYN.
        for nx in [false, true] {
            let static_code = pack_words(&[
                enc_fround(false, nx, 0),
                enc_fround(false, nx, 1),
                enc_fround(false, nx, 2),
                enc_fround(false, nx, 3),
                enc_fround(false, nx, 4),
            ]);
            for tc in &d_cases {
                let mut emu = new_emu(Arc::clone(&isa), &static_code);
                emu.cpu_mut().fp.rounding_mode = RoundingMode::TowardNegative;
                emu.set_reg("fa1", u128::from(tc.input)).expect("fa1");
                for (rm_idx, &want) in tc.out.iter().enumerate() {
                    emu.cpu_mut().fp.flags = FpFlags::empty();
                    assert_eq!(emu.run(1), EmuExit::StepLimit);
                    assert_eq!(
                        emu.get_reg("fa0").expect("fa0") as u64,
                        want,
                        "fround(nx={nx}) static rm={rm_idx} input={:#018x}",
                        tc.input
                    );
                    let mut wf = FpFlags::empty();
                    if tc.nv {
                        wf |= FpFlags::INVALID_OP;
                    }
                    if nx && tc.nx {
                        wf |= FpFlags::INEXACT;
                    }
                    assert_eq!(emu.cpu().fp.flags, wf);
                }
            }

            let dyn_code = pack_words(&[
                0x0020_5073,
                enc_fround(false, nx, 7),
                0x0020_d073,
                enc_fround(false, nx, 7),
                0x0021_5073,
                enc_fround(false, nx, 7),
                0x0021_d073,
                enc_fround(false, nx, 7),
                0x0022_5073,
                enc_fround(false, nx, 7),
            ]);
            for tc in [&d_cases[1], &d_cases[3]] {
                let mut emu = new_emu(Arc::clone(&isa), &dyn_code);
                emu.set_reg("fa1", u128::from(tc.input)).expect("fa1");
                for &want in &tc.out {
                    emu.cpu_mut().fp.flags = FpFlags::empty();
                    assert_eq!(emu.run(2), EmuExit::StepLimit);
                    assert_eq!(emu.get_reg("fa0").expect("fa0") as u64, want);
                    let wf = if nx {
                        FpFlags::INEXACT
                    } else {
                        FpFlags::empty()
                    };
                    assert_eq!(emu.cpu().fp.flags, wf);
                }
            }
        }

        // Single-precision fround.s / froundnx.s: NaN-boxing, NaN-unboxing, signed zero, large.
        let s_code = pack_words(&[
            enc_fround(true, false, 0),
            enc_fround(true, false, 1),
            enc_fround(true, false, 2),
            enc_fround(true, false, 3),
            enc_fround(true, false, 4),
            enc_fround(true, true, 7),
        ]);
        let (sn0, sn1) = (box_f32(-0.0), box_f32(-1.0));
        let s_cases = [
            FroundCaseS {
                inp: box_f32(-0.5),
                wants: [sn0, sn0, sn1, sn0, sn1, sn0],
                nx: true,
                nv: false,
            },
            FroundCaseS {
                inp: box_f32(1e20),
                wants: [box_f32(1e20); 6],
                nx: false,
                nv: false,
            },
            FroundCaseS {
                inp: u64::from(1.0f32.to_bits()),
                wants: [CANON_QNAN_S; 6],
                nx: false,
                nv: false,
            },
            FroundCaseS {
                inp: u64::from(0x7f80_0001u32),
                wants: [CANON_QNAN_S; 6],
                nx: false,
                nv: false,
            },
            FroundCaseS {
                inp: NANBOX_HI | 0xff80_0001,
                wants: [CANON_QNAN_S; 6],
                nx: false,
                nv: true,
            },
        ];
        for sc in &s_cases {
            let mut emu = new_emu(Arc::clone(&isa), &s_code);
            emu.set_reg("fa1", u128::from(sc.inp)).expect("fa1");
            for (idx, &want) in sc.wants.iter().enumerate() {
                emu.cpu_mut().fp.flags = FpFlags::empty();
                assert_eq!(emu.run(1), EmuExit::StepLimit);
                assert_eq!(emu.get_reg("fa0").expect("fa0") as u64, want);
                let mut wf = FpFlags::empty();
                if sc.nv {
                    wf |= FpFlags::INVALID_OP;
                }
                if idx == 5 && sc.nx {
                    wf |= FpFlags::INEXACT;
                }
                assert_eq!(emu.cpu().fp.flags, wf);
            }
        }
    }
}

#[test]
fn riscv64_zfa_fminm_fmaxm_and_fleq_fltq_spec_semantics() {
    let (qnan_d, snan_d) = (0xfff8_0000_0000_0007u64, 0xfff0_0000_0000_0001u64);
    let (qnan_s, snan_s) = (NANBOX_HI | 0xffc0_0007, NANBOX_HI | 0xff80_0001);
    let (nz, pz, d35, d1) = (
        (-0.0f64).to_bits(),
        0.0f64.to_bits(),
        3.5f64.to_bits(),
        1.0f64.to_bits(),
    );
    let (snz, spz, s1, s2) = (box_f32(-0.0), box_f32(0.0), box_f32(1.0), box_f32(2.0));
    let (ub1, ubs) = (u64::from(1.0f32.to_bits()), u64::from(0x7f80_0001u32));
    let mm_code = pack_words(&[0x2ac5_a553, 0x2ac5_b553, 0x28c5_a553, 0x28c5_b553]);
    let cmp_code = pack_words(&[
        0xa2c5_c553,
        0xa2c5_d553,
        0xa0c5_c553,
        0xa0c5_d553,
        0xa2c5_c053,
        0xa2c5_d053,
    ]);
    let mm_cases = [
        BinPairCase::new(nz, pz, false, nz, pz, false),
        BinPairCase::new(pz, nz, false, nz, pz, false),
        BinPairCase::new(qnan_d, d35, false, CANON_QNAN_D, CANON_QNAN_D, false),
        BinPairCase::new(d35, snan_d, false, CANON_QNAN_D, CANON_QNAN_D, true),
        BinPairCase::new(snz, spz, true, snz, spz, false),
        BinPairCase::new(ub1, s2, true, CANON_QNAN_S, CANON_QNAN_S, false),
        BinPairCase::new(qnan_s, s2, true, CANON_QNAN_S, CANON_QNAN_S, false),
        BinPairCase::new(s2, snan_s, true, CANON_QNAN_S, CANON_QNAN_S, true),
    ];
    let cmp_cases = [
        BinPairCase::new(nz, pz, false, 1, 0, false),
        BinPairCase::new(qnan_d, d1, false, 0, 0, false),
        BinPairCase::new(snan_d, d1, false, 0, 0, true),
        BinPairCase::new(ub1, s2, true, 0, 0, false),
        BinPairCase::new(ubs, s2, true, 0, 0, false),
        BinPairCase::new(s1, snan_s, true, 0, 0, true),
    ];

    for hot in [false, true] {
        let isa = load_rv64(hot, false);
        let ram = isa.info().default_space;
        for (code, cases, dst) in [
            (&mm_code, &mm_cases[..], "fa0"),
            (&cmp_code, &cmp_cases[..], "a0"),
        ] {
            for tc in cases {
                let mut emu = new_emu(Arc::clone(&isa), code);
                if tc.single {
                    emu.set_pc(Address::new(ram, CODE_ADDR + 8));
                }
                emu.set_reg("fa1", u128::from(tc.a)).expect("fa1");
                emu.set_reg("fa2", u128::from(tc.b)).expect("fa2");
                for want in [tc.w0, tc.w1] {
                    emu.cpu_mut().fp.flags = FpFlags::empty();
                    assert_eq!(emu.run(1), EmuExit::StepLimit);
                    assert_eq!(emu.get_reg(dst).expect(dst) as u64, want);
                    assert_eq!(emu.cpu().fp.flags.contains(FpFlags::INVALID_OP), tc.nv);
                }
            }
        }
        // rd == x0 on fleq.d / fltq.d: x0 stays 0, sNaN still sets NV, qNaN does not.
        for (inp, expect_nv) in [(qnan_d, false), (snan_d, true)] {
            let mut emu = new_emu(Arc::clone(&isa), &cmp_code);
            emu.set_pc(Address::new(ram, CODE_ADDR + 16));
            emu.set_reg("fa1", u128::from(inp)).expect("fa1");
            emu.set_reg("fa2", u128::from(d1)).expect("fa2");
            for _ in 0..2 {
                emu.cpu_mut().fp.flags = FpFlags::empty();
                assert_eq!(emu.run(1), EmuExit::StepLimit);
                assert_eq!(emu.get_reg("zero").expect("x0"), 0);
                assert_eq!(emu.cpu().fp.flags.contains(FpFlags::INVALID_OP), expect_nv);
            }
        }
    }
}

#[test]
fn riscv64_floor_ceil_trunc_rint_fma_zfa_and_rv64gc_fallback() {
    let fmadd_fa5 =
        (17u32 << 27) | (1 << 25) | (16 << 20) | (15 << 15) | (7 << 12) | (15 << 7) | 0x43;
    let zfa_code = pack_words(&[
        0x4245_25d3, // fround.d   fa1, fa0, rdn (floor)
        0x4245_3653, // fround.d   fa2, fa0, rup (ceil)
        0x4245_16d3, // fround.d   fa3, fa0, rtz (trunc)
        0x4255_7753, // froundnx.d fa4, fa0, dyn (rint)
        fmadd_fa5,   // fmadd.d    fa5, fa5, fa6, fa7, dyn (fma)
    ]);
    // RV64GC non-Zfa fallback (clang -march=rv64gc + glibc s_rint two52 pattern).
    let fb_code = pack_words(&[
        0x0005_3007,
        0x22a5_20d3,
        0xa200_9553,
        0x0205_0c63,
        0xc225_25d3,
        0xd225_a5d3,
        0x22a5_85d3,
        0xc225_35d3,
        0xd225_b653,
        0x22a6_0653,
        0xc225_15d3,
        0xd225_96d3,
        0x22a6_86d3,
        0x22a0_0153,
        0x0225_7753,
        0x0a27_7753,
        0x22a7_0753,
        fmadd_fa5,
    ]);
    let ep = 1.0f64 + f64::from_bits(0x3cb0_0000_0000_0000);
    let em = 1.0f64 - f64::from_bits(0x3cb0_0000_0000_0000);
    let neg_2m104 = (-f64::from_bits(0x3970_0000_0000_0000)).to_bits();
    let two52 = ((1u64 << 52) as f64).to_bits().to_le_bytes();

    for hot in [false, true] {
        let isa = load_rv64(hot, false);
        let ram = isa.info().default_space;
        for &y in &[-2.75f64, -0.5, -0.0, 2.5, 1e20, f64::NEG_INFINITY] {
            let mut emu_zfa = new_emu(Arc::clone(&isa), &zfa_code);
            let mut emu_fb = new_emu(Arc::clone(&isa), &fb_code);
            emu_fb
                .mmu_mut()
                .write_bytes_raw(Address::new(ram, DATA_ADDR), &two52, true)
                .expect("write two52");
            emu_fb.set_reg("a0", u128::from(DATA_ADDR)).expect("a0");

            for emu in [&mut emu_zfa, &mut emu_fb] {
                for r in ["fa0", "fa1", "fa2", "fa3", "fa4"] {
                    emu.set_reg(r, u128::from(y.to_bits())).expect(r);
                }
                emu.set_reg("fa5", u128::from(ep.to_bits())).expect("fa5");
                emu.set_reg("fa6", u128::from(em.to_bits())).expect("fa6");
                emu.set_reg("fa7", u128::from((-1.0f64).to_bits()))
                    .expect("fa7");
            }
            assert_eq!(emu_zfa.run(5), EmuExit::StepLimit);
            let fb_steps = if y.abs() < ((1u64 << 52) as f64) {
                18
            } else {
                5
            };
            assert_eq!(emu_fb.run(fb_steps), EmuExit::StepLimit);

            for (reg, want) in [
                ("fa1", y.floor().to_bits()),
                ("fa2", y.ceil().to_bits()),
                ("fa3", y.trunc().to_bits()),
                ("fa4", y.round_ties_even().to_bits()),
                ("fa5", neg_2m104),
            ] {
                let got_zfa = emu_zfa.get_reg(reg).expect(reg) as u64;
                let got_fb = emu_fb.get_reg(reg).expect(reg) as u64;
                assert_eq!(got_zfa, want, "Zfa mismatch on {reg} for y={y}");
                assert_eq!(got_fb, want, "RV64GC fallback mismatch on {reg} for y={y}");
            }
        }
    }
}
