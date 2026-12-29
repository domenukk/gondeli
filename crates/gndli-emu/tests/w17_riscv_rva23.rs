// SPDX-License-Identifier: MIT OR Apache-2.0
//! Integration tests for RISC-V RVA23U64 scalar (`Zba`, `Zbb`, `Zbs`, `Zicond`, `Zcb`, `Zfa`,
//! `Zicboz`, hints) and vector (`RVV 1.0`, `VLEN = 128`, `Zvbb`) decoding and execution across
//! both `enable_hot_isa = false` and `enable_hot_isa = true`.

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use gndli_core::Address;
use gndli_emu::{EmuExit, Emulator, PagePerm};
use gndli_sleigh::{CompiledIsa, LanguageRegistry, RegistryLoadOptions};

const CODE_ADDR: u64 = 0x10_000;
const DATA_ADDR: u64 = 0x20_000;
const PAGE_BYTES: u64 = 0x1_000;

fn load_rv64(hot: bool) -> Arc<CompiledIsa> {
    static REF_ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    static HOT_ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    let slot = if hot { &HOT_ISA } else { &REF_ISA };
    Arc::clone(slot.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
        let mut reg = LanguageRegistry::new();
        assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
        let opts = if hot {
            RegistryLoadOptions::with_hot_isa()
        } else {
            RegistryLoadOptions::default()
        };
        let isa = reg
            .load_language_with_options("RISCV:LE:64:default", Some("gcc"), opts)
            .expect("load riscv64");
        Arc::new(isa)
    }))
}

fn new_emu(isa: Arc<CompiledIsa>, code: &[u8]) -> Emulator {
    let ram = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(isa);
    emu.mmu_mut()
        .map_range(
            Address::new(ram, CODE_ADDR),
            PAGE_BYTES,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .map_range(
            Address::new(ram, DATA_ADDR),
            PAGE_BYTES,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map data");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, CODE_ADDR), code, true)
        .expect("write code");
    emu.set_pc(Address::new(ram, CODE_ADDR));
    emu
}

fn pack_words(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn pack_halves(halves: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(halves.len() * 2);
    for &h in halves {
        out.extend_from_slice(&h.to_le_bytes());
    }
    out
}

fn run_one_word(hot: bool, word: u32, a1: u64, a2: u64) -> u64 {
    let code = pack_words(&[word]);
    let mut emu = new_emu(load_rv64(hot), &code);
    emu.set_reg("a1", u128::from(a1)).expect("a1");
    emu.set_reg("a2", u128::from(a2)).expect("a2");
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    emu.get_reg("a0").expect("a0") as u64
}

#[test]
fn zba_all_instructions_hot_and_ref() {
    let ref_isa = load_rv64(false);
    let hot_isa = load_rv64(true);
    assert!(!ref_isa.hot_isa_enabled());
    assert!(hot_isa.hot_isa_enabled());

    for hot in [false, true] {
        // add.uw a0, a1, a2 (0x08c5853b)
        assert_eq!(
            run_one_word(hot, 0x08c5_853b, 0xffff_ffff_0000_0005, 10),
            15
        );
        // sh1add a0, a1, a2 (0x20c5a533)
        assert_eq!(run_one_word(hot, 0x20c5_a533, 7, 100), 114);
        // sh2add a0, a1, a2 (0x20c5c533)
        assert_eq!(run_one_word(hot, 0x20c5_c533, 7, 100), 128);
        // sh3add a0, a1, a2 (0x20c5e533)
        assert_eq!(run_one_word(hot, 0x20c5_e533, 0x0e, 0x1000), 0x1070);
        // sh1add.uw / sh2add.uw / sh3add.uw
        assert_eq!(run_one_word(hot, 0x20c5_a53b, 0xdead_beef_0000_0003, 1), 7);
        assert_eq!(run_one_word(hot, 0x20c5_c53b, 0xdead_beef_0000_0003, 1), 13);
        assert_eq!(run_one_word(hot, 0x20c5_e53b, 0xdead_beef_0000_0003, 1), 25);
        // slli.uw a0, a1, 5 (0x0855951b)
        assert_eq!(
            run_one_word(hot, 0x0855_951b, 0xffff_ffff_0000_0003, 0),
            0x60
        );
        // slli.uw a0, a1, 36 (bit 25 set: 0x0a45951b)
        assert_eq!(
            run_one_word(hot, 0x0a45_951b, 0xffff_ffff_0000_0005, 0),
            5u64 << 36
        );
    }

    // Exact reproduction of ld-linux-riscv64-lp64d.so.1 `sh3add a5, a5, s6` (0x2167e7b3).
    for hot in [false, true] {
        let code = pack_words(&[0x2167_e7b3]);
        let mut emu = new_emu(load_rv64(hot), &code);
        emu.set_reg("a5", 0x0e).expect("a5");
        emu.set_reg("s6", 0x40_0000).expect("s6");
        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("a5").expect("a5"), 0x40_0070);
    }
}

#[test]
fn zbb_zbs_zicond_and_hints() {
    for hot in [false, true] {
        assert_eq!(run_one_word(hot, 0x40c5_f533, 0xf0, 0x3c), 0xc0); // andn
        assert_eq!(run_one_word(hot, 0x40c5_e533, 0x0f, 0xff), !0xf0u64); // orn
        assert_eq!(run_one_word(hot, 0x40c5_c533, 0xaa, 0x55), !0xffu64); // xnor
        assert_eq!(run_one_word(hot, 0x6005_9513, 0, 0), 64); // clz(0)
        assert_eq!(run_one_word(hot, 0x6005_9513, 1u64 << 60, 0), 3); // clz
        assert_eq!(run_one_word(hot, 0x6005_951b, 0xffff_ffff_0000_0000, 0), 32); // clzw(0)
        assert_eq!(run_one_word(hot, 0x6005_951b, 0x0010_0000, 0), 11); // clzw
        assert_eq!(run_one_word(hot, 0x6015_9513, 0, 0), 64); // ctz(0)
        assert_eq!(run_one_word(hot, 0x6015_9513, 0x80, 0), 7); // ctz
        assert_eq!(run_one_word(hot, 0x6015_951b, 0xffff_ffff_0000_0000, 0), 32); // ctzw(0)
        assert_eq!(run_one_word(hot, 0x6015_951b, 0x0000_0010, 0), 4); // ctzw
        assert_eq!(run_one_word(hot, 0x6025_9513, 0xf0f0_0000_0000_0003, 0), 10); // cpop
        assert_eq!(run_one_word(hot, 0x6025_951b, 0xffff_ffff_0000_0007, 0), 3); // cpopw
        assert_eq!(run_one_word(hot, 0x0ac5_e533, (-5i64) as u64, 3), 3); // max
        assert_eq!(
            run_one_word(hot, 0x0ac5_f533, (-5i64) as u64, 3),
            (-5i64) as u64
        ); // maxu
        assert_eq!(
            run_one_word(hot, 0x0ac5_c533, (-5i64) as u64, 3),
            (-5i64) as u64
        ); // min
        assert_eq!(run_one_word(hot, 0x0ac5_d533, (-5i64) as u64, 3), 3); // minu
        assert_eq!(
            run_one_word(hot, 0x6045_9513, 0x80, 0),
            0xffff_ffff_ffff_ff80
        ); // sext.b
        assert_eq!(
            run_one_word(hot, 0x6055_9513, 0x8001, 0),
            0xffff_ffff_ffff_8001
        ); // sext.h
        assert_eq!(
            run_one_word(hot, 0x0805_c53b, 0xffff_ffff_ffff_1234, 0),
            0x1234
        ); // zext.h
        assert_eq!(run_one_word(hot, 0x60c5_9533, 0x8000_0000_0000_0001, 1), 3); // rol
        assert_eq!(run_one_word(hot, 0x60c5_9533, 0x1234_5678, 0), 0x1234_5678); // rol 0
        assert_eq!(
            run_one_word(hot, 0x60c5_d533, 0x01, 1),
            0x8000_0000_0000_0000
        ); // ror
        assert_eq!(
            run_one_word(hot, 0x60c5_953b, 0x0000_0001, 31),
            0xffff_ffff_8000_0000
        ); // rolw
        assert_eq!(
            run_one_word(hot, 0x60c5_d53b, 0x0000_0001, 1),
            0xffff_ffff_8000_0000
        ); // rorw
        assert_eq!(run_one_word(hot, 0x6055_d513, 0x20, 5), 1); // rori 5
        assert_eq!(
            run_one_word(hot, 0x6055_d51b, 0x10, 5),
            0xffff_ffff_8000_0000
        ); // roriw 5
        assert_eq!(
            run_one_word(hot, 0x2875_d513, 0x0001_0080_ff00_7f00, 0),
            0x00ff_00ff_ff00_ff00
        ); // orc.b
        assert_eq!(
            run_one_word(hot, 0x6b85_d513, 0x0123_4567_89ab_cdef, 0),
            0xefcd_ab89_6745_2301
        ); // rev8
        assert_eq!(run_one_word(hot, 0x48c5_9533, 0xff, 3), 0xf7); // bclr
        assert_eq!(run_one_word(hot, 0x4855_9513, 0xff, 0), 0xdf); // bclri 5
        assert_eq!(run_one_word(hot, 0x48c5_d533, 0x20, 5), 1); // bext
        assert_eq!(run_one_word(hot, 0x4855_d513, 0x20, 0), 1); // bexti 5
        assert_eq!(run_one_word(hot, 0x68c5_9533, 0x0f, 3), 0x07); // binv
        assert_eq!(run_one_word(hot, 0x6855_9513, 0x00, 0), 0x20); // binvi 5
        assert_eq!(run_one_word(hot, 0x28c5_9533, 0x00, 6), 0x40); // bset
        assert_eq!(run_one_word(hot, 0x2855_9513, 0x00, 0), 0x20); // bseti 5
        assert_eq!(run_one_word(hot, 0x0ec5_d533, 0x1234, 0), 0); // czero.eqz (rs2==0)
        assert_eq!(run_one_word(hot, 0x0ec5_d533, 0x1234, 7), 0x1234); // czero.eqz (rs2!=0)
        assert_eq!(run_one_word(hot, 0x0ec5_f533, 0x1234, 0), 0x1234); // czero.nez (rs2==0)
        assert_eq!(run_one_word(hot, 0x0ec5_f533, 0x1234, 7), 0); // czero.nez (rs2!=0)
        // mop.r.0 / mop.rr.7 write 0 to rd.
        assert_eq!(run_one_word(hot, 0x81c5_c573, 0x99, 0), 0);
        assert_eq!(run_one_word(hot, 0xcec5_c573, 0x99, 0x88), 0);
    }

    // cbo.zero zeroes the entire 64-byte aligned cache line, leaving neighbors untouched.
    let code = pack_words(&[
        0x0045_a00f, // cbo.zero (a1)
        0x0015_a00f, // cbo.clean (a1)
        0x0025_a00f, // cbo.flush (a1)
        0x0005_a00f, // cbo.inval (a1)
        0x0205_e013, // prefetch.i 0x20(a1)
        0x0100_000f, // pause
        0x0020_0033, // ntl.p1
    ]);
    let isa = load_rv64(false);
    let ram = isa.info().default_space;
    let mut emu = new_emu(isa, &code);
    let fill = [0xa5u8; 128];
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, DATA_ADDR), &fill, true)
        .expect("fill");
    emu.set_reg("a1", u128::from(DATA_ADDR + 64 + 17))
        .expect("a1");
    assert_eq!(emu.run(7), EmuExit::StepLimit);
    let mut after = [0u8; 128];
    emu.mmu_mut()
        .read_bytes(Address::new(ram, DATA_ADDR), &mut after)
        .expect("read");
    assert!(after[..64].iter().all(|&b| b == 0xa5));
    assert!(after[64..128].iter().all(|&b| b == 0x00));
}

#[test]
fn zcb_and_zfa_instructions() {
    let isa = load_rv64(false);
    let zcb_code = pack_halves(&[
        0x89c8, // c.sb a0, 1(a1)
        0x81c8, // c.lbu a0, 1(a1)
        0x8da8, // c.sh a0, 2(a1)
        0x85a8, // c.lhu a0, 2(a1)
        0x85e8, // c.lh a0, 2(a1)
        0x9d61, // c.zext.b a0
        0x9d65, // c.sext.b a0
        0x9d69, // c.zext.h a0
        0x9d6d, // c.sext.h a0
        0x9d71, // c.zext.w a0
        0x9d75, // c.not a0
        0x9d4d, // c.mul a0, a1
        0x6081, // c.mop.1
    ]);
    let mut emu = new_emu(Arc::clone(&isa), &zcb_code);
    emu.set_reg("a1", u128::from(DATA_ADDR)).expect("a1");
    emu.set_reg("a0", 0xdead_beef_0000_80fe).expect("a0");
    assert_eq!(emu.run(2), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("c.lbu"), 0xfe);
    emu.set_reg("a0", 0x80ff).expect("a0");
    assert_eq!(emu.run(2), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("c.lhu"), 0x80ff);
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(
        emu.get_reg("a0").expect("c.lh") as u64,
        0xffff_ffff_ffff_80ff
    );
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("c.zext.b"), 0xff);
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("c.sext.b") as u64, u64::MAX);
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("c.zext.h"), 0xffff);
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("c.sext.h") as u64, u64::MAX);
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("c.zext.w") as u64, 0xffff_ffff);
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(
        emu.get_reg("a0").expect("c.not") as u64,
        0xffff_ffff_0000_0000
    );
    emu.set_reg("a0", 6).expect("a0");
    emu.set_reg("a1", 7).expect("a1");
    assert_eq!(emu.run(2), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("c.mul + c.mop.1"), 42);

    // Zfa: fli.s / fli.d / fminm.d / fmaxm.d / fround.d / fleq.d / fltq.d
    let zfa_code = pack_words(&[
        0xf018_0553, // fli.s fa0, 1.0
        0xf218_0553, // fli.d fa0, 1.0
        0x2ac5_a553, // fminm.d fa0, fa1, fa2
        0x2ac5_b553, // fmaxm.d fa0, fa1, fa2
        0x4245_9553, // fround.d fa0, fa1, rtz
        0x4255_a553, // froundnx.d fa0, fa1, rdn
        0xa2c5_c553, // fleq.d a0, fa1, fa2
        0xa2c5_d553, // fltq.d a0, fa1, fa2
    ]);
    let mut femu = new_emu(isa, &zfa_code);
    assert_eq!(femu.run(1), EmuExit::StepLimit);
    assert_eq!(
        femu.get_reg("fa0").expect("fa0") as u64,
        0xffff_ffff_0000_0000 | u64::from(1.0f32.to_bits())
    );
    assert_eq!(femu.run(1), EmuExit::StepLimit);
    assert_eq!(femu.get_reg("fa0").expect("fa0") as u64, 1.0f64.to_bits());
    // fminm.d(+0.0, -0.0) = -0.0; fmaxm.d(+0.0, -0.0) = +0.0
    femu.set_reg("fa1", u128::from(0.0f64.to_bits()))
        .expect("fa1");
    femu.set_reg("fa2", u128::from((-0.0f64).to_bits()))
        .expect("fa2");
    assert_eq!(femu.run(1), EmuExit::StepLimit);
    assert_eq!(
        femu.get_reg("fa0").expect("minm") as u64,
        (-0.0f64).to_bits()
    );
    assert_eq!(femu.run(1), EmuExit::StepLimit);
    assert_eq!(femu.get_reg("fa0").expect("maxm") as u64, 0.0f64.to_bits());
    // fround.d(-2.7, rtz) = -2.0; froundnx.d(-2.7, rdn) = -3.0
    femu.set_reg("fa1", u128::from((-2.7f64).to_bits()))
        .expect("fa1");
    assert_eq!(femu.run(1), EmuExit::StepLimit);
    assert_eq!(
        femu.get_reg("fa0").expect("rtz") as u64,
        (-2.0f64).to_bits()
    );
    assert_eq!(femu.run(1), EmuExit::StepLimit);
    assert_eq!(
        femu.get_reg("fa0").expect("rdn") as u64,
        (-3.0f64).to_bits()
    );
    // fleq.d / fltq.d with equal values
    femu.set_reg("fa1", u128::from(3.5f64.to_bits()))
        .expect("fa1");
    femu.set_reg("fa2", u128::from(3.5f64.to_bits()))
        .expect("fa2");
    assert_eq!(femu.run(1), EmuExit::StepLimit);
    assert_eq!(femu.get_reg("a0").expect("fleq"), 1);
    assert_eq!(femu.run(1), EmuExit::StepLimit);
    assert_eq!(femu.get_reg("a0").expect("fltq"), 0);
}

#[test]
fn rvv_vset_mem_vle8ff_strlen_and_whole_reg() {
    let isa = load_rv64(false);
    let ram = isa.info().default_space;

    // 1. vsetivli + vmv.v.i + vse8.v + csrr vlenb + vl1r.v + vs1r.v
    // vsetivli a0, 16, e8, m1, ta, ma  -> 0xc4087557 (zimm=0x040? wait: 0xc0007557 | (0x0c0<<20) | (16<<15))
    // Encode cleanly via helpers.
    let vsetivli = 0xc000_7057u32 | (10 << 7) | (16 << 15) | (0x0c0 << 20);
    let vmv_vi_v1_5 = 0x5e00_3057u32 | (1 << 7) | (5 << 15);
    let vse8_v1_a1 = 0x0200_0027u32 | (1 << 7) | (11 << 15);
    let csrr_a2_vlenb = 0xc220_2073u32 | (12 << 7);
    let vl1r_v2_a1 = 0x0280_0007u32 | (2 << 7) | (11 << 15);
    let vs1r_v2_a3 = 0x0280_0027u32 | (2 << 7) | (13 << 15);
    let code = pack_words(&[
        vsetivli,
        vmv_vi_v1_5,
        vse8_v1_a1,
        csrr_a2_vlenb,
        vl1r_v2_a1,
        vs1r_v2_a3,
    ]);
    let mut emu = new_emu(Arc::clone(&isa), &code);
    emu.set_reg("a1", u128::from(DATA_ADDR)).expect("a1");
    emu.set_reg("a3", u128::from(DATA_ADDR + 0x40)).expect("a3");
    assert_eq!(emu.run(6), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("a0").expect("vl"), 16);
    assert_eq!(emu.get_reg("a2").expect("vlenb"), 16);
    let mut buf = [0u8; 16];
    emu.mmu_mut()
        .read_bytes(Address::new(ram, DATA_ADDR + 0x40), &mut buf)
        .expect("read");
    assert_eq!(buf, [5u8; 16]);

    // 2. Vectorized strlen crossing page boundary via vle8ff.v + vmseq.vi + vfirst.m + csrr vl.
    // Place "hello" 5 bytes before the unmapped page edge (DATA_ADDR + PAGE_BYTES - 5) with no NUL
    // on page 1? Wait: put "hi\0" 5 bytes before page edge so first 5 bytes are readable, next 11
    // are unmapped -> vle8ff.v must clamp vl = 5 and vfirst.m finds index 2!
    let vsetvli_max_e8m1 = 0x0000_7057u32 | (10 << 7) | (0x0c0 << 20); // rs1=x0, rd=a0
    let vle8ff_v1_a1 = 0x0300_0007u32 | (1 << 7) | (11 << 15);
    let csrr_a2_vl = 0xc200_2073u32 | (12 << 7);
    let vmseq_vi_v0_v1_0 = 0x6200_3057u32 | (1 << 20);
    let vfirst_a3_v0 = 0x4208_a057u32 | (13 << 7);
    let strlen_code = pack_words(&[
        vsetvli_max_e8m1,
        vle8ff_v1_a1,
        csrr_a2_vl,
        vmseq_vi_v0_v1_0,
        vfirst_a3_v0,
    ]);
    let mut semu = new_emu(Arc::clone(&isa), &strlen_code);
    let tail_ptr = DATA_ADDR + PAGE_BYTES - 5;
    semu.mmu_mut()
        .write_bytes_raw(Address::new(ram, tail_ptr), b"hi\0XY", true)
        .expect("write str");
    semu.set_reg("a1", u128::from(tail_ptr)).expect("a1");
    assert_eq!(semu.run(5), EmuExit::StepLimit);
    assert_eq!(semu.get_reg("a0").expect("initial vl"), 16);
    assert_eq!(semu.get_reg("a2").expect("clamped vl"), 5);
    assert_eq!(semu.get_reg("a3").expect("vfirst"), 2);

    // 3. vle8ff.v at element 0 on unmapped memory must fault normally.
    let mut femu = new_emu(Arc::clone(&isa), &strlen_code);
    femu.set_reg("a1", u128::from(DATA_ADDR + PAGE_BYTES))
        .expect("a1");
    assert_eq!(femu.run(1), EmuExit::StepLimit);
    assert!(matches!(femu.run(1), EmuExit::MemFault { .. }));

    // 4. Snapshot roundtrip preserves RvvState.
    let snap = semu.snapshot();
    let mut remu = new_emu(Arc::clone(&isa), &strlen_code);
    remu.restore(&snap);
    assert_eq!(remu.cpu().rvv, semu.cpu().rvv);

    // 5. LMUL=2, masking (vm=0), Zvbb (vrev8, vclz, vctz, vcpop, vandn, vror.vi), and vsetvli vill.
    let vsetivli_e32m2 = 0xc000_7057u32 | (10 << 7) | (8 << 15) | (0x0d1 << 20); // e32, m2, ta, ma
    let vrev8_v2_v2 = 0x4a24_a157u32; // vrev8.v v2, v2
    let vclz_v4_v2 = 0x4a26_2257u32; // vclz.v v4, v2
    let vctz_v6_v2 = 0x4a26_a357u32; // vctz.v v6, v2
    let vcpop_v8_v2 = 0x4a27_2457u32; // vcpop.v v8, v2
    let vandn_v10_v4_v6 = 0x0643_0557u32; // vandn.vv v10, v4, v6
    let vadd_vi_v10_masked = 0x00a0_b557u32; // vadd.vi v10, v10, 1, v0.t (vm=0)
    let vsetvli_keep_e8mf2 = 0x0000_7057u32 | (0x0c7 << 20); // rd=x0, rs1=x0, e8, mf2 -> VLMAX unchanged (8)
    let vsetvli_vill = 0x0000_7057u32 | (10 << 7) | (0x0c4 << 20); // reserved lmul=4 -> vill
    let zvbb_code = pack_words(&[
        vsetivli_e32m2,
        vrev8_v2_v2,
        vclz_v4_v2,
        vctz_v6_v2,
        vcpop_v8_v2,
        vandn_v10_v4_v6,
        vadd_vi_v10_masked,
        vsetvli_keep_e8mf2,
        vsetvli_vill,
    ]);
    let mut zemu = new_emu(isa, &zvbb_code);
    // Write 0x1234_5678 into lane 0 (v2[0..4]) and 0x0000_0080 into lane 4 (v3[0..4]).
    zemu.cpu_mut().rvv.v[2][0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    zemu.cpu_mut().rvv.v[3][0..4].copy_from_slice(&0x0000_0080u32.to_le_bytes());
    zemu.cpu_mut().rvv.v[0][0] = 0b0000_0001; // enable only lane 0 for masked vadd.vi
    assert_eq!(zemu.run(7), EmuExit::StepLimit);
    assert_eq!(zemu.get_reg("a0").expect("vl"), 8);
    assert_eq!(
        u32::from_le_bytes(zemu.cpu().rvv.v[2][0..4].try_into().expect("4b")),
        0x7856_3412
    );
    assert_eq!(
        u32::from_le_bytes(zemu.cpu().rvv.v[3][0..4].try_into().expect("4b")),
        0x8000_0000
    );
    assert_eq!(
        u32::from_le_bytes(zemu.cpu().rvv.v[4][0..4].try_into().expect("4b")),
        1
    ); // clz(0x78563412)
    assert_eq!(
        u32::from_le_bytes(zemu.cpu().rvv.v[6][0..4].try_into().expect("4b")),
        1
    ); // ctz(0x78563412)
    assert_eq!(
        u32::from_le_bytes(zemu.cpu().rvv.v[8][0..4].try_into().expect("4b")),
        0x7856_3412u32.count_ones()
    );
    assert_eq!(
        u32::from_le_bytes(zemu.cpu().rvv.v[10][0..4].try_into().expect("4b")),
        1
    ); // (1 & !1) + 1 = 1 (lane 0 active)
    assert_eq!(
        u32::from_le_bytes(zemu.cpu().rvv.v[11][0..4].try_into().expect("4b")),
        0
    ); // lane 4 masked off (clz(0x80000000)=0 & !31 = 0, unchanged)
    // Preserve VL across equal VLMAX (e32m2 -> e8mf2, both VLMAX=8).
    assert_eq!(zemu.run(1), EmuExit::StepLimit);
    assert_eq!(zemu.cpu().rvv.vl, 8);
    assert_eq!(zemu.cpu().rvv.vtype >> 63, 0);
    // Reserved LMUL=4 sets vill=1, vl=0.
    assert_eq!(zemu.run(1), EmuExit::StepLimit);
    assert_eq!(zemu.cpu().rvv.vl, 0);
    assert_eq!(zemu.cpu().rvv.vtype >> 63, 1);
    assert_eq!(zemu.get_reg("a0").expect("vill rd"), 0);
}
