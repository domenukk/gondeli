// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exhaustive differential tests for Wave 20 native `f32`/`f64` fast paths (bit-exact IEEE-754
//! results, sticky `FpFlags`, NaN payloads, signed zeros, rounding modes, FTZ/DAZ/DN) and
//! zero-copy / LMUL-staged RVV 1.0 execution (aliasing, wrap-around overlap, fault atomicity).

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use gndli_core::{Address, Varnode};
use gndli_emu::{
    DefaultUserOpHandler, EmuExit, Emulator, FidelityTracker, FpConfig, FpFlags, PagePerm,
    RVV_VLENB, RoundingMode, SoftMmu, UserOpContext, UserOpHandler, Value, eval_float_op,
};
use gndli_sleigh::{
    CompiledIsa, ExecutionFidelity, LanguageRegistry, PcodeOp, RegisterDef, RegisterMap,
    RegistryLoadOptions, UserOpId,
};
use rustc_apfloat::ieee::{Double, DoubleS, IeeeFloat, Semantics, Single, SingleS};
use rustc_apfloat::{Float, FloatConvert, Round, Status};

macro_rules! hex_slice {
    ($($x:expr),* $(,)?) => { &[$($x),*] };
}

const CODE_ADDR: u64 = 0x10_000;
const DATA_ADDR: u64 = 0x20_000;
const PAGE_BYTES: u64 = 0x1_000;
const NANBOX_HI: u64 = 0xffff_ffff_0000_0000;
const ALL_MODES: [RoundingMode; 5] = [
    RoundingMode::NearestTiesToEven,
    RoundingMode::TowardZero,
    RoundingMode::TowardNegative,
    RoundingMode::TowardPositive,
    RoundingMode::NearestTiesToAway,
];

/// Edge `f32` bit patterns: `±0.0`, min/max subnormals, `±MIN_POSITIVE`, `+1 ULP`, residual
/// threshold (`exp=27..29`), `±0.25`, `±(0.5-1ULP)`, `±0.5`, tininess factor `1-2^-24`, `±1.0`,
/// `±1.5`, `±2.5`, `±3.0`, `2^23 ± 0.5`, `i32`/`u32` limits, `±MAX`, `±inf`, `qNaN`/`sNaN`.
const F32_CORPUS: &[u32] = hex_slice! {
    0x0000_0000, 0x8000_0000, 0x0000_0001, 0x8000_0001, 0x007f_ffff, 0x807f_ffff,
    0x0080_0000, 0x8080_0000, 0x0080_0001, 0x0100_0000, 0x0d80_0001, 0x0e00_0001,
    0x0ed5_5555, 0x3e80_0000, 0xbe80_0000, 0x3eff_ffff, 0xbeff_ffff, 0x3f00_0000,
    0xbf00_0000, 0x3f7f_ffff, 0x3f80_0000, 0xbf80_0000, 0x3f80_0001, 0x3fc0_0000,
    0xbfc0_0000, 0x4000_0000, 0x4020_0000, 0xc020_0000, 0x4040_0000, 0xc040_0000,
    0x4080_0000, 0x4110_0000, 0x4b00_0000, 0x4aff_ffff, 0xcaff_ffff, 0xcf00_0000,
    0x4f00_0000, 0x4f80_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x7f7f_fffe, 0x7f80_0000,
    0xff80_0000, 0x7fc0_0000, 0x7fc1_2345, 0xffc5_4321, 0x7f80_0001, 0xff80_0042,
};

/// Edge `f64` bit patterns matching [`F32_CORPUS`] plus `i64`/`u64` boundaries and `exp=55..57`.
const F64_CORPUS: &[u64] = hex_slice! {
    0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x0000_0000_0000_0001, 0x8000_0000_0000_0001,
    0x000f_ffff_ffff_ffff, 0x800f_ffff_ffff_ffff, 0x0010_0000_0000_0000, 0x8010_0000_0000_0000,
    0x0010_0000_0000_0001, 0x0020_0000_0000_0000, 0x0370_0000_0000_0001, 0x0380_0000_0000_0001,
    0x0395_5555_5555_5555, 0x3fd0_0000_0000_0000, 0xbfd0_0000_0000_0000, 0x3fdf_ffff_ffff_ffff,
    0xbfdf_ffff_ffff_ffff, 0x3fe0_0000_0000_0000, 0xbfe0_0000_0000_0000, 0x3fef_ffff_ffff_ffff,
    0x3ff0_0000_0000_0000, 0xbff0_0000_0000_0000, 0x3ff0_0000_0000_0001, 0x3ff8_0000_0000_0000,
    0xbff8_0000_0000_0000, 0x4000_0000_0000_0000, 0x4004_0000_0000_0000, 0xc004_0000_0000_0000,
    0x4008_0000_0000_0000, 0xc008_0000_0000_0000, 0x4010_0000_0000_0000, 0x4022_0000_0000_0000,
    0x432f_ffff_ffff_ffff, 0xc32f_ffff_ffff_ffff, 0xc1e0_0000_0000_0000, 0x41df_ffff_ffc0_0000,
    0x41ef_ffff_ffe0_0000, 0xc3e0_0000_0000_0000, 0x43df_ffff_ffff_ffff, 0x43e0_0000_0000_0000,
    0x43ef_ffff_ffff_ffff, 0x43f0_0000_0000_0000, 0x7fef_ffff_ffff_ffff, 0xffef_ffff_ffff_ffff,
    0x7fef_ffff_ffff_fffe, 0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000, 0x7ff8_0000_0000_0000,
    0x7ff8_1234_5678_9abc, 0xfff8_cafe_babe_0001, 0x7ff0_0000_0000_0001, 0xfff0_0000_0000_0042,
};

fn load_isa(id: &str, cspec: Option<&str>) -> Arc<CompiledIsa> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
    let mut reg = LanguageRegistry::new();
    assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
    Arc::new(
        reg.load_language_with_options(id, cspec, RegistryLoadOptions::with_hot_isa())
            .expect("load isa"),
    )
}

fn isa_a64() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("AARCH64:LE:64:v8A", Some("default"))))
}

fn isa_rv64() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("RISCV:LE:64:default", Some("gcc"))))
}

fn isa_x64() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("x86:LE:64:default", Some("gcc"))))
}

fn new_emu(isa: Arc<CompiledIsa>, code: &[u8]) -> Emulator {
    let ram = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(isa);
    let mmu = emu.mmu_mut();
    for (addr, perm) in [
        (CODE_ADDR, PagePerm::RWX | PagePerm::INIT),
        (DATA_ADDR, PagePerm::RW | PagePerm::INIT),
    ] {
        mmu.map_range(Address::new(ram, addr), PAGE_BYTES, perm)
            .expect("map");
    }
    mmu.write_bytes_raw(Address::new(ram, CODE_ADDR), code, true)
        .expect("write code");
    emu.set_pc(Address::new(ram, CODE_ADDR));
    emu
}

fn run_one(isa: &Arc<CompiledIsa>, code: &[u8], regs: &[(&str, u128)], init: FpFlags) -> Emulator {
    let mut emu = new_emu(Arc::clone(isa), code);
    for &(r, v) in regs {
        emu.set_reg(r, v).expect(r);
    }
    emu.cpu_mut().fp.flags = init;
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    emu
}

fn pack_words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

const fn mk_cfg(rm: RoundingMode, ftz: bool, daz: bool, dn: bool, flags: FpFlags) -> FpConfig {
    FpConfig {
        rounding_mode: rm,
        ftz,
        daz,
        default_nan: dn,
        strict_softfloat: true,
        flags,
    }
}

const fn to_ap_round(rm: RoundingMode) -> Round {
    match rm {
        RoundingMode::NearestTiesToEven => Round::NearestTiesToEven,
        RoundingMode::TowardZero => Round::TowardZero,
        RoundingMode::TowardNegative => Round::TowardNegative,
        RoundingMode::TowardPositive => Round::TowardPositive,
        RoundingMode::NearestTiesToAway => Round::NearestTiesToAway,
    }
}

fn status_to_flags(st: Status) -> FpFlags {
    let mut f = FpFlags::empty();
    for (s, fl) in [
        (Status::INVALID_OP, FpFlags::INVALID_OP),
        (Status::DIV_BY_ZERO, FpFlags::DIV_BY_ZERO),
        (Status::OVERFLOW, FpFlags::OVERFLOW),
        (Status::UNDERFLOW, FpFlags::UNDERFLOW),
        (Status::INEXACT, FpFlags::INEXACT),
    ] {
        if st.contains(s) {
            f |= fl;
        }
    }
    f
}

fn signed_zero<S: Semantics>(neg: bool) -> IeeeFloat<S> {
    if neg {
        -IeeeFloat::<S>::ZERO
    } else {
        IeeeFloat::<S>::ZERO
    }
}

fn ap_daz<S: Semantics>(v: IeeeFloat<S>, cfg: &mut FpConfig) -> IeeeFloat<S> {
    if v.is_denormal() {
        cfg.flags |= FpFlags::DENORMAL;
        if cfg.daz {
            return signed_zero(v.is_negative());
        }
    }
    v
}

fn ap_post<S: Semantics>(v: IeeeFloat<S>, cfg: &mut FpConfig) -> IeeeFloat<S> {
    if v.is_nan() && cfg.default_nan {
        return IeeeFloat::<S>::qnan(None);
    }
    if v.is_denormal() && cfg.ftz {
        cfg.flags |= FpFlags::UNDERFLOW | FpFlags::INEXACT;
        return signed_zero(v.is_negative());
    }
    v
}

fn check_bin_and_cmp_corpus<S: Semantics>(bits: &[u64], width: u8) {
    let bin_ops = [
        PcodeOp::FloatAdd,
        PcodeOp::FloatSub,
        PcodeOp::FloatMult,
        PcodeOp::FloatDiv,
    ];
    let cmp_ops = [
        PcodeOp::FloatEqual,
        PcodeOp::FloatNotEqual,
        PcodeOp::FloatLess,
        PcodeOp::FloatLessEqual,
    ];
    for &(ftz, daz, dn) in &[
        (false, false, false),
        (true, true, false),
        (false, false, true),
        (true, true, true),
    ] {
        for &rm in &ALL_MODES {
            for &init in &[FpFlags::empty(), FpFlags::INEXACT] {
                for &op in &bin_ops {
                    for &a in bits {
                        for &b in bits {
                            let mut got = mk_cfg(rm, ftz, daz, dn, init);
                            let mut rc = got;
                            let r = eval_float_op(
                                op,
                                &[Value::from_u64(a, width), Value::from_u64(b, width)],
                                width,
                                &mut got,
                            )
                            .expect("bin");
                            let fa = ap_daz(IeeeFloat::<S>::from_bits(u128::from(a)), &mut rc);
                            let fb = ap_daz(IeeeFloat::<S>::from_bits(u128::from(b)), &mut rc);
                            let ap_rm = to_ap_round(rm);
                            let sa = match op {
                                PcodeOp::FloatAdd => fa.add_r(fb, ap_rm),
                                PcodeOp::FloatSub => fa.sub_r(fb, ap_rm),
                                PcodeOp::FloatMult => fa.mul_r(fb, ap_rm),
                                _ => fa.div_r(fb, ap_rm),
                            };
                            rc.flags |= status_to_flags(sa.status);
                            let exp = ap_post(sa.value, &mut rc).to_bits();
                            assert_eq!(r.fidelity, ExecutionFidelity::Architectural);
                            assert_eq!((r.value.as_u128(), got.flags), (exp, rc.flags));
                        }
                    }
                }
            }
        }
        for &op in &cmp_ops {
            for &a in bits {
                for &b in bits {
                    let mut got = mk_cfg(
                        RoundingMode::NearestTiesToEven,
                        ftz,
                        daz,
                        dn,
                        FpFlags::empty(),
                    );
                    let mut rc = got;
                    let r = eval_float_op(
                        op,
                        &[Value::from_u64(a, width), Value::from_u64(b, width)],
                        1,
                        &mut got,
                    )
                    .expect("cmp");
                    let fa = ap_daz(IeeeFloat::<S>::from_bits(u128::from(a)), &mut rc);
                    let fb = ap_daz(IeeeFloat::<S>::from_bits(u128::from(b)), &mut rc);
                    let sig = matches!(op, PcodeOp::FloatLess | PcodeOp::FloatLessEqual);
                    if (sig && (fa.is_nan() || fb.is_nan()))
                        || fa.is_signaling()
                        || fb.is_signaling()
                    {
                        rc.flags |= FpFlags::INVALID_OP;
                    }
                    let exp = match op {
                        PcodeOp::FloatEqual => fa.partial_cmp(&fb) == Some(Ordering::Equal),
                        PcodeOp::FloatNotEqual => fa.partial_cmp(&fb) != Some(Ordering::Equal),
                        PcodeOp::FloatLess => fa.partial_cmp(&fb) == Some(Ordering::Less),
                        _ => matches!(fa.partial_cmp(&fb), Some(Ordering::Less | Ordering::Equal)),
                    };
                    assert_eq!((r.value.as_u64() != 0, got.flags), (exp, rc.flags));
                }
            }
        }
    }
}

fn check_unary_corpus<Src: Semantics, Dst: Semantics>(bits: &[u64], src_w: u8, dst_w: u8)
where
    IeeeFloat<Src>: FloatConvert<IeeeFloat<Dst>>,
{
    for &(ftz, daz, dn) in &[(false, false, false), (true, true, true)] {
        for &rm in &ALL_MODES {
            for &init in &[FpFlags::empty(), FpFlags::INEXACT] {
                for &raw in bits {
                    let v = [Value::from_u64(raw, src_w)];
                    for &op in &[PcodeOp::FloatFloor, PcodeOp::FloatCeil, PcodeOp::FloatRound] {
                        let (mut got, mut rc) = (
                            mk_cfg(rm, ftz, daz, dn, init),
                            mk_cfg(rm, ftz, daz, dn, init),
                        );
                        let r = eval_float_op(op, &v, src_w, &mut got).expect("rint");
                        let ap_rm = match op {
                            PcodeOp::FloatFloor => Round::TowardNegative,
                            PcodeOp::FloatCeil => Round::TowardPositive,
                            _ => to_ap_round(rm),
                        };
                        let sa = ap_daz(IeeeFloat::<Src>::from_bits(u128::from(raw)), &mut rc)
                            .round_to_integral(ap_rm);
                        rc.flags |= status_to_flags(sa.status);
                        assert_eq!(r.fidelity, ExecutionFidelity::Architectural);
                        assert_eq!(
                            (r.value.as_u128(), got.flags),
                            (ap_post(sa.value, &mut rc).to_bits(), rc.flags)
                        );
                    }
                    let (mut got, mut rc) = (
                        mk_cfg(rm, ftz, daz, dn, init),
                        mk_cfg(rm, ftz, daz, dn, init),
                    );
                    let r =
                        eval_float_op(PcodeOp::FloatFloat2Float, &v, dst_w, &mut got).expect("f2f");
                    let mut loses = false;
                    let sa: rustc_apfloat::StatusAnd<IeeeFloat<Dst>> =
                        ap_daz(IeeeFloat::<Src>::from_bits(u128::from(raw)), &mut rc)
                            .convert_r(to_ap_round(rm), &mut loses);
                    rc.flags |= status_to_flags(sa.status);
                    assert_eq!(
                        (r.value.as_u128(), got.flags),
                        (ap_post(sa.value, &mut rc).to_bits(), rc.flags)
                    );
                    for out_sz in [4u8, 8u8] {
                        let (mut got, mut rc) = (
                            mk_cfg(rm, ftz, daz, dn, init),
                            mk_cfg(rm, ftz, daz, dn, init),
                        );
                        let r = eval_float_op(PcodeOp::FloatTrunc, &v, out_sz, &mut got)
                            .expect("trunc");
                        let mut exact = false;
                        let sa = ap_daz(IeeeFloat::<Src>::from_bits(u128::from(raw)), &mut rc)
                            .to_i128_r(usize::from(out_sz) * 8, Round::TowardZero, &mut exact);
                        rc.flags |= status_to_flags(sa.status);
                        assert_eq!(
                            (r.value.as_u128(), got.flags),
                            (Value::from_i128(sa.value, out_sz).as_u128(), rc.flags)
                        );
                    }
                    let mut c = mk_cfg(rm, ftz, daz, dn, init);
                    let f_ap = IeeeFloat::<Src>::from_bits(u128::from(raw));
                    assert_eq!(
                        eval_float_op(PcodeOp::FloatNaN, &v, 1, &mut c)
                            .expect("nan")
                            .value
                            .as_u64()
                            != 0,
                        f_ap.is_nan()
                    );
                    assert_eq!(
                        eval_float_op(PcodeOp::FloatNeg, &v, src_w, &mut c)
                            .expect("neg")
                            .value
                            .as_u128(),
                        (-f_ap).to_bits()
                    );
                    assert_eq!(
                        eval_float_op(PcodeOp::FloatAbs, &v, src_w, &mut c)
                            .expect("abs")
                            .value
                            .as_u128(),
                        f_ap.abs().to_bits()
                    );
                    assert_eq!(c.flags, init);
                }
            }
        }
    }
}

fn check_sqrt_corpus<S: Semantics>(bits: &[u64], width: u8) {
    for &raw in bits {
        let mut c = FpConfig::default();
        let r = eval_float_op(
            PcodeOp::FloatSqrt,
            &[Value::from_u64(raw, width)],
            width,
            &mut c,
        )
        .expect("sqrt");
        assert_eq!(r.fidelity, ExecutionFidelity::Architectural);
        let f_in = IeeeFloat::<S>::from_bits(u128::from(raw));
        if f_in.is_normal() && !f_in.is_negative() {
            let expected_bits = if width == 4 {
                u64::from(f32::from_bits(raw as u32).sqrt().to_bits())
            } else {
                f64::from_bits(raw).sqrt().to_bits()
            };
            assert_eq!(r.value.as_u64(), expected_bits);
            let rf = IeeeFloat::<S>::from_bits(u128::from(expected_bits));
            let sq = rf.mul_r(rf, Round::NearestTiesToEven);
            let exact = sq.value.to_bits() == u128::from(raw) && sq.status.is_empty();
            assert_eq!(c.flags.contains(FpFlags::INEXACT), !exact);
        }
    }
}

#[test]
fn float_ops_f32_and_f64_differential_vs_apfloat() {
    let f32_vals: Vec<u64> = F32_CORPUS.iter().copied().map(u64::from).collect();
    check_bin_and_cmp_corpus::<SingleS>(&f32_vals, 4);
    check_bin_and_cmp_corpus::<DoubleS>(F64_CORPUS, 8);
    check_unary_corpus::<SingleS, DoubleS>(&f32_vals, 4, 8);
    check_unary_corpus::<DoubleS, SingleS>(F64_CORPUS, 8, 4);
    check_sqrt_corpus::<SingleS>(&f32_vals, 4);
    check_sqrt_corpus::<DoubleS>(F64_CORPUS, 8);

    // FloatInt2Float i32/i64 -> f32/f64 across all modes + Behavioral fidelity check.
    let edges: &[i64] = hex_slice! {
        0, 1, -1, 42, -42, (1 << 24) - 1, 1 << 24, (1 << 24) + 1, i32::MIN as i64,
        i32::MAX as i64, (1i64 << 53) - 1, 1i64 << 53, (1i64 << 53) + 1, i64::MIN, i64::MAX,
    };
    for &rm in &ALL_MODES {
        for &v in edges {
            for (in_sz, s128) in [(4u8, i128::from(v as i32)), (8u8, i128::from(v))] {
                for out_sz in [4u8, 8u8] {
                    let mut got = mk_cfg(rm, false, false, false, FpFlags::empty());
                    let r = eval_float_op(
                        PcodeOp::FloatInt2Float,
                        &[Value::from_u64(v as u64, in_sz)],
                        out_sz,
                        &mut got,
                    )
                    .expect("i2f");
                    let (eb, ef) = if out_sz == 4 {
                        let sa = Single::from_i128_r(s128, to_ap_round(rm));
                        (sa.value.to_bits(), status_to_flags(sa.status))
                    } else {
                        let sa = Double::from_i128_r(s128, to_ap_round(rm));
                        (sa.value.to_bits(), status_to_flags(sa.status))
                    };
                    assert_eq!((r.value.as_u128(), got.flags), (eb, ef));
                }
            }
        }
    }
    let mut beh = FpConfig {
        strict_softfloat: false,
        ..FpConfig::default()
    };
    let r = eval_float_op(
        PcodeOp::FloatAdd,
        &[
            Value::from_u64(1.0f64.to_bits(), 8),
            Value::from_u64(2.0f64.to_bits(), 8),
        ],
        8,
        &mut beh,
    )
    .expect("beh");
    assert_eq!(r.fidelity, ExecutionFidelity::Behavioral);
}

#[test]
fn aarch64_fp_differential_fma_rint_minmax_cvt() {
    let isa = isa_a64();
    let fma64: &[(u64, u64, u64)] = hex_slice! {
        (0x3ff0_0000_0000_0001, 0x3fef_ffff_ffff_ffff, 0xbff0_0000_0000_0000),
        (1535u64 << 52, 1535u64 << 52, (1u64 << 63) | (2046u64 << 52)),
        (0x3ff8_0000_0000_0000, 0x4000_0000_0000_0000, 0x3fd5_5555_5555_5555),
        (0x3ff0_0000_0000_0001, 0x3ff0_0000_0000_0001, 0x3ff0_0000_0000_0000),
        (0x0010_0000_0000_0000, 0x3fef_ffff_ffff_ffff, 0x0000_0000_0000_0000),
        (0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x8000_0000_0000_0000),
        (0x7ff8_1234_5678_9abc, 0x3ff0_0000_0000_0000, 0x4000_0000_0000_0000),
        (0x7ff0_0000_0000_0001, 0x3ff0_0000_0000_0000, 0x4000_0000_0000_0000),
    };
    for &init in &[FpFlags::empty(), FpFlags::INEXACT] {
        for &(n, m, a) in fma64 {
            let emu = run_one(
                &isa,
                &pack_words(&[0x1f42_0c20]),
                &[
                    ("d1", u128::from(n)),
                    ("d2", u128::from(m)),
                    ("d3", u128::from(a)),
                ],
                init,
            );
            let (got_b, got_f) = (emu.get_reg("d0").expect("d0") as u64, emu.cpu().fp.flags);
            let (dn, dm, da) = (
                Double::from_bits(u128::from(n)),
                Double::from_bits(u128::from(m)),
                Double::from_bits(u128::from(a)),
            );
            if !dn.is_nan() && !dm.is_nan() && !da.is_nan() {
                let sa = dn.mul_add_r(dm, da, Round::NearestTiesToEven);
                assert_eq!(
                    (got_b, got_f),
                    (sa.value.to_bits() as u64, init | status_to_flags(sa.status))
                );
            } else {
                assert_eq!(got_b, n | (1u64 << 51));
                assert_eq!(got_f.contains(FpFlags::INVALID_OP), dn.is_signaling());
            }
        }
        for &(n, m, a) in hex_slice! {
            (0x3f80_0001u32, 0x3f7f_ffffu32, 0xbf80_0000u32),
            (0x3fc0_0000, 0x4000_0000, 0x4040_0000),
            (0x3fc0_0000, 0x4000_0000, 0x3eaa_aaab),
        } {
            let emu = run_one(
                &isa,
                &pack_words(&[0x1f02_0c20]),
                &[
                    ("s1", u128::from(n)),
                    ("s2", u128::from(m)),
                    ("s3", u128::from(a)),
                ],
                init,
            );
            let sa = Single::from_bits(u128::from(n)).mul_add_r(
                Single::from_bits(u128::from(m)),
                Single::from_bits(u128::from(a)),
                Round::NearestTiesToEven,
            );
            assert_eq!(
                (emu.get_reg("s0").expect("s0") as u32, emu.cpu().fp.flags),
                (sa.value.to_bits() as u32, init | status_to_flags(sa.status))
            );
        }
    }

    // FRINT{N,P,M,Z,A,X}: exact -0.0 preservation, FTZ/DAZ subnormals, INEXACT only on FRINTX.
    let frint_insns: &[(u32, Round, bool)] = hex_slice! {
        (0x1e64_4020, Round::NearestTiesToEven, false), (0x1e64_c020, Round::TowardPositive, false),
        (0x1e65_4020, Round::TowardNegative, false), (0x1e65_c020, Round::TowardZero, false),
        (0x1e66_4020, Round::NearestTiesToAway, false), (0x1e67_4020, Round::NearestTiesToEven, true),
    };
    const RINT_IN: &[u64] = hex_slice! {
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x0000_0000_0000_0001, 0x8000_0000_0000_0001,
        0xbfd0_0000_0000_0000, 0xbfe0_0000_0000_0000, 0xbfdf_ffff_ffff_ffff, 0x3fdf_ffff_ffff_ffff,
        0x3fe0_0000_0000_0000, 0x3ff8_0000_0000_0000, 0xbff8_0000_0000_0000, 0x4004_0000_0000_0000,
        0xc004_0000_0000_0000, 0x432f_ffff_ffff_ffff, 0xc32f_ffff_ffff_ffff,
    };
    for &(word, ap_rm, sig_nx) in frint_insns {
        for &fz in &[false, true] {
            for &x in RINT_IN {
                let mut emu = new_emu(Arc::clone(&isa), &pack_words(&[word]));
                (emu.cpu_mut().fp.ftz, emu.cpu_mut().fp.daz) = (fz, fz);
                emu.set_reg("d1", u128::from(x)).expect("d1");
                assert_eq!(emu.run(1), EmuExit::StepLimit);
                let (mut exp_f, fx) = (FpFlags::empty(), Double::from_bits(u128::from(x)));
                let eff = if fx.is_denormal() && fz {
                    exp_f |= FpFlags::DENORMAL;
                    if fx.is_negative() {
                        -Double::ZERO
                    } else {
                        Double::ZERO
                    }
                } else {
                    fx
                };
                let sa = eff.round_to_integral(ap_rm);
                if sig_nx && sa.status.contains(Status::INEXACT) {
                    exp_f |= FpFlags::INEXACT;
                }
                assert_eq!(
                    (emu.get_reg("d0").expect("d0") as u64, emu.cpu().fp.flags),
                    (sa.value.to_bits() as u64, exp_f)
                );
            }
        }
    }

    // FCVT*U negative fractional edge cases.
    for &(word, x, exp_v, exp_f) in hex_slice! {
        (0x9e79_0020u32, 0xbfd0_0000_0000_0000u64, 0u64, FpFlags::INEXACT),
        (0x9e79_0020u32, 0xbff0_0000_0000_0000u64, 0u64, FpFlags::INVALID_OP),
        (0x9e61_0020u32, 0xbfe0_0000_0000_0000u64, 0u64, FpFlags::INEXACT),
        (0x9e65_0020u32, 0xbfe0_0000_0000_0000u64, 0u64, FpFlags::INVALID_OP),
        (0x9e71_0020u32, 0xbfd0_0000_0000_0000u64, 0u64, FpFlags::INVALID_OP),
    } {
        let emu = run_one(
            &isa,
            &pack_words(&[word]),
            &[("d1", u128::from(x))],
            FpFlags::empty(),
        );
        assert_eq!(
            (emu.get_reg("x0").expect("x0") as u64, emu.cpu().fp.flags),
            (exp_v, exp_f)
        );
    }
}

#[test]
fn riscv64_fp_differential_fma_fround_minmax_cvt() {
    let isa = isa_rv64();
    const FROUND_IN: &[u64] = hex_slice! {
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x0000_0000_0000_0001, 0xbfd0_0000_0000_0000,
        0xbfe0_0000_0000_0000, 0x3fe0_0000_0000_0000, 0x3ff8_0000_0000_0000, 0xbff8_0000_0000_0000,
        0x3fdf_ffff_ffff_ffff, 0xbfdf_ffff_ffff_ffff, 0x7ff0_0000_0000_0001, 0x7ff8_1234_5678_9abc,
    };
    for (rm_bits, &rm) in ALL_MODES.iter().enumerate() {
        for &(rs2, sig_nx) in &[(4u32, false), (5u32, true)] {
            let word = (0x21u32 << 25)
                | (rs2 << 20)
                | (11 << 15)
                | ((rm_bits as u32) << 12)
                | (10 << 7)
                | 0x53;
            for &x in FROUND_IN {
                let emu = run_one(
                    &isa,
                    &pack_words(&[word]),
                    &[("fa1", u128::from(x))],
                    FpFlags::empty(),
                );
                let (got_b, got_f) = (emu.get_reg("fa0").expect("fa0") as u64, emu.cpu().fp.flags);
                let fx = Double::from_bits(u128::from(x));
                if fx.is_nan() {
                    assert_eq!(
                        (got_b, got_f.contains(FpFlags::INVALID_OP)),
                        (0x7ff8_0000_0000_0000, fx.is_signaling())
                    );
                } else {
                    let sa = fx.round_to_integral(to_ap_round(rm));
                    let ef = if sig_nx && sa.status.contains(Status::INEXACT) {
                        FpFlags::INEXACT
                    } else {
                        FpFlags::empty()
                    };
                    assert_eq!((got_b, got_f), (sa.value.to_bits() as u64, ef));
                }
            }
        }
    }

    const FCVT_IN: &[u64] = hex_slice! {
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0xbfd0_0000_0000_0000, 0xbfe0_0000_0000_0000,
        0xbfe8_0000_0000_0000, 0xbff0_0000_0000_0000, 0x3fe0_0000_0000_0000, 0x3ff8_0000_0000_0000,
        0x4004_0000_0000_0000, 0xc1e0_0000_0000_0000, 0x41df_ffff_ffc0_0000, 0x41e0_0000_0000_0000,
        0x41ef_ffff_ffe0_0000, 0x41f0_0000_0000_0000, 0xc3e0_0000_0000_0000, 0x43e0_0000_0000_0000,
        0x43f0_0000_0000_0000,
    };
    for (rm_bits, &rm) in ALL_MODES.iter().enumerate() {
        for rs2 in 0u32..=3 {
            let word = (0x61u32 << 25)
                | (rs2 << 20)
                | (11 << 15)
                | ((rm_bits as u32) << 12)
                | (10 << 7)
                | 0x53;
            for &x in FCVT_IN {
                let emu = run_one(
                    &isa,
                    &pack_words(&[word]),
                    &[("fa1", u128::from(x))],
                    FpFlags::empty(),
                );
                let fx = Double::from_bits(u128::from(x));
                let (is_u, is_w) = (rs2 == 1 || rs2 == 3, rs2 == 0 || rs2 == 1);
                let width = if is_w { 32 } else { 64 };
                let mut exact = false;
                let (exp_v, exp_st) = if is_u {
                    let sa = fx.to_u128_r(width, to_ap_round(rm), &mut exact);
                    let v = if is_w {
                        i64::from((sa.value as u32) as i32) as u64
                    } else {
                        sa.value as u64
                    };
                    (v, sa.status)
                } else {
                    let sa = fx.to_i128_r(width, to_ap_round(rm), &mut exact);
                    let v = if is_w {
                        i64::from(sa.value as i32) as u64
                    } else {
                        sa.value as i64 as u64
                    };
                    (v, sa.status)
                };
                assert_eq!(
                    (emu.get_reg("a0").expect("a0") as u64, emu.cpu().fp.flags),
                    (exp_v, status_to_flags(exp_st))
                );
            }
        }
    }

    // fdiv.d residual boundaries (MAX / 3.0, 2^-967 / 3.0, exact 9.0 / 3.0) + unboxed f32 NaN-box.
    for &(a, b, exp_nx) in hex_slice! {
        (0x4022_0000_0000_0000u64, 0x4008_0000_0000_0000u64, false),
        (0x7fef_ffff_ffff_ffff, 0x4008_0000_0000_0000, true),
        (0x7fef_ffff_ffff_ffff, 0x401c_0000_0000_0000, true),
        (56u64 << 52, 0x4008_0000_0000_0000, true),
        (56u64 << 52, 0x4000_0000_0000_0000, false),
        (55u64 << 52, 0x4008_0000_0000_0000, true),
    } {
        let word = (0x0du32 << 25) | (12 << 20) | (11 << 15) | (10 << 7) | 0x53;
        let emu = run_one(
            &isa,
            &pack_words(&[word]),
            &[("fa1", u128::from(a)), ("fa2", u128::from(b))],
            FpFlags::empty(),
        );
        let sa = Double::from_bits(u128::from(a))
            .div_r(Double::from_bits(u128::from(b)), Round::NearestTiesToEven);
        assert_eq!(
            (emu.get_reg("fa0").expect("fa0") as u64, emu.cpu().fp.flags),
            (sa.value.to_bits() as u64, status_to_flags(sa.status))
        );
        assert_eq!(emu.cpu().fp.flags.contains(FpFlags::INEXACT), exp_nx);
    }
    let fadd_s = (12u32 << 20) | (11 << 15) | (10 << 7) | 0x53;
    let emu = run_one(
        &isa,
        &pack_words(&[fadd_s]),
        &[
            ("fa1", 0x3f80_0000),
            ("fa2", u128::from(NANBOX_HI | 0x4000_0000)),
        ],
        FpFlags::empty(),
    );
    assert_eq!(
        emu.get_reg("fa0").expect("fa0") as u64,
        NANBOX_HI | 0x7fc0_0000
    );
}

#[test]
fn x64_avx_fp_differential_fma_round_minmax() {
    let isa = isa_x64();
    const ROUND_MODES: &[(u8, RoundingMode, bool)] = hex_slice! {
        (0, RoundingMode::NearestTiesToEven, true), (1, RoundingMode::TowardNegative, true),
        (2, RoundingMode::TowardPositive, true), (3, RoundingMode::TowardZero, true),
        (8, RoundingMode::NearestTiesToEven, false), (9, RoundingMode::TowardNegative, false),
        (10, RoundingMode::TowardPositive, false), (11, RoundingMode::TowardZero, false),
    };
    const ROUND_IN: &[u64] = hex_slice! {
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0xbfd0_0000_0000_0000,
        0xbfe0_0000_0000_0000, 0x3ff8_0000_0000_0000, 0x4000_0000_0000_0000,
    };
    for &(imm, rm, sig_nx) in ROUND_MODES {
        let upper = 0xdead_beef_cafe_babdu128 << 64;
        for &x in ROUND_IN {
            let emu = run_one(
                &isa,
                &[0xc4, 0xe3, 0x71, 0x0b, 0xc2, imm],
                &[("XMM1", upper | 0x1111), ("XMM2", u128::from(x))],
                FpFlags::empty(),
            );
            let xmm0 = emu.get_reg("XMM0").expect("xmm0");
            let sa = Double::from_bits(u128::from(x)).round_to_integral(to_ap_round(rm));
            assert_eq!(
                (xmm0 as u64, xmm0 >> 64),
                (sa.value.to_bits() as u64, upper >> 64)
            );
            assert_eq!(
                emu.cpu().fp.flags.contains(FpFlags::INEXACT),
                sig_nx && sa.status.contains(Status::INEXACT)
            );
        }
    }

    // VMINSD / VMAXSD x86 second-operand tie-break on ±0.0 and NaN.
    for &(op, a, b, exp) in hex_slice! {
        (0x5du8, 0x8000_0000_0000_0000u64, 0u64, 0u64),
        (0x5d, 0, 0x8000_0000_0000_0000, 0x8000_0000_0000_0000),
        (0x5f, 0x8000_0000_0000_0000, 0, 0),
        (0x5f, 0, 0x8000_0000_0000_0000, 0x8000_0000_0000_0000),
        (0x5d, 0x3ff0_0000_0000_0000, 0x7ff8_1234_0000_0000, 0x7ff8_1234_0000_0000),
        (0x5d, 0x7ff8_1234_0000_0000, 0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000),
    } {
        let emu = run_one(
            &isa,
            &[0xc5, 0xf3, op, 0xc2],
            &[("XMM1", u128::from(a)), ("XMM2", u128::from(b))],
            FpFlags::empty(),
        );
        assert_eq!(emu.get_reg("XMM0").expect("xmm0") as u64, exp);
    }

    // VFMADD231PD ymm0, ymm1, ymm2 single-rounding across all 4 lanes.
    let mut emu = new_emu(Arc::clone(&isa), &[0xc4, 0xe2, 0xf5, 0xb8, 0xc2]);
    let a = [
        0x3ff0_0000_0000_0001u64,
        1535u64 << 52,
        0x3ff8_0000_0000_0000,
        0x4008_0000_0000_0000,
    ];
    let b = [
        0x3fef_ffff_ffff_ffffu64,
        1535u64 << 52,
        0x4000_0000_0000_0000,
        0x4010_0000_0000_0000,
    ];
    let c = [
        0xbff0_0000_0000_0000u64,
        (1u64 << 63) | (2046u64 << 52),
        0x4014_0000_0000_0000,
        0xc028_0000_0000_0000,
    ];
    let pack = |lanes: [u64; 4]| {
        let mut buf = [0u8; 32];
        for (i, &w) in lanes.iter().enumerate() {
            buf[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        Value::from_le_bytes(&buf).expect("32B")
    };
    let info = isa.info();
    for (name, lanes) in [("YMM0", c), ("YMM1", a), ("YMM2", b)] {
        emu.cpu_mut()
            .set_reg_value(info, name, &pack(lanes))
            .expect(name);
    }
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    let got = emu.cpu().get_reg_value(info, "YMM0").expect("YMM0");
    let mut exp_f = FpFlags::empty();
    for i in 0..4 {
        let got_l = u64::from_le_bytes(
            got.as_le_bytes()[i * 8..(i + 1) * 8]
                .try_into()
                .expect("8B"),
        );
        let sa = Double::from_bits(u128::from(a[i])).mul_add_r(
            Double::from_bits(u128::from(b[i])),
            Double::from_bits(u128::from(c[i])),
            Round::NearestTiesToEven,
        );
        exp_f |= status_to_flags(sa.status);
        assert_eq!(got_l, sa.value.to_bits() as u64);
    }
    assert_eq!(emu.cpu().fp.flags, exp_f);
}

const fn enc_vsetivli(rd: u32, uimm: u32, vtypei: u32) -> u32 {
    (0b11 << 30)
        | ((vtypei & 0x3ff) << 20)
        | ((uimm & 0x1f) << 15)
        | (0b111 << 12)
        | (rd << 7)
        | 0x57
}
const fn enc_opv(f6: u32, vm: bool, vs2: u32, rs1: u32, f3: u32, vd: u32) -> u32 {
    (f6 << 26) | ((vm as u32) << 25) | (vs2 << 20) | (rs1 << 15) | (f3 << 12) | (vd << 7) | 0x57
}
const fn enc_vle(nf: u32, vm: bool, lumop: u32, rs1: u32, f3: u32, vd: u32) -> u32 {
    (nf << 29) | ((vm as u32) << 25) | (lumop << 20) | (rs1 << 15) | (f3 << 12) | (vd << 7) | 0x07
}
const fn enc_vse(nf: u32, vm: bool, sumop: u32, rs1: u32, f3: u32, vs3: u32) -> u32 {
    (nf << 29) | ((vm as u32) << 25) | (sumop << 20) | (rs1 << 15) | (f3 << 12) | (vs3 << 7) | 0x27
}

fn fill_rvv_pattern(emu: &mut Emulator) {
    for r in 0..32 {
        for b in 0..RVV_VLENB {
            emu.cpu_mut().rvv.v[r][b] = ((r as u8).wrapping_mul(17))
                .wrapping_add(b as u8)
                .wrapping_add(1);
        }
    }
}

fn rd_elem(bank: &[[u8; RVV_VLENB]; 32], base: u32, i: usize, sew: usize) -> u64 {
    let bo = i * sew;
    let mut tmp = [0u8; 8];
    let o = bo & (RVV_VLENB - 1);
    tmp[..sew].copy_from_slice(&bank[((base as usize) + bo / RVV_VLENB) & 31][o..o + sew]);
    u64::from_le_bytes(tmp)
}

#[test]
fn rvv_aliasing_overlap_and_wraparound_correctness() {
    let isa = isa_rv64();

    // 1. Direct in-place aliasing: vd == vs2, vd == vs1, vd == vs2 == vs1 across LMUL 1..8 & SEW 8..64.
    for &(sew_enc, sew_b) in &[(0u32, 1usize), (1, 2), (2, 4), (3, 8)] {
        for &(lmul_enc, nregs) in &[(0u32, 1usize), (1, 2), (2, 4), (3, 8)] {
            let vl = ((RVV_VLENB * nregs) / sew_b).min(31) as u32;
            for &(vd, vs2, vs1) in &[(8u32, 8, 16), (8, 16, 8), (8, 8, 8), (8, 16, 24)] {
                let code = pack_words(&[
                    enc_vsetivli(0, vl, (sew_enc << 3) | lmul_enc),
                    enc_opv(0x00, true, vs2, vs1, 0, vd),
                ]);
                let mut emu = new_emu(Arc::clone(&isa), &code);
                fill_rvv_pattern(&mut emu);
                let before = emu.cpu().rvv.v;
                assert_eq!(emu.run(2), EmuExit::StepLimit);
                let mask = u64::MAX >> (64 - sew_b * 8);
                for i in 0..vl as usize {
                    let exp = rd_elem(&before, vs2, i, sew_b)
                        .wrapping_add(rd_elem(&before, vs1, i, sew_b))
                        & mask;
                    assert_eq!(rd_elem(&emu.cpu().rvv.v, vd, i, sew_b), exp);
                }
            }
        }
    }

    // 2. Overlapping LMUL groups, wrap-around, and masked vd == v0 / vd = 31 (LMUL=2 overlaps v0!).
    for &(vd, vs2, vs1, lmul_enc, nregs, vm) in hex_slice! {
        (3u32, 2, 6, 1u32, 2usize, true), (2, 3, 6, 1, 2, true), (31, 0, 4, 1, 2, true),
        (0, 31, 4, 1, 2, true), (0, 2, 4, 0, 1, false), (31, 2, 4, 1, 2, false),
    } {
        let vl = (RVV_VLENB * nregs / 4) as u32;
        let code = pack_words(&[
            enc_vsetivli(0, vl, (2 << 3) | lmul_enc),
            enc_opv(0x00, vm, vs2, vs1, 0, vd),
        ]);
        let mut emu = new_emu(Arc::clone(&isa), &code);
        fill_rvv_pattern(&mut emu);
        emu.cpu_mut().rvv.v[0][0] = 0b1010_0101;
        let before = emu.cpu().rvv.v;
        assert_eq!(emu.run(2), EmuExit::StepLimit);
        for i in 0..vl as usize {
            let act = vm || ((before[0][i / 8] >> (i & 7)) & 1) != 0;
            let exp = if act {
                (rd_elem(&before, vs2, i, 4) as u32)
                    .wrapping_add(rd_elem(&before, vs1, i, 4) as u32)
            } else {
                rd_elem(&before, vd, i, 4) as u32
            };
            assert_eq!(rd_elem(&emu.cpu().rvv.v, vd, i, 4) as u32, exp);
        }
    }

    // 3. Overlapping vfadd.vv (vd=3, vs2=2, vs1=6, LMUL=2, SEW=64) + staged cross-lane / widening / compress.
    {
        let code = pack_words(&[
            enc_vsetivli(0, 4, (3 << 3) | 1),
            enc_opv(0x00, true, 2, 6, 1, 3),
        ]);
        let mut emu = new_emu(Arc::clone(&isa), &code);
        for r in 0..8usize {
            for l in 0..2usize {
                let f = ((r * 2 + l + 1) as f64) * 1.25;
                emu.cpu_mut().rvv.v[r][l * 8..(l + 1) * 8]
                    .copy_from_slice(&f.to_bits().to_le_bytes());
            }
        }
        let before = emu.cpu().rvv.v;
        assert_eq!(emu.run(2), EmuExit::StepLimit);
        for i in 0..4 {
            let (a, b) = (
                f64::from_bits(rd_elem(&before, 2, i, 8)),
                f64::from_bits(rd_elem(&before, 6, i, 8)),
            );
            assert_eq!(rd_elem(&emu.cpu().rvv.v, 3, i, 8), (a + b).to_bits());
        }
    }
    {
        let mut emu = new_emu(
            Arc::clone(&isa),
            &pack_words(&[enc_opv(0x27, true, 2, 1, 3, 3)]),
        );
        fill_rvv_pattern(&mut emu);
        let (v2, v3) = (emu.cpu().rvv.v[2], emu.cpu().rvv.v[3]);
        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!((emu.cpu().rvv.v[3], emu.cpu().rvv.v[4]), (v2, v3));
    }
    {
        let code = pack_words(&[
            enc_vsetivli(0, 4, 2 << 3),
            enc_opv(0x0e, true, 2, 1, 3, 2), // vslideup.vi v2, v2, 1
            enc_opv(0x0c, true, 4, 5, 0, 4), // vrgather.vv v4, v4, v5
            enc_opv(0x30, true, 8, 6, 2, 8), // vwaddu.vv v8, v8, v6
            enc_opv(0x2c, true, 8, 0, 3, 8), // vnsrl.wi v8, v8, 0
            enc_opv(0x17, true, 10, 0, 2, 10), // vcompress.vm v10, v10, v0
        ]);
        let mut emu = new_emu(Arc::clone(&isa), &code);
        fill_rvv_pattern(&mut emu);
        emu.cpu_mut().rvv.v[0][0] = 0b1010;
        for i in 0..4u32 {
            emu.cpu_mut().rvv.v[5][i as usize * 4..i as usize * 4 + 4]
                .copy_from_slice(&(3 - i).to_le_bytes());
        }
        let b = emu.cpu().rvv.v;
        assert_eq!(emu.run(4), EmuExit::StepLimit);
        assert_eq!(
            (&emu.cpu().rvv.v[2][0..4], &emu.cpu().rvv.v[2][4..16]),
            (&b[2][0..4], &b[2][0..12])
        );
        for i in 0..4 {
            assert_eq!(
                &emu.cpu().rvv.v[4][i * 4..i * 4 + 4],
                &b[4][(3 - i) * 4..(3 - i) * 4 + 4]
            );
            let (a, c) = (rd_elem(&b, 8, i, 4), rd_elem(&b, 6, i, 4));
            assert_eq!(rd_elem(&emu.cpu().rvv.v, 8, i, 8), a + c);
        }
        assert_eq!(emu.run(2), EmuExit::StepLimit);
        for i in 0..4 {
            let (a, c) = (rd_elem(&b, 8, i, 4) as u32, rd_elem(&b, 6, i, 4) as u32);
            assert_eq!(rd_elem(&emu.cpu().rvv.v, 8, i, 4) as u32, a.wrapping_add(c));
        }
        assert_eq!(
            (
                &emu.cpu().rvv.v[10][0..4],
                &emu.cpu().rvv.v[10][4..8],
                &emu.cpu().rvv.v[10][8..16]
            ),
            (&b[10][4..8], &b[10][12..16], &b[10][8..16])
        );
    }
}

#[test]
fn rvv_memory_bulk_and_fault_atomicity() {
    let isa = isa_rv64();
    let ram = isa.info().default_space;

    // 1. Bulk vle64.v / vse64.v (LMUL=4, vstart=1, vl=7) preserves pre-vstart & tail elements.
    {
        let code = pack_words(&[
            enc_vsetivli(0, 7, (3 << 3) | 2),
            enc_vle(0, true, 0x00, 10, 7, 4),
            enc_vse(0, true, 0x00, 11, 7, 4),
        ]);
        let mut emu = new_emu(Arc::clone(&isa), &code);
        fill_rvv_pattern(&mut emu);
        let sentinel = emu.cpu().rvv.v;
        let src: Vec<u8> = (0u8..64)
            .map(|i| i.wrapping_mul(3).wrapping_add(5))
            .collect();
        emu.mmu_mut()
            .write_bytes_raw(Address::new(ram, DATA_ADDR), &src, true)
            .expect("src");
        emu.set_reg("a0", u128::from(DATA_ADDR)).expect("a0");
        emu.set_reg("a1", u128::from(DATA_ADDR + 0x100))
            .expect("a1");
        assert_eq!(emu.run(1), EmuExit::StepLimit);
        emu.cpu_mut().rvv.vstart = 1;
        assert_eq!(emu.run(1), EmuExit::StepLimit);
        assert_eq!(emu.cpu().rvv.vstart, 0);
        assert_eq!(
            (&emu.cpu().rvv.v[4][0..8], &emu.cpu().rvv.v[4][8..16]),
            (&sentinel[4][0..8], &src[8..16])
        );
        assert_eq!(
            (&emu.cpu().rvv.v[5][0..16], &emu.cpu().rvv.v[6][0..16]),
            (&src[16..32], &src[32..48])
        );
        assert_eq!(
            (&emu.cpu().rvv.v[7][0..8], &emu.cpu().rvv.v[7][8..16]),
            (&src[48..56], &sentinel[7][8..16])
        );
        assert_eq!(emu.run(1), EmuExit::StepLimit);
        let mut stored = [0u8; 56];
        emu.mmu_mut()
            .read_bytes(Address::new(ram, DATA_ADDR + 0x100), &mut stored)
            .expect("rd");
        assert_eq!(
            (&stored[0..8], &stored[8..56]),
            (&sentinel[4][0..8], &src[8..56])
        );
    }

    // 2. Non-ff loads faulting mid-instruction leave ALL destination registers 100% untouched.
    for &(vset, load_insn, addr, check_regs) in hex_slice! {
        (enc_vsetivli(0, 2, 3 << 3), enc_vle(0, true, 0x00, 10, 7, 4), DATA_ADDR + PAGE_BYTES - 8, 1usize),
        (enc_vsetivli(0, 8, (3 << 3) | 2), enc_vle(0, true, 0x00, 10, 7, 4), DATA_ADDR + PAGE_BYTES - 24, 4),
        (enc_vsetivli(0, 2, 3 << 3), enc_vle(1, true, 0x08, 10, 0, 4), DATA_ADDR + PAGE_BYTES - 16, 2),
        (enc_vsetivli(0, 2, 3 << 3), enc_vle(0, false, 0x00, 10, 7, 4), DATA_ADDR + PAGE_BYTES - 8, 1),
        (enc_vsetivli(0, 4, 2 << 3), enc_vle(1, true, 0x00, 10, 6, 4), DATA_ADDR + PAGE_BYTES - 12, 2),
    } {
        let mut emu = new_emu(Arc::clone(&isa), &pack_words(&[vset, load_insn]));
        fill_rvv_pattern(&mut emu);
        emu.cpu_mut().rvv.v[0][0] = 0xff;
        let before = emu.cpu().rvv.v;
        emu.set_reg("a0", u128::from(addr)).expect("a0");
        assert!(matches!(emu.run(2), EmuExit::MemFault { .. }));
        assert_eq!(
            &emu.cpu().rvv.v[4..4 + check_regs],
            &before[4..4 + check_regs]
        );
    }

    // 3. Fault-only-first vle8ff.v: elem-0 traps; elem-5 commits 0..5 & vl=5; vlseg2e8ff.v atomic per element.
    {
        let code = pack_words(&[enc_vsetivli(0, 16, 0), enc_vle(0, true, 0x10, 10, 0, 4)]);
        let mut emu = new_emu(Arc::clone(&isa), &code);
        fill_rvv_pattern(&mut emu);
        let before = emu.cpu().rvv.v[4];
        emu.set_reg("a0", u128::from(DATA_ADDR + PAGE_BYTES))
            .expect("a0");
        assert!(matches!(emu.run(2), EmuExit::MemFault { .. }));
        assert_eq!((emu.cpu().rvv.v[4], emu.cpu().rvv.vl), (before, 16));
    }
    {
        let code = pack_words(&[enc_vsetivli(0, 16, 0), enc_vle(0, true, 0x10, 10, 0, 4)]);
        let mut emu = new_emu(Arc::clone(&isa), &code);
        fill_rvv_pattern(&mut emu);
        let before = emu.cpu().rvv.v[4];
        let payload = [0x41u8, 0x42, 0x43, 0x44, 0x45];
        let start = DATA_ADDR + PAGE_BYTES - 5;
        emu.mmu_mut()
            .write_bytes_raw(Address::new(ram, start), &payload, true)
            .expect("pay");
        emu.set_reg("a0", u128::from(start)).expect("a0");
        assert_eq!(emu.run(2), EmuExit::StepLimit);
        assert_eq!((emu.cpu().rvv.vl, emu.cpu().rvv.vstart), (5, 0));
        assert_eq!(
            (&emu.cpu().rvv.v[4][0..5], &emu.cpu().rvv.v[4][5..16]),
            (&payload[..], &before[5..16])
        );
    }
    {
        let code = pack_words(&[enc_vsetivli(0, 8, 0), enc_vle(1, true, 0x10, 10, 0, 4)]);
        let mut emu = new_emu(Arc::clone(&isa), &code);
        fill_rvv_pattern(&mut emu);
        let (orig_v4, orig_v5) = (emu.cpu().rvv.v[4], emu.cpu().rvv.v[5]);
        let start = DATA_ADDR + PAGE_BYTES - 5;
        emu.mmu_mut()
            .write_bytes_raw(
                Address::new(ram, start),
                &[0x10, 0x20, 0x30, 0x40, 0x99],
                true,
            )
            .expect("seg");
        emu.set_reg("a0", u128::from(start)).expect("a0");
        assert_eq!(emu.run(2), EmuExit::StepLimit);
        assert_eq!(emu.cpu().rvv.vl, 2);
        assert_eq!(
            (&emu.cpu().rvv.v[4][0..2], &emu.cpu().rvv.v[5][0..2]),
            (&[0x10, 0x30][..], &[0x20, 0x40][..])
        );
        assert_eq!(
            (&emu.cpu().rvv.v[4][2..16], &emu.cpu().rvv.v[5][2..16]),
            (&orig_v4[2..16], &orig_v5[2..16])
        );
    }
}

#[test]
fn avx_isa_cache_aba_same_thread_regression() {
    let base = isa_x64().info().clone();
    let (ram, reg_sp) = (base.default_space, base.register_space);
    let run_case = |defs: &[(&str, u64, u32)], fill_off: u64, tag: u8, exp: u8| {
        let mut isa = base.clone();
        isa.registers = RegisterMap::new(
            reg_sp,
            defs.iter()
                .map(|&(n, offset, size)| RegisterDef {
                    name: n.to_string(),
                    offset,
                    size,
                })
                .collect(),
        );
        let mut cpu = gndli_emu::state::CpuState::new(&isa);
        cpu.set_reg(&isa, "EAX", 4).expect("EAX");
        let vn = Varnode {
            space: reg_sp,
            offset: fill_off,
            size: 16,
        };
        cpu.write_varnode(vn, &Value::from_le_bytes(&[tag; 16]).expect("16B"))
            .expect("write ymm1_hi");
        let mut mmu = SoftMmu::new();
        mmu.map_range(
            Address::new(ram, DATA_ADDR),
            PAGE_BYTES,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map");
        mmu.write_bytes_raw(Address::new(ram, DATA_ADDR + 576), &[0xaa; 32], true)
            .expect("init");
        let (mut fid, mut h) = (FidelityTracker::new(), DefaultUserOpHandler);
        let mut ctx = UserOpContext {
            cpu: &mut cpu,
            mmu: &mut mmu,
            isa: &isa,
            addr: Address::new(ram, CODE_ADDR),
            next_addr: Address::new(ram, CODE_ADDR + 4),
            syscalls: None,
            nondet: None,
            fidelity: &mut fid,
            arg_varnodes: &[],
        };
        let out = h
            .handle(
                UserOpId(0),
                "xsave",
                &[Value::from_u64(DATA_ADDR, 8)],
                None,
                &mut ctx,
            )
            .expect("xsave");
        assert!(matches!(out, gndli_emu::UserOpOutcome::Continue(None)));
        let mut got = [0u8; 16];
        mmu.read_bytes(Address::new(ram, DATA_ADDR + 592), &mut got)
            .expect("rd");
        assert_eq!(got, [exp; 16]);
    };
    for &(defs, off, tag, exp) in hex_slice! {
        (hex_slice! { ("EAX", 0, 4), ("R1", 8, 8), ("R2", 16, 8), ("R3", 24, 8) }, 0x1050u64, 0x11u8, 0xaau8),
        (hex_slice! { ("EAX", 0, 4), ("XMM0", 0x1000, 16), ("ZMM0", 0x1000, 64), ("XMM1", 0x1040, 16) }, 0x1050, 0x22, 0x22),
        (hex_slice! { ("EAX", 0, 4), ("XMM0", 0x1000, 16), ("ZMM0", 0x1000, 32), ("XMM1", 0x1020, 16) }, 0x1030, 0x33, 0x33),
    } {
        run_case(defs, off, tag, exp);
    }
}
