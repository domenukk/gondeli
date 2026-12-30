// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 20B Track 1 differential parity, edge-case, Tier-2 promotion, and throughput benchmark
//! suite for native Cranelift `0.138` FP / FMA / `FRINT*` / VEX / AVX2 / Zfa lowering across
//! `x86_64`, `aarch64`, and `riscv64` in BOTH `strict_softfloat = true` and `false`.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use gndli_core::Address;
use gndli_emu::{Emulator, FpFlags, PagePerm, Value};
use gndli_jit::{JitConfig, JitEngine, JitStats, TierPolicy};
use gndli_sleigh::{CompiledIsa, LanguageRegistry, RegistryLoadOptions};

const CODE_ADDR: u64 = 0x10_000;
const DATA_ADDR: u64 = 0x20_000;
const PAGE_BYTES: u64 = 0x1_000;
const DIRTY_U64: u64 = 0xDEAD_BEEF_CAFE_BABE;
const DIRTY_GPR: u128 = 0xFFFF_FFFF_1234_5678;

fn load_isa(id: &str, cspec: &str, fast: bool) -> Arc<CompiledIsa> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
    let mut reg = LanguageRegistry::new();
    assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
    let opts = if fast {
        RegistryLoadOptions::fast_exec()
    } else {
        RegistryLoadOptions::default()
    };
    Arc::new(
        reg.load_language_with_options(id, Some(cspec), opts)
            .expect("load isa"),
    )
}

fn isa_x64() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("x86:LE:64:default", "gcc", false)))
}

fn isa_a64() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("AARCH64:LE:64:v8A", "default", true)))
}

fn isa_rv64() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("RISCV:LE:64:default", "gcc", true)))
}

fn make_emu(isa: Arc<CompiledIsa>, code: &[u8], strict_fp: bool) -> Emulator {
    let ram = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(isa);
    for (base, perm) in [
        (CODE_ADDR, PagePerm::RWX | PagePerm::INIT),
        (DATA_ADDR, PagePerm::RW | PagePerm::INIT),
    ] {
        emu.mmu_mut()
            .map_range(Address::new(ram, base), PAGE_BYTES, perm)
            .expect("map");
    }
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, CODE_ADDR), code, true)
        .expect("write code");
    emu.set_pc(Address::new(ram, CODE_ADDR));
    emu.cpu_mut().fp.strict_softfloat = strict_fp;
    emu
}

fn make_jit() -> JitEngine {
    JitEngine::new(JitConfig {
        enable_t1: true,
        enable_t2: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: 2,
        },
        ..JitConfig::default()
    })
    .expect("jit")
}

fn write_vec_reg(emu: &mut Emulator, name: &str, words: &[u64]) {
    let vn = emu.isa_info().registers.varnode_by_name(name).expect(name);
    let mut buf = vec![0u8; vn.size as usize];
    for (i, &w) in words.iter().enumerate() {
        let off = i * 8;
        if off + 8 <= buf.len() {
            buf[off..off + 8].copy_from_slice(&w.to_le_bytes());
        }
    }
    emu.cpu_mut()
        .write_varnode(vn, &Value::from_le_bytes(&buf).expect("vec val"))
        .expect("write vec");
}

fn read_vec_u64s(emu: &Emulator, name: &str) -> Vec<u64> {
    let vn = emu.isa_info().registers.varnode_by_name(name).expect(name);
    let val = emu.cpu().read_varnode(vn).expect(name);
    val.as_le_bytes()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c))
        .collect()
}

fn pack_u32s(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

struct ParityCheck<'a> {
    gprs: &'a [&'a str],
    vecs: &'a [&'a str],
    require_t2: bool,
}

fn check<'a>(gprs: &'a [&'a str], vecs: &'a [&'a str], require_t2: bool) -> ParityCheck<'a> {
    ParityCheck {
        gprs,
        vecs,
        require_t2,
    }
}

fn assert_diff_parity(
    label: &str,
    isa: Arc<CompiledIsa>,
    code: &[u8],
    init: impl Fn(&mut Emulator),
    budget: u64,
    strict_fp: bool,
    chk: ParityCheck<'_>,
) -> (Emulator, JitStats) {
    let mut t0 = make_emu(Arc::clone(&isa), code, strict_fp);
    init(&mut t0);
    let e0 = t0.run(budget);

    let mut ej = make_emu(isa, code, strict_fp);
    init(&mut ej);
    let mut jit = make_jit();
    let ej_exit = jit.run(&mut ej, budget).expect("jit run");
    let stats = *jit.stats();

    assert_eq!(ej_exit, e0, "{label} (strict={strict_fp}): exit mismatch");
    assert_eq!(
        ej.pc(),
        t0.pc(),
        "{label} (strict={strict_fp}): pc mismatch"
    );
    for &r in chk.gprs {
        assert_eq!(
            ej.get_reg(r).expect(r),
            t0.get_reg(r).expect(r),
            "{label} (strict={strict_fp}): GPR {r} mismatch"
        );
    }
    for &v in chk.vecs {
        assert_eq!(
            read_vec_u64s(&ej, v),
            read_vec_u64s(&t0, v),
            "{label} (strict={strict_fp}): VEC {v} mismatch"
        );
    }
    if strict_fp {
        assert_eq!(
            ej.cpu().fp.flags,
            t0.cpu().fp.flags,
            "{label} (strict=true): FpFlags mismatch"
        );
    }
    if chk.require_t2 {
        assert!(
            stats.tier2_insns > 0,
            "{label} (strict={strict_fp}): expected tier2_insns > 0, got {stats:?}"
        );
        if stats.tier2_entries != 1 || stats.bailouts > stats.tier1_entries {
            let mut diag = String::new();
            let mut off = 0u64;
            let ram = ej.isa_info().default_space;
            let ctx0 = ej.context().words[0];
            while (off as usize) < code.len() {
                let addr = Address::new(ram, CODE_ADDR + off);
                let Ok(dec) = ej.decode_at_shared(addr, ej.context()) else {
                    break;
                };
                let d = jit.diagnose_inst_lowering(&mut ej, addr, ctx0);
                diag.push_str(&format!("\n  +{off:#x} {} => {d}", dec.mnemonic));
                off += u64::from(dec.len.max(1));
            }
            panic!(
                "{label} (strict={strict_fp}): expected single Tier-2 entry with zero Tier-2 bailouts: {stats:?}{diag}"
            );
        }
    }
    (t0, stats)
}

fn add_a64_brk_bp(emu: &mut Emulator, code_len: usize) {
    let ram = emu.isa_info().default_space;
    emu.add_breakpoint(Address::new(ram, CODE_ADDR + (code_len as u64) - 4));
}

// 1. x86-64: Scalar VEX, FMA3, ROUND, MIN/MAX, CMP, CVT, AVX2 & Mem-Op

#[test]
fn x86_vex_scalar_fma_round_minmax_cmp_cvt_parity_and_tier2() {
    // 16-iteration loop covering vaddsd, vmulsd, vdivsd, vsqrtsd, vfmadd/vfmsub/vfnmadd231sd,
    // vroundsd(imm=9), roundsd(imm=1), vminsd, vmaxsd, vcmpltsd, vcvttsd2si, vcvtsd2si, cvtpd2dq.
    let code = x86_loop(concat!(
        "c5f358c2 c5fb59c3 c5fb5ee2 c5f351ec ",
        "c4e2f1b9f2 c4e2f1bbfa c462f1bdc2 ",
        "c463710bc809 66440f3a0bd001 c57b5dda c57b5fe2 c573c2ea01 ",
        "4c89c0 c5fb2cc0 4c89c3 c5fb2dd8 f2440fe6f1"
    ));

    let zmm_names = [
        "ZMM0", "ZMM4", "ZMM5", "ZMM6", "ZMM7", "ZMM8", "ZMM9", "ZMM10", "ZMM11", "ZMM12", "ZMM13",
        "ZMM14",
    ];
    let dirty8 = [
        1.0f64.to_bits(),
        DIRTY_U64,
        DIRTY_U64,
        DIRTY_U64,
        DIRTY_U64,
        DIRTY_U64,
        DIRTY_U64,
        DIRTY_U64,
    ];
    for strict_fp in [true, false] {
        let (t0, _stats) = assert_diff_parity(
            "x86_vex_scalar_all",
            isa_x64(),
            &code,
            |emu| {
                emu.set_reg("RCX", 16).expect("rcx");
                emu.set_reg("R8", DIRTY_GPR).expect("r8");
                for name in zmm_names {
                    write_vec_reg(emu, name, &dirty8);
                }
                write_vec_reg(
                    emu,
                    "ZMM1",
                    &[2.75f64.to_bits(), (-3.5f64).to_bits(), DIRTY_U64, DIRTY_U64],
                );
                write_vec_reg(emu, "ZMM2", &[1.5f64.to_bits(), 0x1122_3344_5566_7788]);
                write_vec_reg(emu, "ZMM3", &[1.25f64.to_bits(), 0]);
                write_vec_reg(
                    emu,
                    "ZMM6",
                    &[0.5f64.to_bits(), DIRTY_U64, DIRTY_U64, DIRTY_U64],
                );
                write_vec_reg(
                    emu,
                    "ZMM7",
                    &[10.0f64.to_bits(), DIRTY_U64, DIRTY_U64, DIRTY_U64],
                );
                write_vec_reg(
                    emu,
                    "ZMM8",
                    &[20.0f64.to_bits(), DIRTY_U64, DIRTY_U64, DIRTY_U64],
                );
            },
            4096,
            strict_fp,
            check(&["RAX", "RBX", "RCX"], &zmm_names, true),
        );
        let z0 = read_vec_u64s(&t0, "ZMM0");
        assert_eq!(z0[1], (-3.5f64).to_bits(), "vaddsd/vmulsd SRC1[127:64]");
        assert_eq!(&z0[2..], &[0u64; 6], "VEX upper ZMM zeroing");
        assert_eq!(t0.get_reg("RAX").expect("rax") >> 32, 0);
        assert_eq!(t0.get_reg("RBX").expect("rbx") >> 32, 0);
    }
}

#[test]
fn x86_fp_edge_cases_catastrophic_fma_suppress_pe_minmax_cmp_overflow() {
    // (a) Catastrophic-cancellation FMA: `(1 + 2^-52) * (1 - 2^-52) - 1 == -2^-104` (exact!).
    let fma_code = x86_loop("c4e2f1b9c2");
    let a = f64::from_bits(0x3ff0_0000_0000_0001);
    let b = f64::from_bits(0x3fef_ffff_ffff_fffe);
    let want_cancel = a.mul_add(b, -1.0f64).to_bits();
    assert_eq!(
        want_cancel,
        (-f64::from_bits(0x3970_0000_0000_0000)).to_bits()
    );
    for strict_fp in [true, false] {
        let (t0, _) = assert_diff_parity(
            "x86_fma_cancel",
            isa_x64(),
            &fma_code,
            |emu| {
                emu.set_reg("RCX", 1).expect("rcx");
                write_vec_reg(emu, "ZMM0", &[(-1.0f64).to_bits(), DIRTY_U64, DIRTY_U64]);
                write_vec_reg(emu, "ZMM1", &[a.to_bits()]);
                write_vec_reg(emu, "ZMM2", &[b.to_bits()]);
            },
            64,
            strict_fp,
            check(&[], &["ZMM0"], false),
        );
        assert_eq!(read_vec_u64s(&t0, "ZMM0")[0], want_cancel);
    }

    // (b) `vroundsd`: `imm8=0x09` suppresses `INEXACT`, `imm8=0x01` sets `INEXACT` on `1.5`.
    for (imm, expect_inexact) in [(0x09u8, false), (0x01u8, true)] {
        let code = x86_loop(&format!("c4e3710bc2{imm:02x}"));
        let (t0, _) = assert_diff_parity(
            "x86_vroundsd_pe",
            isa_x64(),
            &code,
            |emu| {
                emu.set_reg("RCX", 8).expect("rcx");
                write_vec_reg(emu, "ZMM1", &[0, 0xABCD]);
                write_vec_reg(emu, "ZMM2", &[1.5f64.to_bits()]);
            },
            256,
            true,
            check(&[], &["ZMM0"], true),
        );
        assert_eq!(t0.cpu().fp.flags.contains(FpFlags::INEXACT), expect_inexact);
    }

    // (c) `vminsd` / `vmaxsd` edge cases: `±0.0`, `qNaN`, `sNaN`, subnormal, `±inf`.
    let mm_code = x86_loop("c5f35dc2 c5f35fda");
    let edge_pairs: &[(u64, u64)] = &[
        ((-0.0f64).to_bits(), 0.0f64.to_bits()),
        (0.0f64.to_bits(), (-0.0f64).to_bits()),
        (0x7ff8_0000_0000_0001, 1.5f64.to_bits()),
        (1.5f64.to_bits(), 0x7ff8_0000_0000_0002),
        (0x7ff0_0000_0000_0001, 2.5f64.to_bits()), // sNaN
        (1u64, 1.0f64.to_bits()),                  // subnormal
        (f64::INFINITY.to_bits(), f64::NEG_INFINITY.to_bits()),
    ];
    for &(la, lb) in edge_pairs {
        for strict_fp in [true, false] {
            assert_diff_parity(
                "x86_minmax_edges",
                isa_x64(),
                &mm_code,
                |emu| {
                    emu.set_reg("RCX", 6).expect("rcx");
                    write_vec_reg(emu, "ZMM1", &[la, 0x42]);
                    write_vec_reg(emu, "ZMM2", &[lb, 0x99]);
                },
                256,
                strict_fp,
                check(&[], &["ZMM0", "ZMM3"], false),
            );
        }
    }

    // (d) `vcmpsd` across diverse AVX predicates `0..32` on ordered & NaN inputs.
    for pred in [
        0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 21, 26, 31,
    ] {
        let code: &[u8] = &[
            0xc5, 0xf3, 0xc2, 0xc2, pred, // vcmpsd xmm0, xmm1, xmm2, pred
            0x48, 0xff, 0xc9, // dec rcx
            0x75, 0xf6, // jne
            0xf4, // hlt
        ];
        for (la, lb) in [
            (1.0f64.to_bits(), 2.0f64.to_bits()),
            (2.0f64.to_bits(), 2.0f64.to_bits()),
            (0x7ff8_0000_0000_0000, 1.0f64.to_bits()),
        ] {
            assert_diff_parity(
                "x86_vcmpsd_pred",
                isa_x64(),
                code,
                |emu| {
                    emu.set_reg("RCX", 6).expect("rcx");
                    write_vec_reg(emu, "ZMM1", &[la, 0x1234]);
                    write_vec_reg(emu, "ZMM2", &[lb]);
                },
                256,
                true,
                check(&[], &["ZMM0"], false),
            );
        }
    }

    // (e) `vcvttsd2si` / `vcvtsd2si` overflow & NaN indefinite sentinels.
    let cvt_code = x86_loop("4c89c0 c5fb2cc1 c5fb2dd9 c4e1fb2dd1");
    for val in [
        1e20f64.to_bits(),
        (-1e20f64).to_bits(),
        f64::NAN.to_bits(),
        (-2_147_483_648.5f64).to_bits(),
        2_147_483_647.5f64.to_bits(),
    ] {
        for strict_fp in [true, false] {
            assert_diff_parity(
                "x86_vcvt_ovf",
                isa_x64(),
                &cvt_code,
                |emu| {
                    emu.set_reg("RCX", 6).expect("rcx");
                    emu.set_reg("R8", DIRTY_GPR).expect("r8");
                    write_vec_reg(emu, "ZMM1", &[val]);
                },
                256,
                strict_fp,
                check(&["RAX", "RBX", "RDX"], &[], false),
            );
        }
    }

    // (f) AVX2 packed `NaN`/`Inf`/`subnormal` edge cases (`+Inf + -Inf`, `0/0`, `sqrt(-1)`,
    //     `vroundpd` PE suppression, `vfmadd231pd` tininess boundary).
    let avx_edge_code = x86_loop("c5fd58c1 c5ed5ed3 c5fd51e4 c4e37d09ee09 c4e2f5b8fe");
    let b = f64::to_bits;
    for strict_fp in [true, false] {
        assert_diff_parity(
            "x86_avx2_edge_nan_subnorm",
            isa_x64(),
            &avx_edge_code,
            |emu| {
                emu.set_reg("RCX", 4).expect("rcx");
                write_vec_reg(emu, "ZMM0", &[b(f64::INFINITY), b(1.0), 1, b(-0.0)]);
                write_vec_reg(
                    emu,
                    "ZMM1",
                    &[b(f64::NEG_INFINITY), b(2.0), b(f64::MIN_POSITIVE), b(0.0)],
                );
                write_vec_reg(emu, "ZMM2", &[b(0.0), b(1.0), 1, b(4.0)]);
                write_vec_reg(emu, "ZMM3", &[b(0.0), b(0.0), b(2.0), b(2.0)]);
                write_vec_reg(emu, "ZMM4", &[b(-1.0), b(-0.0), b(4.0), b(f64::INFINITY)]);
                write_vec_reg(
                    emu,
                    "ZMM6",
                    &[b(1.5), b(-2.5), b(0.5), b(f64::MIN_POSITIVE)],
                );
                write_vec_reg(emu, "ZMM7", &[b(-f64::MIN_POSITIVE), b(1.0), 1, b(-0.0)]);
            },
            256,
            strict_fp,
            check(&[], &["ZMM0", "ZMM2", "ZMM4", "ZMM5", "ZMM7"], false),
        );
    }
}

#[test]
fn x86_avx2_packed_fp_and_memop_parity_and_tier2() {
    // 16-iteration AVX2 256-bit packed loop covering vaddpd/vsubpd/vmulpd/vdivpd/vsqrtpd,
    // vminpd/vmaxpd/vroundpd(9)/vcmppd(1), mem-op vfmadd231pd & vaddpd, and vfmadd231ps.
    let code = x86_loop(concat!(
        "c5fd58c1 c5fd5cd3 c5ed59e1 c5dd5eeb c5fd51f5 ",
        "c5fd5dfb c57d5fc3 c4637d09c809 c57dc2d301 ",
        "c462f5b81e c5755826 c4420db8ef"
    ));

    let mem_vals: [f64; 4] = [1.25, 2.5, 3.75, 4.5];
    let mut mem_bytes = [0u8; 32];
    for (i, v) in mem_vals.iter().enumerate() {
        mem_bytes[i * 8..i * 8 + 8].copy_from_slice(&v.to_bits().to_le_bytes());
    }
    let vecs = [
        "ZMM0", "ZMM2", "ZMM4", "ZMM5", "ZMM6", "ZMM7", "ZMM8", "ZMM9", "ZMM10", "ZMM11", "ZMM12",
        "ZMM13",
    ];
    let b = f64::to_bits;
    let init_dirty = [
        b(1.0),
        b(2.0),
        b(3.0),
        b(4.0),
        DIRTY_U64,
        DIRTY_U64,
        DIRTY_U64,
        DIRTY_U64,
    ];
    for strict_fp in [true, false] {
        let (t0, _) = assert_diff_parity(
            "x86_avx2_packed",
            isa_x64(),
            &code,
            |emu| {
                let ram = emu.isa_info().default_space;
                emu.mmu_mut()
                    .write_bytes_raw(Address::new(ram, DATA_ADDR), &mem_bytes, true)
                    .expect("write mem");
                emu.set_reg("RSI", u128::from(DATA_ADDR)).expect("rsi");
                emu.set_reg("RCX", 16).expect("rcx");
                for name in vecs {
                    write_vec_reg(emu, name, &init_dirty);
                }
                write_vec_reg(emu, "ZMM1", &[b(0.5), b(1.5), b(2.25), b(3.125)]);
                write_vec_reg(emu, "ZMM3", &[b(0.25), b(0.5), b(0.75), b(1.0)]);
                let p = |x: f32, y: f32| u64::from(x.to_bits()) | (u64::from(y.to_bits()) << 32);
                write_vec_reg(
                    emu,
                    "ZMM13",
                    &[
                        p(1.0, 2.0),
                        p(3.0, 4.0),
                        p(5.0, 6.0),
                        p(7.0, 8.0),
                        DIRTY_U64,
                        DIRTY_U64,
                    ],
                );
                write_vec_reg(
                    emu,
                    "ZMM14",
                    &[p(0.5, 1.5), p(2.5, 3.5), p(4.5, 5.5), p(6.5, 7.5)],
                );
                write_vec_reg(
                    emu,
                    "ZMM15",
                    &[p(2.0, 2.0), p(2.0, 2.0), p(2.0, 2.0), p(2.0, 2.0)],
                );
            },
            4096,
            strict_fp,
            check(&["RCX"], &vecs, true),
        );
        assert_eq!(&read_vec_u64s(&t0, "ZMM0")[4..], &[0u64; 4]);
        assert_eq!(&read_vec_u64s(&t0, "ZMM11")[4..], &[0u64; 4]);
    }

    // 256-bit `vcvttpd2dq xmm0, ymm1` (reg), `vcvttpd2dq xmm2, [rsi]` (mem), and 128-bit
    // `vcvttpd2dq xmm3, xmm1` verifying all 4 lanes vs 2-lane upper-64 zeroing.
    let cvt256 = x86_loop("c5fde6c1 c5fde616 c5f9e6d9");
    let mut cvt_mem = [0u8; 32];
    for (i, v) in [1.6f64, 2.6, 3.6, 4.6].iter().enumerate() {
        cvt_mem[i * 8..i * 8 + 8].copy_from_slice(&v.to_bits().to_le_bytes());
    }
    for strict_fp in [true, false] {
        let (t0, _) = assert_diff_parity(
            "x86_vcvttpd2dq_256_and_128",
            isa_x64(),
            &cvt256,
            |emu| {
                let ram = emu.isa_info().default_space;
                emu.mmu_mut()
                    .write_bytes_raw(Address::new(ram, DATA_ADDR), &cvt_mem, true)
                    .expect("cvt mem");
                emu.set_reg("RSI", u128::from(DATA_ADDR)).expect("rsi");
                emu.set_reg("RCX", 8).expect("rcx");
                for name in ["ZMM0", "ZMM2", "ZMM3"] {
                    write_vec_reg(emu, name, &init_dirty);
                }
                write_vec_reg(emu, "ZMM1", &[b(1.6), b(2.6), b(3.6), b(4.6)]);
            },
            512,
            strict_fp,
            check(&[], &["ZMM0", "ZMM2", "ZMM3"], true),
        );
        let want4 = [0x0000_0002_0000_0001u64, 0x0000_0004_0000_0003];
        assert_eq!(read_vec_u64s(&t0, "ZMM0")[..2], want4);
        assert_eq!(read_vec_u64s(&t0, "ZMM0")[2..], [0u64; 6]);
        assert_eq!(read_vec_u64s(&t0, "ZMM2")[..2], want4);
        assert_eq!(read_vec_u64s(&t0, "ZMM2")[2..], [0u64; 6]);
        assert_eq!(read_vec_u64s(&t0, "ZMM3")[0], want4[0]);
        assert_eq!(read_vec_u64s(&t0, "ZMM3")[1..], [0u64; 7]);
    }

    // All 16 `vcmppd ymm0, ymm1, ymm2, pred` truth-table masks (incl. predicates 5,6,9,10).
    let cmp_inputs = [
        (
            [b(1.0), b(2.0), b(3.0), b(4.0)],
            [b(2.0), b(2.0), b(1.0), b(4.0)],
            true,
        ),
        (
            [b(1.0), 0x7ff8_0000_0000_0000, b(3.0), b(-0.0)],
            [b(2.0), b(1.0), 0x7ff8_0000_0000_0000, b(0.0)],
            false,
        ),
    ];
    for pred in 0u8..16 {
        let code = x86_loop(&format!("c5f5c2c2{pred:02x}"));
        for &(a_v, b_v, req_t2) in &cmp_inputs {
            for strict_fp in [true, false] {
                assert_diff_parity(
                    "x86_vcmppd_all16",
                    isa_x64(),
                    &code,
                    |emu| {
                        emu.set_reg("RCX", 6).expect("rcx");
                        write_vec_reg(emu, "ZMM0", &init_dirty);
                        write_vec_reg(emu, "ZMM1", &a_v);
                        write_vec_reg(emu, "ZMM2", &b_v);
                    },
                    256,
                    strict_fp,
                    check(&[], &["ZMM0"], req_t2),
                );
            }
        }
    }
}

// 2. AArch64: FRINT*, FMADD/FMSUB, FMIN/FMAX/NM, FCVT*, NEON FMLA/FADD

#[test]
fn aarch64_frint_fma_minmax_fcvt_neon_parity_and_tier2() {
    // 16-iteration loop covering scalar frint{n,p,m,z,a}, fmadd/fmsub/fnmadd, fmin/fmax/nm,
    // fcvt{zs,zu,ns,as} + xzr discard, and NEON fadd.2d, fmla.{2d,2s,indexed}, frintm.2d, fmaxnm.2d.
    let code = a64_loop(&[
        0x1e64_4004,
        0x1e64_c005,
        0x1e65_4006,
        0x1e65_c007,
        0x1e66_4008, // frint{n,p,m,z,a}
        0x1f41_0809,
        0x1f41_880a,
        0x1f61_080b, // fmadd/fmsub/fnmadd
        0x1e61_580c,
        0x1e61_480d,
        0x1e61_780e,
        0x1e61_680f, // fmin/fmax/fminnm/fmaxnm
        0x9e78_0001,
        0x9e79_0002,
        0x9e60_0003,
        0x9e64_0004,
        0x9e78_001f, // fcvt* + xzr
        0x4e71_d610,
        0x4e73_ce32,
        0x0e36_ceb4,
        0x4fd3_1a37, // NEON fadd/fmla/2s/indexed
        0x4e61_9a18,
        0x4e71_c619, // NEON frintm.2d / fmaxnm.2d
    ]);

    let q_regs = [
        "q4", "q5", "q6", "q7", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15", "q16", "q18",
        "q20", "q23", "q24", "q25",
    ];
    for strict_fp in [true, false] {
        let (t0, _) = assert_diff_parity(
            "a64_fp_all",
            isa_a64(),
            &code,
            |emu| {
                add_a64_brk_bp(emu, code.len());
                emu.set_reg("x0", 16).expect("x0");
                for &q in &q_regs {
                    write_vec_reg(emu, q, &[1.0f64.to_bits(), DIRTY_U64]);
                }
                write_vec_reg(emu, "q0", &[2.5f64.to_bits(), DIRTY_U64]);
                write_vec_reg(emu, "q1", &[1.75f64.to_bits(), DIRTY_U64]);
                write_vec_reg(emu, "q2", &[0.5f64.to_bits(), DIRTY_U64]);
                write_vec_reg(emu, "q17", &[0.25f64.to_bits(), 0.75f64.to_bits()]);
                write_vec_reg(emu, "q19", &[1.5f64.to_bits(), 2.5f64.to_bits()]);
                let p32 = |a: f32, b: f32| u64::from(a.to_bits()) | (u64::from(b.to_bits()) << 32);
                write_vec_reg(emu, "q20", &[p32(1.0, 2.0), DIRTY_U64]);
                write_vec_reg(emu, "q21", &[p32(0.5, 1.5), DIRTY_U64]);
                write_vec_reg(emu, "q22", &[p32(3.0, 4.0), DIRTY_U64]);
            },
            4096,
            strict_fp,
            check(&["x0", "x1", "x2", "x3", "x4"], &q_regs, true),
        );
        // Verify scalar & 64-bit NEON zero upper 64 bits of qN!
        assert_eq!(read_vec_u64s(&t0, "q4")[1], 0, "frintn q4 upper64 zeroed");
        assert_eq!(read_vec_u64s(&t0, "q9")[1], 0, "fmadd q9 upper64 zeroed");
        assert_eq!(
            read_vec_u64s(&t0, "q20")[1],
            0,
            "fmla.2s q20 upper64 zeroed"
        );
    }
}

#[test]
fn aarch64_frintn_no_ixc_vs_frintx_ixc_and_minmax_edges() {
    // (a) `frintn d1, d0` MUST NOT set `INEXACT` on `1.5`, while `frintx d1, d0` MUST set `INEXACT`!
    for (insn, expect_ixc) in [(0x1e64_4001u32, false), (0x1e67_4001u32, true)] {
        let code = pack_u32s(&[insn, 0xf100_0400, 0x54ff_ffc1, 0xd420_0000]);
        let (t0, _) = assert_diff_parity(
            "a64_frint_ixc",
            isa_a64(),
            &code,
            |emu| {
                add_a64_brk_bp(emu, code.len());
                emu.set_reg("x0", 8).expect("x0");
                write_vec_reg(emu, "q0", &[1.5f64.to_bits(), 0]);
            },
            256,
            true,
            check(&[], &["q1"], true),
        );
        assert_eq!(t0.cpu().fp.flags.contains(FpFlags::INEXACT), expect_ixc);
    }

    // (b) `fmin`/`fmax`/`fminnm`/`fmaxnm` on `-0.0` vs `+0.0`, qNaN, sNaN.
    let mm_code = pack_u32s(&[
        0x1e61_5802, // fmin d2, d0, d1
        0x1e61_4803, // fmax d3, d0, d1
        0x1e61_7804, // fminnm d4, d0, d1
        0x1e61_6805, // fmaxnm d5, d0, d1
        0xf100_0400, // subs x0, x0, #1
        0x54ff_ff61, // b.ne -20
        0xd420_0000, // brk #0
    ]);
    for &(la, lb) in &[
        ((-0.0f64).to_bits(), 0.0f64.to_bits()),
        (0.0f64.to_bits(), (-0.0f64).to_bits()),
        (0x7ff8_0000_0000_0001, 1.5f64.to_bits()),
        (1.5f64.to_bits(), 0x7ff8_0000_0000_0002),
        (0x7ff0_0000_0000_0001, 1.5f64.to_bits()),
    ] {
        for strict_fp in [true, false] {
            assert_diff_parity(
                "a64_minmax_edges",
                isa_a64(),
                &mm_code,
                |emu| {
                    add_a64_brk_bp(emu, mm_code.len());
                    emu.set_reg("x0", 6).expect("x0");
                    write_vec_reg(emu, "q0", &[la, 0]);
                    write_vec_reg(emu, "q1", &[lb, 0]);
                },
                256,
                strict_fp,
                check(&[], &["q2", "q3", "q4", "q5"], false),
            );
        }
    }

    // (c) `fcvt{zs,zu,ns,nu,ps,pu,ms,mu,as,au}` edge cases: negative-to-unsigned, overflow, NaN.
    let fcvt_edges = pack_u32s(&[
        0x9e78_0001,
        0x9e79_0002,
        0x9e60_0003,
        0x9e61_0004,
        0x9e64_0005,
        0x9e65_0006,
        0x9e68_0007,
        0x9e70_0008,
        0xf100_0400,
        0x54ff_fee1,
        0xd420_0000,
    ]);
    for val in [
        -0.3f64,
        -0.5,
        -1.0,
        1e20,
        -1e20,
        f64::NAN,
        -0.0,
        2.5,
        -2.5,
        9_223_372_036_854_775_808.0,
        18_446_744_073_709_551_616.0,
    ] {
        for strict_fp in [true, false] {
            assert_diff_parity(
                "a64_fcvt_edges",
                isa_a64(),
                &fcvt_edges,
                |emu| {
                    add_a64_brk_bp(emu, fcvt_edges.len());
                    emu.set_reg("x0", 4).expect("x0");
                    write_vec_reg(emu, "q0", &[val.to_bits(), 0]);
                },
                256,
                strict_fp,
                check(
                    &["x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8"],
                    &[],
                    false,
                ),
            );
        }
    }
}

// 3. RISC-V64: Static-RNE .d, NaN-boxed .s, FMA, fmin/fminm, Zfa fround/nx

#[test]
fn riscv64_fp_fma_zfa_nanbox_parity_and_tier2() {
    // 16-iteration loop covering static-RNE .d, NaN-boxed .s, fmadd/fmsub, fmin/fmax/fminm/fmaxm,
    // Zfa fround.{rdn,rup,rtz,rmm}, fcvt.{l,lu,w}.d + x0 discard, feq.s/flt.s/fleq.d.
    let code = rv64_loop(&[
        0x02b5_0553,
        0x12c5_0553,
        0x00e6_f6d3,
        0x10f6_f6d3, // fadd/fmul .d/.s
        0x62b5_0843,
        0x62b5_08c7, // fmadd.d / fmsub.d
        0x2ab5_0053,
        0x2ab5_10d3,
        0x2ab5_2153,
        0x2ab5_31d3, // fmin/max/fminm/maxm
        0x4245_2253,
        0x4245_32d3,
        0x4245_1353,
        0x4245_43d3, // Zfa fround.d
        0xc225_0553,
        0xc235_15d3,
        0xc205_0653,
        0xc225_0053, // fcvt* + x0 discard
        0xa0e6_a6d3,
        0xa0e6_9753,
        0xa2b5_47d3, // feq.s / flt.s / fleq.d
    ]);

    let box32 = |v: f32| 0xFFFF_FFFF_0000_0000u64 | u64::from(v.to_bits());
    let fregs = [
        "fa0", "fa3", "fa6", "fa7", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7",
    ];
    for strict_fp in [true, false] {
        let (t0, _) = assert_diff_parity(
            "rv64_fp_all",
            isa_rv64(),
            &code,
            |emu| {
                emu.set_reg("s0", 16).expect("s0");
                emu.set_reg("fa0", u128::from(2.5f64.to_bits()))
                    .expect("fa0");
                emu.set_reg("fa1", u128::from(1.25f64.to_bits()))
                    .expect("fa1");
                emu.set_reg("fa2", u128::from(1.0625f64.to_bits()))
                    .expect("fa2");
                emu.set_reg("fa3", u128::from(box32(1.5))).expect("fa3");
                emu.set_reg("fa4", u128::from(box32(0.75))).expect("fa4");
                emu.set_reg("fa5", u128::from(box32(1.125))).expect("fa5");
            },
            4096,
            strict_fp,
            check(
                &["s0", "a0", "a1", "a2", "a3", "a4", "a5", "zero"],
                &fregs,
                true,
            ),
        );
        // Verify `.s` result stays properly NaN-boxed (`upper 32 == 0xFFFF_FFFF`).
        assert_eq!(t0.get_reg("fa3").expect("fa3") >> 32, 0xFFFF_FFFF);
        assert_eq!(t0.get_reg("zero").expect("zero"), 0);
    }
}

#[test]
fn riscv64_fround_no_nx_vs_froundnx_and_unboxed_s_and_fminm_edges() {
    // (a) `fround.d` MUST NOT set `INEXACT`, while `froundnx.d` MUST set `INEXACT` on `1.5`!
    for (insn, expect_nx) in [(0x4245_05d3u32, false), (0x4255_05d3u32, true)] {
        let code = pack_u32s(&[insn, 0xfff4_0413, 0xfe04_1ce3, 0x0010_0073]);
        let (t0, _) = assert_diff_parity(
            "rv64_fround_nx",
            isa_rv64(),
            &code,
            |emu| {
                emu.set_reg("s0", 8).expect("s0");
                emu.set_reg("fa0", u128::from(1.5f64.to_bits()))
                    .expect("fa0");
            },
            256,
            true,
            check(&[], &["fa1"], true),
        );
        assert_eq!(t0.cpu().fp.flags.contains(FpFlags::INEXACT), expect_nx);
    }

    // (b) Unboxed `.s` operand (`upper32 != 0xFFFF_FFFF`) MUST produce canonical NaN-boxed qNaN!
    let unbox_code = pack_u32s(&[
        0x00b5_7653, // fadd.s fa2, fa0, fa1, dyn
        0x40b5_06c3, // fmadd.s fa3, fa0, fa1, fa0, rne
        0x28b5_0753, // fmin.s fa4, fa0, fa1
        0xfff4_0413, // addi s0, s0, -1
        0xfe04_1ae3, // bne s0, zero, -12
        0x0010_0073, // ebreak
    ]);
    for strict_fp in [true, false] {
        let (t0, _) = assert_diff_parity(
            "rv64_unboxed_s",
            isa_rv64(),
            &unbox_code,
            |emu| {
                emu.set_reg("s0", 6).expect("s0");
                // Unboxed fa0 (`0x0000_0000_3f80_0000`) + boxed fa1 (`1.5f32`).
                emu.set_reg("fa0", u128::from(1.0f32.to_bits()))
                    .expect("fa0");
                emu.set_reg(
                    "fa1",
                    u128::from(0xFFFF_FFFF_0000_0000u64 | u64::from(1.5f32.to_bits())),
                )
                .expect("fa1");
            },
            256,
            strict_fp,
            check(&[], &["fa2", "fa3", "fa4"], false),
        );
        assert_eq!(
            t0.get_reg("fa2").expect("fa2") as u64,
            0xFFFF_FFFF_7FC0_0000
        );
        assert_eq!(
            t0.get_reg("fa3").expect("fa3") as u64,
            0xFFFF_FFFF_7FC0_0000
        );
        // `fmin.s(qNaN, 1.5)` returns non-NaN `1.5`!
        assert_eq!(
            t0.get_reg("fa4").expect("fa4") as u64,
            0xFFFF_FFFF_0000_0000u64 | u64::from(1.5f32.to_bits())
        );
    }

    // (c) `fmin.d`/`fmax.d` vs `fminm.d`/`fmaxm.d` on `-0.0/+0.0` and `qNaN`/`sNaN`.
    let mm_code = pack_u32s(&[
        0x2ab5_0653, // fmin.d fa2, fa0, fa1
        0x2ab5_16d3, // fmax.d fa3, fa0, fa1
        0x2ab5_2753, // fminm.d fa4, fa0, fa1
        0x2ab5_37d3, // fmaxm.d fa5, fa0, fa1
        0xfff4_0413,
        0xfe04_18e3,
        0x0010_0073,
    ]);
    for &(la, lb) in &[
        ((-0.0f64).to_bits(), 0.0f64.to_bits()),
        (0.0f64.to_bits(), (-0.0f64).to_bits()),
        (0x7ff8_0000_0000_0001, 1.5f64.to_bits()),
        (0x7ff0_0000_0000_0001, 1.5f64.to_bits()),
    ] {
        for strict_fp in [true, false] {
            assert_diff_parity(
                "rv64_fmin_fminm_edges",
                isa_rv64(),
                &mm_code,
                |emu| {
                    emu.set_reg("s0", 6).expect("s0");
                    emu.set_reg("fa0", u128::from(la)).expect("fa0");
                    emu.set_reg("fa1", u128::from(lb)).expect("fa1");
                },
                256,
                strict_fp,
                check(&[], &["fa2", "fa3", "fa4", "fa5"], false),
            );
        }
    }

    // (d) RISC-V `fcvt.{w,wu,l,lu}.d` negative-to-unsigned, overflow, NaN saturation.
    let rv_cvt_edges = pack_u32s(&[
        0xc205_0553,
        0xc215_05d3,
        0xc225_0653,
        0xc235_06d3,
        0xc235_1753,
        0xc225_47d3,
        0xfff4_0413,
        0xfe04_14e3,
        0x0010_0073,
    ]);
    for val in [
        -0.3f64,
        -0.5,
        -1.0,
        -0.0,
        2.5,
        -2.5,
        1e20,
        -1e20,
        f64::NAN,
        -2_147_483_648.5,
        2_147_483_647.5,
    ] {
        for strict_fp in [true, false] {
            assert_diff_parity(
                "rv64_fcvt_edges",
                isa_rv64(),
                &rv_cvt_edges,
                |emu| {
                    emu.set_reg("s0", 4).expect("s0");
                    emu.set_reg("fa0", u128::from(val.to_bits())).expect("fa0");
                },
                256,
                strict_fp,
                check(&["a0", "a1", "a2", "a3", "a4", "a5"], &[], false),
            );
        }
    }
}

// 4. Release-mode Before (#1758) vs After MIPS Benchmark (all 22 FP loops)

fn bench_loop_mips(
    isa: Arc<CompiledIsa>,
    code: &[u8],
    init: impl Fn(&mut Emulator),
    strict_fp: bool,
    budget: u64,
) -> (f64, f64, u64) {
    let mut emu = make_emu(isa, code, strict_fp);
    init(&mut emu);
    let mut jit = make_jit();
    let t0 = Instant::now();
    let _exit = jit.run(&mut emu, budget).expect("bench jit run");
    let dt = t0.elapsed().as_secs_f64();
    let s = jit.stats();
    let total = s.tier0_insns + s.tier1_insns + s.tier2_insns;
    let mips = (total as f64) / dt / 1e6;
    let t2_pct = if total > 0 {
        (s.tier2_insns as f64) * 100.0 / (total as f64)
    } else {
        0.0
    };
    (mips, t2_pct, s.bailouts)
}

fn parse_hex(s: &str) -> Vec<u8> {
    let bytes: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u8::from_str_radix(std::str::from_utf8(c).expect("hex"), 16).expect("hex byte"))
        .collect()
}

fn x86_loop(hex_body: &str) -> Vec<u8> {
    let mut code = parse_hex(hex_body);
    code.extend_from_slice(&[0x48, 0xff, 0xc9]); // dec rcx
    let rel = -((code.len() as i32) + 2);
    code.extend_from_slice(&[0x75, rel as u8]); // jne loop
    code.push(0xf4); // hlt
    code
}

fn a64_loop(body: &[u32]) -> Vec<u8> {
    let mut w = body.to_vec();
    w.push(0xf100_0400); // subs x0, x0, #1
    let disp = -((w.len() as i32) * 4);
    w.push(0x5400_0001 | ((((disp >> 2) as u32) & 0x7_ffff) << 5));
    w.push(0xd420_0000); // brk #0
    pack_u32s(&w)
}

fn rv64_loop(body: &[u32]) -> Vec<u8> {
    let mut w = body.to_vec();
    w.push(0xfff4_0413); // addi s0, s0, -1
    let disp = -((w.len() as i32) * 4) as u32;
    let bne = 0x0004_1063
        | (((disp >> 12) & 1) << 31)
        | (((disp >> 5) & 0x3f) << 25)
        | (((disp >> 1) & 0xf) << 8)
        | (((disp >> 11) & 1) << 7);
    w.push(bne);
    w.push(0x0010_0073); // ebreak
    pack_u32s(&w)
}

fn bench_group(
    report: &mut String,
    isa: &Arc<CompiledIsa>,
    cases: &[(&str, f64, Vec<u8>)],
    budget: u64,
    make_init: impl Fn(&str, &[u8], &mut Emulator),
) {
    for (name, before, code) in cases {
        let init = |emu: &mut Emulator| make_init(name, code, emu);
        let (ms, t2s, bs) = bench_loop_mips(Arc::clone(isa), code, init, true, budget);
        let (mf, _t2f, bf) = bench_loop_mips(Arc::clone(isa), code, init, false, budget);
        assert_eq!(bs + bf, 0, "{name}: bailouts={bs}/{bf}");
        report.push_str(&format!(
            "| {name} | {before:.2} | {ms:.1} | {mf:.1} | {:.1}x / {:.1}x | {t2s:.1}% | {bs}/{bf} |\n",
            ms / before,
            mf / before
        ));
    }
}

#[test]
#[ignore = "release-mode throughput benchmark; run with --release -- --ignored --nocapture"]
fn w20_fp_before_after_mips_bench() {
    const ITERS: u64 = 1_500_000;
    const BUDGET: u64 = 20_000_000;
    let x64_cases: Vec<(&str, f64, Vec<u8>)> = [
        ("x64 vaddsd+vmulsd", 1.76, "c5fb58c1 c5fb59c2"),
        ("x64 vdivsd+vsqrtsd", 1.71, "c5fb5ec1 c5fb51c0"),
        ("x64 roundsd", 3.11, "660f3a0bc001 660f3a0bc002"),
        ("x64 vroundsd", 2.79, "c4e3710bc001 c4e3710bc009"),
        ("x64 vfmadd231sd", 3.68, "c4e2f1b9c2 c4e2f1b9c2"),
        (
            "x64 vmin/vmax/vcmp sd",
            3.06,
            "c5fb5dc1 c5fb5fc2 c5f3c2d801",
        ),
        ("x64 vcvttsd2si", 10.45, "c5fb2cc0 c5fb2cd1"),
        ("x64 cvtpd2dq", 3.40, "f20fe6c1 f20fe6d3"),
        ("x64 vaddpd ymm", 1.55, "c5fd58c1 c5ed58d3"),
        ("x64 vfmadd231pd ymm", 1.68, "c4e2f5b8c2 c4e2f5b8da"),
    ]
    .into_iter()
    .map(|(n, b, h)| (n, b, x86_loop(h)))
    .collect();
    let a64_specs: &[(&str, f64, &[u32])] = &[
        (
            "a64 frintm/p/z/n",
            2.74,
            &[0x1e65_4000, 0x1e64_c000, 0x1e65_c000, 0x1e64_4000],
        ),
        ("a64 fmadd", 2.71, &[0x1f42_0020, 0x1f42_0020]),
        (
            "a64 fmin/max/nm",
            3.16,
            &[0x1e61_5800, 0x1e62_4800, 0x1e61_7800, 0x1e62_6800],
        ),
        ("a64 fcvtzs", 7.59, &[0x9e78_0021, 0x9e78_0042]),
        ("a64 NEON fmla.2d", 2.27, &[0x4e62_cc20, 0x4e62_cc20]),
    ];
    let a64_cases: Vec<_> = a64_specs
        .iter()
        .map(|&(n, b, w)| (n, b, a64_loop(w)))
        .collect();
    let rv64_specs: &[(&str, f64, &[u32])] = &[
        ("rv64 fadd.d+fmul.d(rne)", 3.64, &[0x02b5_0553, 0x12c5_0553]),
        ("rv64 fadd.s+fmul.s(dyn)", 3.57, &[0x00e6_f6d3, 0x10f6_f6d3]),
        ("rv64 fmadd.d", 3.49, &[0x52c5_8543, 0x52c5_8543]),
        ("rv64 fmin.d/fmax.d", 4.06, &[0x2ab5_0553, 0x2ac5_1553]),
        ("rv64 fcvt.l.d", 8.01, &[0xc225_8553, 0xc226_05d3]),
        ("rv64 Zfa fround.d", 3.25, &[0x4245_2553, 0x4245_3553]),
        ("rv64 Zfa fminm/maxm.d", 4.09, &[0x2ab5_2553, 0x2ac5_3553]),
    ];
    let rv64_cases: Vec<_> = rv64_specs
        .iter()
        .map(|&(n, b, w)| (n, b, rv64_loop(w)))
        .collect();

    let mut report = String::from(
        "\n| Loop | Before (#1758) | After strict | After fast | Speedup (strict / fast) | T2% | Bails |\n|---|---:|---:|---:|---:|---:|---:|\n",
    );
    bench_group(
        &mut report,
        &isa_x64(),
        &x64_cases,
        BUDGET,
        |name, _c, emu| {
            emu.set_reg("RCX", u128::from(ITERS)).expect("rcx");
            let vals = if name == "x64 vdivsd+vsqrtsd" {
                [1.5f64, 1.000_001, 0.999_999, 1.0]
            } else {
                [1.5f64, 0.000_1, 0.999_9, 0.000_1]
            };
            for (r, v) in ["ZMM0", "ZMM1", "ZMM2", "ZMM3"].into_iter().zip(vals) {
                let b = v.to_bits();
                write_vec_reg(emu, r, &[b, b, b, b]);
            }
        },
    );
    bench_group(
        &mut report,
        &isa_a64(),
        &a64_cases,
        BUDGET,
        |_n, code, emu| {
            add_a64_brk_bp(emu, code.len());
            emu.set_reg("x0", u128::from(ITERS)).expect("x0");
            for (q, v) in [("q0", 1.5f64), ("q1", 1.000_001), ("q2", 0.999_999)] {
                write_vec_reg(emu, q, &[v.to_bits(), v.to_bits()]);
            }
        },
    );
    let box32 = |v: f32| 0xFFFF_FFFF_0000_0000u64 | u64::from(v.to_bits());
    bench_group(
        &mut report,
        &isa_rv64(),
        &rv64_cases,
        BUDGET,
        |_n, _c, emu| {
            emu.set_reg("s0", u128::from(ITERS)).expect("s0");
            for (r, bits) in [
                ("fa0", 1.5f64.to_bits()),
                ("fa1", 0.000_1f64.to_bits()),
                ("fa2", 0.999_9f64.to_bits()),
                ("fa3", box32(1.5)),
                ("fa4", box32(0.001)),
                ("fa5", box32(0.999)),
            ] {
                emu.set_reg(r, u128::from(bits)).expect(r);
            }
        },
    );
    std::io::Write::write_all(&mut std::io::stdout(), report.as_bytes()).expect("stdout");
}
