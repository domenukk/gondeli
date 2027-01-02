// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 21 differential parity, fault/watchpoint atomicity, in-place `CallOther`/`csreg`
//! trampoline, persistent block-cache end-to-end, and tight-loop throughput benchmark suite for:
//! - Tier-2 Cranelift native 128-bit RVV 1.0 lowering (`vle*`/`vse*`/`vadd`/`vsub`/`vand`/`vor`/
//!   `vxor`/`vmul`/`vmadd`/`vmacc`/`vfadd`/`vfsub`/`vfmul`)
//! - Tier-2 Cranelift native AVX2 masked gather lowering (`vpgather{dd,dq,qd,qq}` &
//!   `vgather{dps,dpd,qps,qpd}`, 128-bit & 256-bit)
//! - In-place `CallOtherInline` and RISC-V `csreg` CSR access trampolines
//! - Cross-run [`gndli_jit::PersistentBlockCache`] wiring in [`gndli_jit::JitEngine`]

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use gndli_core::Address;
use gndli_emu::{EmuExit, Emulator, PagePerm, RVV_VLENB, Value};
use gndli_jit::{INTERCEPT_CALLOTHER, JitConfig, JitEngine, JitStats, TierPolicy};
use gndli_sleigh::{CompiledIsa, LanguageRegistry, RegistryLoadOptions};

const CODE_ADDR: u64 = 0x10_000;
const DATA_ADDR: u64 = 0x20_000;
const PAGE_BYTES: u64 = 0x1_000;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn load_isa(id: &str, cspec: &str, hot: bool) -> Arc<CompiledIsa> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
    let mut reg = LanguageRegistry::new();
    assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
    let opts = if hot {
        RegistryLoadOptions::with_hot_isa()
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

fn isa_rv64() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("RISCV:LE:64:default", "gcc", true)))
}

fn isa_a64() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("AARCH64:LE:64:v8A", "default", true)))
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

fn make_jit(t1: u64, t2: u64, enable_t2: bool) -> JitEngine {
    JitEngine::new(JitConfig {
        enable_t1: true,
        enable_t2,
        policy: TierPolicy::Deterministic {
            t1_threshold: t1,
            t2_threshold: t2,
        },
        ..JitConfig::default()
    })
    .expect("jit")
}

fn pack_u32s(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

// ---------------------------------------------------------------------------
// RISC-V / RVV 1.0 encoders
// ---------------------------------------------------------------------------

const fn rv_addi(rd: u32, rs1: u32, imm: i32) -> u32 {
    (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (rd << 7) | 0x13
}

const fn rv_bne(rs1: u32, rs2: u32, off: i32) -> u32 {
    let o = off as u32;
    (((o >> 12) & 1) << 31)
        | (((o >> 5) & 0x3f) << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (0b001 << 12)
        | (((o >> 1) & 0xf) << 8)
        | (((o >> 11) & 1) << 7)
        | 0x63
}

const fn rv_csr(f3: u32, rd: u32, csr: u32, rs1: u32) -> u32 {
    ((csr & 0xfff) << 20) | ((rs1 & 0x1f) << 15) | ((f3 & 7) << 12) | (rd << 7) | 0x73
}

const fn rv_vsetivli(rd: u32, uimm: u32, vtypei: u32) -> u32 {
    (0b11 << 30) | ((vtypei & 0x3ff) << 20) | ((uimm & 0x1f) << 15) | (7 << 12) | (rd << 7) | 0x57
}

const fn rv_opv(f6: u32, vm: bool, vs2: u32, rs1: u32, f3: u32, vd: u32) -> u32 {
    (f6 << 26) | ((vm as u32) << 25) | (vs2 << 20) | (rs1 << 15) | (f3 << 12) | (vd << 7) | 0x57
}

const fn rv_vle(vm: bool, rs1: u32, f3: u32, vd: u32) -> u32 {
    ((vm as u32) << 25) | (rs1 << 15) | (f3 << 12) | (vd << 7) | 0x07
}

const fn rv_vse(vm: bool, rs1: u32, f3: u32, vs3: u32) -> u32 {
    ((vm as u32) << 25) | (rs1 << 15) | (f3 << 12) | (vs3 << 7) | 0x27
}

const fn rv_fadd_d(rd: u32, rs1: u32, rs2: u32) -> u32 {
    (0b0000001 << 25) | (rs2 << 20) | (rs1 << 15) | (rd << 7) | 0x53
}

const RV_EBREAK: u32 = 0x0010_0073;

// ---------------------------------------------------------------------------
// x86-64 AVX2 gather encoder + vector register helpers
// ---------------------------------------------------------------------------

struct GatherEnc {
    opcode: u8,
    w: bool,
    l256: bool,
    dst: u8,
    mask: u8,
    idx: u8,
    base: u8,
    scale_shift: u8,
    disp8: Option<i8>,
}

fn push_avx2_gather(out: &mut Vec<u8>, g: GatherEnc) {
    let r = u8::from((g.dst & 8) == 0);
    let x = u8::from((g.idx & 8) == 0);
    let b = u8::from((g.base & 8) == 0);
    let b1 = (r << 7) | (x << 6) | (b << 5) | 0b00010; // map 0F38
    let vvvv = (!g.mask) & 0x0f;
    let b2 = (u8::from(g.w) << 7) | (vvvv << 3) | (u8::from(g.l256) << 2) | 0b01; // pp=66
    let mod_bits = if g.disp8.is_some() { 0b01 } else { 0b00 };
    let modrm = (mod_bits << 6) | ((g.dst & 7) << 3) | 0b100;
    let sib = ((g.scale_shift & 3) << 6) | ((g.idx & 7) << 3) | (g.base & 7);
    out.extend_from_slice(&[0xc4, b1, b2, g.opcode, modrm, sib]);
    if let Some(d) = g.disp8 {
        out.push(d as u8);
    }
}

fn write_zmm_u64s(emu: &mut Emulator, name: &str, words: &[u64]) {
    let vn = emu.isa_info().registers.varnode_by_name(name).expect(name);
    let mut buf = vec![0u8; vn.size as usize];
    for (i, &w) in words.iter().enumerate() {
        let off = i * 8;
        if off + 8 <= buf.len() {
            buf[off..off + 8].copy_from_slice(&w.to_le_bytes());
        }
    }
    emu.cpu_mut()
        .write_varnode(vn, &Value::from_le_bytes(&buf).expect("vec"))
        .expect("write vec");
}

fn read_zmm_bytes(emu: &Emulator, name: &str) -> Vec<u8> {
    let vn = emu.isa_info().registers.varnode_by_name(name).expect(name);
    emu.cpu()
        .read_varnode(vn)
        .expect(name)
        .as_le_bytes()
        .to_vec()
}

fn fill_rvv_regs(emu: &mut Emulator) {
    for r in 0..32usize {
        for b in 0..RVV_VLENB {
            emu.cpu_mut().rvv.v[r][b] = ((r as u8).wrapping_mul(29))
                .wrapping_add((b as u8).wrapping_mul(7))
                .wrapping_add(3);
        }
    }
}

fn diff_rvv_run(
    label: &str,
    code: &[u8],
    init: impl Fn(&mut Emulator),
    budget: u64,
    strict_fp: bool,
) -> (Emulator, JitStats) {
    let isa = isa_rv64();
    let mut t0 = make_emu(Arc::clone(&isa), code, strict_fp);
    init(&mut t0);
    let e0 = t0.run(budget);

    let mut ej = make_emu(isa, code, strict_fp);
    init(&mut ej);
    let mut jit = make_jit(1, 2, true);
    let ej_exit = jit.run(&mut ej, budget).expect("jit run");
    let stats = *jit.stats();

    assert_eq!(ej_exit, e0, "{label}: exit mismatch");
    assert_eq!(ej.pc(), t0.pc(), "{label}: pc mismatch");
    assert_eq!(ej.icount(), t0.icount(), "{label}: icount mismatch");
    assert_eq!(ej.cpu().rvv.v, t0.cpu().rvv.v, "{label}: rvv.v mismatch");
    assert_eq!(ej.cpu().rvv.vl, t0.cpu().rvv.vl, "{label}: rvv.vl mismatch");
    assert_eq!(
        ej.cpu().rvv.vtype,
        t0.cpu().rvv.vtype,
        "{label}: rvv.vtype mismatch"
    );
    assert_eq!(
        ej.cpu().rvv.vstart,
        t0.cpu().rvv.vstart,
        "{label}: rvv.vstart mismatch"
    );
    assert_eq!(
        ej.cpu().fp.flags,
        t0.cpu().fp.flags,
        "{label}: fp.flags mismatch"
    );
    for r in ["a0", "a1", "a2", "a3", "t0", "t1"] {
        assert_eq!(
            ej.get_reg(r).expect(r),
            t0.get_reg(r).expect(r),
            "{label}: reg {r} mismatch"
        );
    }
    let sp = ej.isa_info().default_space;
    let mut b0 = [0u8; 256];
    let mut bj = [0u8; 256];
    t0.mmu_mut()
        .read_bytes(Address::new(sp, DATA_ADDR), &mut b0)
        .expect("read t0");
    ej.mmu_mut()
        .read_bytes(Address::new(sp, DATA_ADDR), &mut bj)
        .expect("read ej");
    assert_eq!(bj, b0, "{label}: RAM mismatch");
    assert!(jit.check_no_rwx().is_empty(), "{label}: RWX detected");
    (ej, stats)
}

// 1. RVV 1.0 Tier-2 native 128-bit SIMD parity + promotion across all ops & SEWs

#[test]
fn rvv_tier2_all_ops_all_sews_parity_and_hot_promotion() {
    let sew_configs: &[(u32, u32, u32)] = &[
        (0, 16, 0), // e8,  vlmax=16, vle8/vse8 f3=0
        (1, 8, 5),  // e16, vlmax=8,  vle16/vse16 f3=5
        (2, 4, 6),  // e32, vlmax=4,  vle32/vse32 f3=6
        (3, 2, 7),  // e64, vlmax=2,  vle64/vse64 f3=7
    ];
    for &(sew_enc, vlmax, ls_f3) in sew_configs {
        // Loop (16 iterations): vle, vadd.vv/vx/vi, vsub.vv/vx, vand/vor/vxor .vv/.vx/.vi,
        // vmul.vv/vx, vmadd.vv, vmacc.vv, aliasing vd==vs2 & vd==vs1, vse.
        let mut words = vec![
            rv_vsetivli(0, vlmax, sew_enc << 3), // LMUL=1, full vl=vlmax
        ];
        let loop_start = words.len();
        words.extend_from_slice(&[
            rv_vle(true, 10, ls_f3, 1),        // vle*.v v1, (a0)
            rv_vle(true, 11, ls_f3, 2),        // vle*.v v2, (a1)
            rv_opv(0x00, true, 1, 2, 0, 3),    // vadd.vv v3, v1, v2
            rv_opv(0x00, true, 3, 12, 4, 3),   // vadd.vx v3, v3, a2 (alias vd==vs2)
            rv_opv(0x00, true, 3, 0x1d, 3, 4), // vadd.vi v4, v3, -3
            rv_opv(0x02, true, 4, 1, 0, 5),    // vsub.vv v5, v4, v1
            rv_opv(0x02, true, 5, 12, 4, 5),   // vsub.vx v5, v5, a2
            rv_opv(0x09, true, 5, 2, 0, 6),    // vand.vv v6, v5, v2
            rv_opv(0x09, true, 6, 12, 4, 6),   // vand.vx v6, v6, a2
            rv_opv(0x09, true, 6, 0x0f, 3, 6), // vand.vi v6, v6, 15
            rv_opv(0x0a, true, 6, 1, 0, 7),    // vor.vv v7, v6, v1
            rv_opv(0x0a, true, 7, 12, 4, 7),   // vor.vx v7, v7, a2
            rv_opv(0x0a, true, 7, 0x15, 3, 7), // vor.vi v7, v7, -11
            rv_opv(0x0b, true, 7, 2, 0, 8),    // vxor.vv v8, v7, v2
            rv_opv(0x0b, true, 8, 12, 4, 8),   // vxor.vx v8, v8, a2
            rv_opv(0x0b, true, 8, 0x07, 3, 8), // vxor.vi v8, v8, 7
            rv_opv(0x25, true, 8, 1, 2, 9),    // vmul.vv v9, v8, v1
            rv_opv(0x29, true, 1, 2, 2, 9),    // vmadd.vv v9, v2, v1 (v9 = v9*v2 + v1)
            rv_opv(0x2d, true, 1, 2, 2, 9),    // vmacc.vv v9, v2, v1 (v9 = v9 + v2*v1)
            rv_opv(0x00, true, 2, 9, 0, 9),    // vadd.vv v9, v2, v9 (alias vd==vs1)
            rv_vse(true, 13, ls_f3, 9),        // vse*.v v9, (a3)
            rv_addi(12, 12, 3),                // a2 += 3
            rv_addi(5, 5, -1),                 // t0 -= 1
        ]);
        let back_off = -(((words.len() - loop_start) as i32) * 4);
        words.push(rv_bne(5, 0, back_off));
        words.push(RV_EBREAK);
        let code = pack_u32s(&words);

        let (_ej, stats) = diff_rvv_run(
            &format!("rvv_int_sew{sew_enc}"),
            &code,
            |e| {
                let sp = e.isa_info().default_space;
                let mut mem = [0u8; 64];
                for (i, slot) in mem.iter_mut().enumerate() {
                    *slot = (i as u8).wrapping_mul(37).wrapping_add(11);
                }
                e.mmu_mut()
                    .write_bytes_raw(Address::new(sp, DATA_ADDR), &mem, true)
                    .expect("init ram");
                fill_rvv_regs(e);
                e.set_reg("a0", u128::from(DATA_ADDR)).expect("a0");
                e.set_reg("a1", u128::from(DATA_ADDR + 16)).expect("a1");
                e.set_reg("a2", 0x0123_4567_89ab_cdefu128).expect("a2");
                e.set_reg("a3", u128::from(DATA_ADDR + 32)).expect("a3");
                e.set_reg("t0", 32).expect("t0");
            },
            10_000,
            true,
        );
        assert_eq!(
            _ej.pc().offset,
            CODE_ADDR + ((words.len() - 1) * 4) as u64,
            "sew={sew_enc}: did not reach ebreak (icount={})",
            _ej.icount()
        );
        assert!(
            stats.tier2_insns > 100,
            "sew={sew_enc}: expected Tier-2 RVV promotion, got {stats:?}"
        );
        assert_eq!(
            stats.bailouts, 0,
            "sew={sew_enc}: expected zero bailouts, got {stats:?}"
        );
    }

    // Floating-point RVV ops (`vfadd.vv`, `vfsub.vv`, `vfmul.vv`) for SEW=32 and SEW=64,
    // including NaN canonicalization (`0x7fc0_0000` / `0x7ff8_0000_0000_0000`) and signed zeros.
    for &(sew_enc, vlmax) in &[(2u32, 4u32), (3, 2)] {
        let mut words = vec![rv_vsetivli(0, vlmax, sew_enc << 3)];
        let loop_start = words.len();
        words.extend_from_slice(&[
            rv_opv(0x00, true, 1, 2, 1, 3), // vfadd.vv v3, v1, v2
            rv_opv(0x02, true, 3, 4, 1, 5), // vfsub.vv v5, v3, v4
            rv_opv(0x24, true, 5, 2, 1, 1), // vfmul.vv v1, v5, v2
            rv_opv(0x00, true, 6, 7, 1, 8), // vfadd.vv v8, v6, v7 (NaN/signed-zero lane test)
            rv_addi(5, 5, -1),
        ]);
        let back_off = -(((words.len() - loop_start) as i32) * 4);
        words.push(rv_bne(5, 0, back_off));
        words.push(RV_EBREAK);
        let code = pack_u32s(&words);

        let (_ej, stats) = diff_rvv_run(
            &format!("rvv_fp_sew{sew_enc}"),
            &code,
            |e| {
                if sew_enc == 2 {
                    let s1: [f32; 4] = [1.5, -2.25, 0.0, 10.0];
                    let s2: [f32; 4] = [0.5, 1.25, -0.0, 0.25];
                    let s4: [f32; 4] = [0.25, 0.5, 0.0, 1.0];
                    let s6: [u32; 4] = [0x7fc1_2345, 0x8000_0000, 0x7f80_0000, 0x3f80_0000];
                    let s7: [u32; 4] = [0x3f80_0000, 0x8000_0000, 0xff80_0000, 0x7f80_0001];
                    for i in 0..4 {
                        e.cpu_mut().rvv.v[1][i * 4..i * 4 + 4]
                            .copy_from_slice(&s1[i].to_bits().to_le_bytes());
                        e.cpu_mut().rvv.v[2][i * 4..i * 4 + 4]
                            .copy_from_slice(&s2[i].to_bits().to_le_bytes());
                        e.cpu_mut().rvv.v[4][i * 4..i * 4 + 4]
                            .copy_from_slice(&s4[i].to_bits().to_le_bytes());
                        e.cpu_mut().rvv.v[6][i * 4..i * 4 + 4]
                            .copy_from_slice(&s6[i].to_le_bytes());
                        e.cpu_mut().rvv.v[7][i * 4..i * 4 + 4]
                            .copy_from_slice(&s7[i].to_le_bytes());
                    }
                } else {
                    let d1: [f64; 2] = [1.5, -3.25];
                    let d2: [f64; 2] = [0.5, 1.25];
                    let d4: [f64; 2] = [0.125, 0.75];
                    let d6: [u64; 2] = [0x7ff8_1234_5678_9abc, 0x8000_0000_0000_0000];
                    let d7: [u64; 2] = [0x3ff0_0000_0000_0000, 0x8000_0000_0000_0000];
                    for i in 0..2 {
                        e.cpu_mut().rvv.v[1][i * 8..i * 8 + 8]
                            .copy_from_slice(&d1[i].to_bits().to_le_bytes());
                        e.cpu_mut().rvv.v[2][i * 8..i * 8 + 8]
                            .copy_from_slice(&d2[i].to_bits().to_le_bytes());
                        e.cpu_mut().rvv.v[4][i * 8..i * 8 + 8]
                            .copy_from_slice(&d4[i].to_bits().to_le_bytes());
                        e.cpu_mut().rvv.v[6][i * 8..i * 8 + 8]
                            .copy_from_slice(&d6[i].to_le_bytes());
                        e.cpu_mut().rvv.v[7][i * 8..i * 8 + 8]
                            .copy_from_slice(&d7[i].to_le_bytes());
                    }
                }
                e.set_reg("t0", 32).expect("t0");
            },
            10_000,
            true,
        );
        assert_eq!(
            _ej.pc().offset,
            CODE_ADDR + ((words.len() - 1) * 4) as u64,
            "fp sew={sew_enc}: did not reach ebreak (icount={})",
            _ej.icount()
        );
        assert!(
            stats.tier2_insns > 40,
            "fp sew={sew_enc}: expected Tier-2 RVV FP promotion, got {stats:?}"
        );
        assert_eq!(
            stats.bailouts, 0,
            "fp sew={sew_enc}: expected zero bailouts, got {stats:?}"
        );
    }
}

// 2. RVV 1.0 dynamic guards (vl != vlmax, LMUL=2, masked, fault atomicity, mixed FP)

#[test]
fn rvv_tier2_dynamic_bailouts_and_fault_atomicity() {
    // (a) Partial vl (`vl = 1` with `e64`, `vlmax = 2`): upper lane MUST stay untouched.
    let partial_code = pack_u32s(&[
        rv_vsetivli(0, 1, 3 << 3),      // e64, m1, vl=1 (non-full!)
        rv_opv(0x00, true, 1, 2, 0, 3), // vadd.vv v3, v1, v2
        rv_addi(5, 5, -1),
        rv_bne(5, 0, -12),
        RV_EBREAK,
    ]);
    diff_rvv_run(
        "rvv_partial_vl",
        &partial_code,
        |e| {
            fill_rvv_regs(e);
            e.set_reg("t0", 6).expect("t0");
        },
        1_000,
        true,
    );

    // (b) LMUL=2 (`vtypei = (3 << 3) | 1`, `vl = 4`).
    let lmul2_code = pack_u32s(&[
        rv_vsetivli(0, 4, (3 << 3) | 1),
        rv_opv(0x00, true, 2, 4, 0, 6),
        rv_addi(5, 5, -1),
        rv_bne(5, 0, -12),
        RV_EBREAK,
    ]);
    diff_rvv_run(
        "rvv_lmul2",
        &lmul2_code,
        |e| {
            fill_rvv_regs(e);
            e.set_reg("t0", 6).expect("t0");
        },
        1_000,
        true,
    );

    // (c) Masked (`vm = 0`) vadd.vv.
    let masked_code = pack_u32s(&[
        rv_vsetivli(0, 4, 2 << 3),
        rv_opv(0x00, false, 1, 2, 0, 3),
        rv_addi(5, 5, -1),
        rv_bne(5, 0, -12),
        RV_EBREAK,
    ]);
    diff_rvv_run(
        "rvv_masked",
        &masked_code,
        |e| {
            fill_rvv_regs(e);
            e.cpu_mut().rvv.v[0][0] = 0b0101;
            e.set_reg("t0", 6).expect("t0");
        },
        1_000,
        true,
    );

    // (d) Page-faulting `vle64.v` straddling mapped -> unmapped boundary (`DATA_ADDR + 0xFF8`):
    //     First 5 iterations succeed at `DATA_ADDR`, 6th iteration switches `a0` to `DATA_ADDR + 0xFF8`
    //     (so Tier-2 compiled code executes the faulting `vle64.v` and must NOT partially overwrite `v3`).
    let fault_load_code = pack_u32s(&[
        rv_vsetivli(0, 2, 3 << 3),
        rv_vle(true, 10, 7, 3), // vle64.v v3, (a0)
        rv_addi(10, 10, 0x332), // advance a0 -> hits 0x20FF8 on iteration 6
        rv_addi(5, 5, -1),
        rv_bne(5, 0, -12),
        RV_EBREAK,
    ]);
    let (ej_fl, stats_fl) = diff_rvv_run(
        "rvv_vle_fault_atomicity",
        &fault_load_code,
        |e| {
            fill_rvv_regs(e);
            e.set_reg("a0", u128::from(DATA_ADDR + 0x066)).expect("a0");
            e.set_reg("t0", 8).expect("t0");
        },
        1_000,
        true,
    );
    assert!(matches!(ej_fl.pc().offset, x if x == CODE_ADDR + 4));
    assert!(stats_fl.tier2_insns > 0);

    // (e) Mixed scalar strict-FP (`fadd.d`) + RVV `vfadd.vv` in the same loop: exact `FpFlags`.
    let mixed_fp_code = pack_u32s(&[
        rv_vsetivli(0, 2, 3 << 3),
        rv_fadd_d(1, 2, 3), // fadd.d f1, f2, f3 (1.0 + 1e-16 -> INEXACT)
        rv_opv(0x00, true, 1, 2, 1, 3), // vfadd.vv v3, v1, v2
        rv_addi(5, 5, -1),
        rv_bne(5, 0, -12),
        RV_EBREAK,
    ]);
    diff_rvv_run(
        "rvv_mixed_strict_fp",
        &mixed_fp_code,
        |e| {
            fill_rvv_regs(e);
            e.set_reg("ft2", u128::from(1.0f64.to_bits())).expect("ft2");
            e.set_reg("ft3", u128::from(1e-16f64.to_bits()))
                .expect("ft3");
            e.set_reg("t0", 16).expect("t0");
        },
        1_000,
        true,
    );
}

// 3. AVX2 Gather Tier-2 native lowering parity across all 8 ops (128b & 256b)

#[test]
fn avx2_gather_tier2_all_8_ops_parity_and_hot_promotion() {
    let isa = isa_x64();
    type GatherCase = (&'static str, u8, bool, bool, u8, Option<i8>);
    let specs: &[GatherCase] = &[
        ("vpgatherdd_128", 0x90, false, false, 2, Some(8)),
        ("vpgatherdd_256", 0x90, false, true, 2, None),
        ("vpgatherdq_128", 0x90, true, false, 3, None),
        ("vpgatherdq_256", 0x90, true, true, 3, Some(16)),
        ("vpgatherqd_128", 0x91, false, false, 2, None),
        ("vpgatherqd_256", 0x91, false, true, 2, Some(8)),
        ("vpgatherqq_128", 0x91, true, false, 3, None),
        ("vpgatherqq_256", 0x91, true, true, 3, None),
        ("vgatherdps_128", 0x92, false, false, 2, None),
        ("vgatherdps_256", 0x92, false, true, 2, Some(4)),
        ("vgatherdpd_128", 0x92, true, false, 3, None),
        ("vgatherdpd_256", 0x92, true, true, 3, None),
        ("vgatherqps_128", 0x93, false, false, 2, None),
        ("vgatherqps_256", 0x93, false, true, 2, None),
        ("vgatherqpd_128", 0x93, true, false, 3, Some(8)),
        ("vgatherqpd_256", 0x93, true, true, 3, None),
    ];

    for &(name, opcode, w, l256, scale_shift, disp8) in specs {
        // Loop 12 times: reload mask ymm2 from ymm5 (`vmovdqa ymm2, ymm5`), run gather
        // `dst=0, mask=2, idx=1, base=rdi(7)`, decrement rcx, jnz loop, hlt.
        let mut code = Vec::new();
        // vmovdqa ymm2, ymm5: C5 FD 6F D5
        let loop_start = code.len();
        code.extend_from_slice(&[0xc5, 0xfd, 0x6f, 0xd5]);
        push_avx2_gather(
            &mut code,
            GatherEnc {
                opcode,
                w,
                l256,
                dst: 0,
                mask: 2,
                idx: 1,
                base: 7, // rdi
                scale_shift,
                disp8,
            },
        );
        // dec rcx (48 FF C9); jnz loop_start (75 rel8)
        code.extend_from_slice(&[0x48, 0xff, 0xc9]);
        let rel = (loop_start as isize) - ((code.len() + 2) as isize);
        code.extend_from_slice(&[0x75, rel as i8 as u8, 0xf4]); // hlt

        let init = |e: &mut Emulator| {
            let sp = e.isa_info().default_space;
            for i in 0u64..128 {
                let val = 0x1000_0000_0000_0000u64
                    .wrapping_add(i.wrapping_mul(0x0101_0001))
                    .wrapping_add(0x42);
                e.mmu_mut()
                    .write_bytes_raw(
                        Address::new(sp, DATA_ADDR + i * 8),
                        &val.to_le_bytes(),
                        true,
                    )
                    .expect("init data");
            }
            e.set_reg("RDI", u128::from(DATA_ADDR + 256)).expect("rdi");
            e.set_reg("RCX", 12).expect("rcx");
            // Pre-populate dirty upper bits across full ZMM0 / ZMM2 / ZMM5 to verify exact zeroing.
            write_zmm_u64s(
                e,
                "ZMM0",
                &[
                    0xaaaa_1111_bbbb_2222,
                    0xcccc_3333_dddd_4444,
                    0xeeee_5555_ffff_6666,
                    0x1234_5678_9abc_def0,
                    0xdead_beef_cafe_babe,
                    0xdead_beef_cafe_babe,
                    0xdead_beef_cafe_babe,
                    0xdead_beef_cafe_babe,
                ],
            );
            // Signed negative & positive indices in ZMM1 (valid for both 32-bit and 64-bit indices).
            let i32_lanes = [
                (-4i32) as u32,
                3,
                (-1i32) as u32,
                7,
                2,
                (-2i32) as u32,
                5,
                0,
            ];
            let i64_lanes = [(-3i64) as u64, 5, (-2i64) as u64, 9];
            if opcode == 0x91 || opcode == 0x93 {
                write_zmm_u64s(e, "ZMM1", &i64_lanes);
            } else {
                let packed: Vec<u64> = i32_lanes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u64::from(c[0]) | (u64::from(c[1]) << 32))
                    .collect();
                write_zmm_u64s(e, "ZMM1", &packed);
            }
            // Mixed active/inactive sign bits in mask template ZMM5.
            write_zmm_u64s(
                e,
                "ZMM5",
                &[
                    0x8000_0000_0000_0000,
                    0x0000_0000_8000_0000,
                    0x8000_0000_8000_0000,
                    0x0000_0000_0000_0000,
                    0xffff_ffff_ffff_ffff,
                    0xffff_ffff_ffff_ffff,
                    0xffff_ffff_ffff_ffff,
                    0xffff_ffff_ffff_ffff,
                ],
            );
        };

        let mut t0 = make_emu(Arc::clone(&isa), &code, true);
        init(&mut t0);
        let e0 = t0.run(10_000);

        let mut ej = make_emu(Arc::clone(&isa), &code, true);
        init(&mut ej);
        let gather_pc = Address::new(ej.isa_info().default_space, CODE_ADDR + 4);
        let cw0 = ej.context().words[0];
        let mut jit = make_jit(1, 2, true);
        let diag = jit.diagnose_inst_lowering(&mut ej, gather_pc, cw0);
        assert!(
            diag.contains("avx_gather"),
            "{name}: expected native OptOp::AvxGather lowering, got {diag}"
        );
        let ej_exit = jit.run(&mut ej, 10_000).expect("jit");
        let stats = *jit.stats();

        assert_eq!(ej_exit, e0, "{name}: exit mismatch");
        assert_eq!(ej.pc(), t0.pc(), "{name}: pc mismatch");
        assert_eq!(ej.icount(), t0.icount(), "{name}: icount mismatch");
        assert_eq!(
            read_zmm_bytes(&ej, "ZMM0"),
            read_zmm_bytes(&t0, "ZMM0"),
            "{name}: ZMM0 dst mismatch"
        );
        assert_eq!(
            read_zmm_bytes(&ej, "ZMM2"),
            read_zmm_bytes(&t0, "ZMM2"),
            "{name}: ZMM2 mask mismatch"
        );
        assert!(
            stats.tier2_insns > 10,
            "{name}: expected Tier-2 gather promotion, got {stats:?}"
        );
        assert_eq!(
            stats.bailouts, 0,
            "{name}: expected zero bailouts, got {stats:?}"
        );
        assert!(jit.check_no_rwx().is_empty(), "{name}: RWX detected");
    }
}

// 4. AVX2 Gather `#UD` overlap, page-fault atomicity, and watchpoint atomicity

#[test]
fn avx2_gather_tier2_ud_overlap_fault_and_watchpoint_atomicity() {
    let isa = isa_x64();

    // (a) Page fault on lane 2 (after lanes 0 and 1 succeed!): ZERO partial commit to dst or mask.
    let mut fault_code = Vec::new();
    let loop_start = fault_code.len();
    fault_code.extend_from_slice(&[0xc5, 0xfd, 0x6f, 0xd5]); // vmovdqa ymm2, ymm5
    push_avx2_gather(
        &mut fault_code,
        GatherEnc {
            opcode: 0x91, // vpgatherqq ymm0, [rdi + ymm1*8], ymm2
            w: true,
            l256: true,
            dst: 0,
            mask: 2,
            idx: 1,
            base: 7,
            scale_shift: 3,
            disp8: None,
        },
    );
    // add rdi, 0x400 (48 81 C7 00 04 00 00) -> 4th iteration puts lane 2 out of mapped page!
    fault_code.extend_from_slice(&[0x48, 0x81, 0xc7, 0x00, 0x04, 0x00, 0x00]);
    fault_code.extend_from_slice(&[0x48, 0xff, 0xc9]); // dec rcx
    let rel = (loop_start as isize) - ((fault_code.len() + 2) as isize);
    fault_code.extend_from_slice(&[0x75, rel as i8 as u8, 0xf4]);

    let init_fault = |e: &mut Emulator| {
        e.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
        e.set_reg("RCX", 8).expect("rcx");
        write_zmm_u64s(e, "ZMM0", &[0x1111, 0x2222, 0x3333, 0x4444]);
        // Lane 0: +0, Lane 1: +8, Lane 2: +0x800 (unmapped once RDI = DATA_ADDR + 0x800!)
        write_zmm_u64s(e, "ZMM1", &[0, 1, 256, 2]);
        write_zmm_u64s(e, "ZMM5", &[u64::MAX, u64::MAX, u64::MAX, u64::MAX]);
    };

    let mut t0 = make_emu(Arc::clone(&isa), &fault_code, true);
    init_fault(&mut t0);
    let e0 = t0.run(1_000);

    let mut ej = make_emu(Arc::clone(&isa), &fault_code, true);
    init_fault(&mut ej);
    let mut jit = make_jit(1, 2, true);
    let ej_exit = jit.run(&mut ej, 1_000).expect("jit");
    assert!(matches!(e0, EmuExit::MemFault { .. }));
    assert_eq!(ej_exit, e0, "gather fault exit mismatch");
    assert_eq!(ej.pc(), t0.pc(), "gather fault pc mismatch");
    assert_eq!(
        read_zmm_bytes(&ej, "ZMM0"),
        read_zmm_bytes(&t0, "ZMM0"),
        "gather fault must not partially commit ZMM0"
    );
    assert_eq!(
        read_zmm_bytes(&ej, "ZMM2"),
        read_zmm_bytes(&t0, "ZMM2"),
        "gather fault must not partially zero ZMM2"
    );
    assert!(jit.stats().tier2_insns > 0);

    // (b) Read watchpoint on lane 1 (after lane 0 succeeds!): exact Watchpoint + zero partial commit.
    let mut wp_code = Vec::new();
    let wp_loop = wp_code.len();
    wp_code.extend_from_slice(&[0xc5, 0xfd, 0x6f, 0xd5]);
    push_avx2_gather(
        &mut wp_code,
        GatherEnc {
            opcode: 0x91,
            w: true,
            l256: true,
            dst: 0,
            mask: 2,
            idx: 1,
            base: 7,
            scale_shift: 3,
            disp8: None,
        },
    );
    wp_code.extend_from_slice(&[0x48, 0x83, 0xc7, 0x20]); // add rdi, 32
    wp_code.extend_from_slice(&[0x48, 0xff, 0xc9]);
    let wrel = (wp_loop as isize) - ((wp_code.len() + 2) as isize);
    wp_code.extend_from_slice(&[0x75, wrel as i8 as u8, 0xf4]);

    let init_wp = |e: &mut Emulator| {
        let sp = e.isa_info().default_space;
        e.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
        e.set_reg("RCX", 8).expect("rcx");
        write_zmm_u64s(e, "ZMM0", &[0x9991, 0x9992, 0x9993, 0x9994]);
        write_zmm_u64s(e, "ZMM1", &[0, 1, 2, 3]);
        write_zmm_u64s(e, "ZMM5", &[u64::MAX, u64::MAX, u64::MAX, u64::MAX]);
        // Watch lane 1 on the 5th iteration: DATA_ADDR + 4*32 + 8 = DATA_ADDR + 136.
        e.mmu_mut()
            .set_watchpoint(Address::new(sp, DATA_ADDR + 136), 8, true, false, true)
            .expect("wp");
    };
    let mut t0w = make_emu(Arc::clone(&isa), &wp_code, true);
    init_wp(&mut t0w);
    let e0w = t0w.run(1_000);

    let mut ejw = make_emu(Arc::clone(&isa), &wp_code, true);
    init_wp(&mut ejw);
    let mut jitw = make_jit(1, 2, true);
    let ejw_exit = jitw.run(&mut ejw, 1_000).expect("jit wp");
    assert!(matches!(e0w, EmuExit::Watchpoint { .. }));
    assert_eq!(ejw_exit, e0w, "gather watchpoint exit mismatch");
    assert_eq!(ejw.pc(), t0w.pc(), "gather watchpoint pc mismatch");
    assert_eq!(read_zmm_bytes(&ejw, "ZMM0"), read_zmm_bytes(&t0w, "ZMM0"));
    assert_eq!(read_zmm_bytes(&ejw, "ZMM2"), read_zmm_bytes(&t0w, "ZMM2"));

    // (c) `#UD` overlapping dst == mask bails cleanly to Tier-0.
    let mut ud_code = Vec::new();
    push_avx2_gather(
        &mut ud_code,
        GatherEnc {
            opcode: 0x91,
            w: true,
            l256: true,
            dst: 0,
            mask: 0, // illegal overlap!
            idx: 1,
            base: 7,
            scale_shift: 3,
            disp8: None,
        },
    );
    ud_code.push(0xf4);
    let mut t0u = make_emu(Arc::clone(&isa), &ud_code, true);
    t0u.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
    let e0u = t0u.run(10);

    let mut eju = make_emu(isa, &ud_code, true);
    eju.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
    let mut jitu = make_jit(1, 2, true);
    let eju_exit = jitu.run(&mut eju, 10).expect("jit ud");
    assert_eq!(eju_exit, e0u);
    assert!(matches!(eju_exit, EmuExit::HostTrap(_)));
}

// 5. Deliverable 1: In-place RISC-V `csreg` & AArch64 `CallOtherInline` parity

#[test]
fn sysop_inline_callother_and_riscv_csreg_parity() {
    // (a) RISC-V `csrrw`/`csrrs`/`csrrc`/`csrrsi`/`csrrci` on `sscratch` (0x140) in hot loop.
    let csr_code = pack_u32s(&[
        rv_csr(1, 10, 0x140, 11), // csrrw a0, sscratch, a1
        rv_csr(6, 12, 0x140, 5),  // csrrsi a2, sscratch, 5
        rv_csr(7, 13, 0x140, 1),  // csrrci a3, sscratch, 1
        rv_csr(2, 11, 0x140, 10), // csrrs a1, sscratch, a0
        rv_csr(3, 0, 0x140, 12),  // csrrc x0, sscratch, a2
        rv_addi(11, 11, 7),
        rv_addi(5, 5, -1),
        rv_bne(5, 0, -28),
        RV_EBREAK,
    ]);
    let (_ej, stats) = diff_rvv_run(
        "riscv_csreg_inline",
        &csr_code,
        |e| {
            let csreg = e.isa_info().space_by_name("csreg").expect("csreg").id;
            e.mmu_mut()
                .map_range(
                    Address::new(csreg, 0),
                    0x8000,
                    PagePerm::RW | PagePerm::INIT,
                )
                .expect("map csreg");
            e.set_reg("a1", 0x1234_5678).expect("a1");
            e.set_reg("t0", 64).expect("t0");
        },
        10_000,
        true,
    );
    assert_eq!(
        _ej.pc().offset,
        CODE_ADDR + 32,
        "riscv_csreg_inline: did not reach ebreak (icount={})",
        _ej.icount()
    );
    assert!(
        stats.tier2_insns > 50,
        "expected Tier-2 inline csreg promotion, got {stats:?}"
    );
    assert_eq!(
        stats.bailouts, 0,
        "expected zero bailouts on inline csreg loop, got {stats:?}"
    );

    // (b) AArch64 `mrs x0, cntvct_el0` + `isb` in-place `CallOtherInline` loop.
    //     0xD53B_E040 = mrs x0, cntvct_el0; 0xD503_3FDF = isb;
    //     0x8B00_0021 = add x1, x1, x0; 0xF100_0442 = subs x2, x2, #1;
    //     0x54FF_FF81 = b.ne -16; 0xD420_0000 = brk #0
    let a64_code = pack_u32s(&[
        0xd53b_e040,
        0xd503_3fdf,
        0x8b00_0021,
        0xf100_0442,
        0x54ff_ff81,
        0xd420_0000,
    ]);
    let isa = isa_a64();
    let mut t0 = make_emu(Arc::clone(&isa), &a64_code, true);
    t0.set_reg("x2", 16).expect("x2");
    let e0 = t0.run(10_000);

    let mut ej = make_emu(isa, &a64_code, true);
    ej.set_reg("x2", 16).expect("x2");
    let mut jit = make_jit(1, 2, true);
    let ej_exit = jit.run(&mut ej, 10_000).expect("a64 jit");
    let a64_stats = *jit.stats();
    assert_eq!(ej_exit, e0);
    assert_eq!(ej.pc(), t0.pc());
    assert_eq!(ej.icount(), t0.icount());
    assert_eq!(ej.get_reg("x0").expect("x0"), t0.get_reg("x0").expect("x0"));
    assert_eq!(ej.get_reg("x1").expect("x1"), t0.get_reg("x1").expect("x1"));
    assert_eq!(a64_stats.bailouts, 0, "expected 0 bailouts: {a64_stats:?}");
    assert!(a64_stats.tier2_insns > 30, "expected T2: {a64_stats:?}");
}

// 6. Deliverable 4: PersistentBlockCache end-to-end through JitEngine

#[test]
fn persistent_block_cache_jit_engine_end_to_end() {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gndli_w21_engine_blkcache_{}_{seq}",
        std::process::id()
    ));
    if dir.exists() {
        fs::remove_dir_all(&dir).expect("clean prior dir");
    }

    let code = pack_u32s(&[
        rv_addi(10, 10, 3),
        rv_addi(11, 11, 5),
        rv_addi(5, 5, -1),
        rv_bne(5, 0, -12),
        RV_EBREAK,
    ]);
    let isa = isa_rv64();

    // Run 1 (cold): populates persistent block cache on disk.
    let expected_a0;
    let expected_a1;
    {
        let mut emu = make_emu(Arc::clone(&isa), &code, true);
        emu.set_reg("t0", 10).expect("t0");
        let mut jit = make_jit(1, 100, false);
        jit.set_block_cache_dir(&dir).expect("set cache dir");
        assert!(matches!(
            jit.run(&mut emu, 1_000).expect("cold run"),
            EmuExit::Breakpoint(_) | EmuExit::HostTrap(_) | EmuExit::StepLimit
        ));
        let flushed = jit.flush_block_cache().expect("flush");
        assert!(flushed >= 1);
        assert!(jit.block_cache_stats().inserts >= 1);
        expected_a0 = emu.get_reg("a0").expect("a0");
        expected_a1 = emu.get_reg("a1").expect("a1");
    }

    // Run 2 (warm): fresh JitEngine loads cached OptBlock directly from disk.
    {
        let mut emu = make_emu(Arc::clone(&isa), &code, true);
        emu.set_reg("t0", 10).expect("t0");
        let mut jit = make_jit(1, 100, false);
        jit.set_block_cache_dir(&dir).expect("set cache dir");
        let warm_exit = jit.run(&mut emu, 1_000).expect("warm run");
        assert!(matches!(
            warm_exit,
            EmuExit::Breakpoint(_) | EmuExit::HostTrap(_) | EmuExit::StepLimit
        ));
        assert!(
            jit.block_cache_stats().hits >= 1,
            "expected warm persistent block cache hit, got {:?}",
            jit.block_cache_stats()
        );
        assert_eq!(emu.get_reg("a0").expect("a0"), expected_a0);
        assert_eq!(emu.get_reg("a1").expect("a1"), expected_a1);
    }

    // Run 3 (mutated code at same PC): content BLAKE3 mismatch causes clean re-lift!
    let mutated = pack_u32s(&[
        rv_addi(10, 10, 9),
        rv_addi(11, 11, 5),
        rv_addi(5, 5, -1),
        rv_bne(5, 0, -12),
        RV_EBREAK,
    ]);
    {
        let mut emu = make_emu(isa, &mutated, true);
        emu.set_reg("t0", 10).expect("t0");
        let mut jit = make_jit(1, 100, false);
        jit.set_block_cache_dir(&dir).expect("set cache dir");
        let mut_exit = jit.run(&mut emu, 1_000).expect("mutated run");
        assert!(matches!(
            mut_exit,
            EmuExit::Breakpoint(_) | EmuExit::HostTrap(_) | EmuExit::StepLimit
        ));
        assert_eq!(jit.block_cache_stats().hits, 0);
        assert!(jit.block_cache_stats().misses >= 1);
        assert_eq!(emu.get_reg("a0").expect("a0"), 90);
    }

    fs::remove_dir_all(&dir).expect("cleanup cache dir");
}

// 7. Tight-loop before-vs-after benchmarks (RVV 1.0 & AVX2 gathers)

#[test]
#[ignore = "throughput benchmark; run explicitly with --release -- --ignored --nocapture"]
fn bench_w21_rvv_and_avx2_gather_throughput() {
    const ITERS: u64 = 200_000;

    // --- RVV 1.0 benchmarks (baseline: INTERCEPT_CALLOTHER -> Tier-0 RVV; after: Tier-2 SIMD) ---
    let rvv_cases: &[(&str, Vec<u32>)] = &[
        (
            "rvv_vadd_vv_e64",
            vec![
                rv_vsetivli(0, 2, 3 << 3),
                rv_opv(0x00, true, 1, 2, 0, 1), // vadd.vv v1, v1, v2
                rv_opv(0x00, true, 1, 2, 0, 1),
                rv_opv(0x00, true, 1, 2, 0, 1),
                rv_opv(0x00, true, 1, 2, 0, 1),
                rv_addi(5, 5, -1),
                rv_bne(5, 0, -20),
                RV_EBREAK,
            ],
        ),
        (
            "rvv_vfadd_vv_e64",
            vec![
                rv_vsetivli(0, 2, 3 << 3),
                rv_opv(0x00, true, 1, 2, 1, 1), // vfadd.vv v1, v1, v2
                rv_opv(0x00, true, 1, 2, 1, 1),
                rv_opv(0x00, true, 1, 2, 1, 1),
                rv_opv(0x00, true, 1, 2, 1, 1),
                rv_addi(5, 5, -1),
                rv_bne(5, 0, -20),
                RV_EBREAK,
            ],
        ),
        (
            "rvv_vle64_vse64",
            vec![
                rv_vsetivli(0, 2, 3 << 3),
                rv_vle(true, 10, 7, 1),         // vle64.v v1, (a0)
                rv_opv(0x00, true, 1, 2, 0, 1), // vadd.vv v1, v1, v2
                rv_vse(true, 10, 7, 1),         // vse64.v v1, (a0)
                rv_addi(5, 5, -1),
                rv_bne(5, 0, -16),
                RV_EBREAK,
            ],
        ),
    ];

    let rv_isa = isa_rv64();
    for (label, words) in rvv_cases {
        let code = pack_u32s(words);
        let setup = |e: &mut Emulator| {
            let sp = e.isa_info().default_space;
            let init_d: [f64; 2] = [1.25, 2.5];
            let mut bytes = [0u8; 16];
            bytes[0..8].copy_from_slice(&init_d[0].to_bits().to_le_bytes());
            bytes[8..16].copy_from_slice(&init_d[1].to_bits().to_le_bytes());
            e.mmu_mut()
                .write_bytes_raw(Address::new(sp, DATA_ADDR), &bytes, true)
                .expect("ram");
            e.cpu_mut().rvv.v[1] = bytes;
            e.cpu_mut().rvv.v[2] = bytes;
            e.set_reg("a0", u128::from(DATA_ADDR)).expect("a0");
            e.set_reg("t0", u128::from(ITERS)).expect("t0");
        };

        // Baseline: disable RVV inline lowering via INTERCEPT_CALLOTHER (mirrors pre-W21 Tier-0 exit).
        let mut eb = make_emu(Arc::clone(&rv_isa), &code, true);
        setup(&mut eb);
        let mut jb = make_jit(1, 2, true);
        jb.set_intercept_mask(INTERCEPT_CALLOTHER);
        let tb0 = Instant::now();
        let exit_b = jb.run(&mut eb, ITERS * 10).expect("baseline");
        let base_ms = tb0.elapsed().as_secs_f64() * 1000.0;

        // After: native Tier-2 Cranelift 128-bit SIMD RVV lowering.
        let mut ea = make_emu(Arc::clone(&rv_isa), &code, true);
        setup(&mut ea);
        let mut ja = make_jit(1, 2, true);
        let ta0 = Instant::now();
        let exit_a = ja.run(&mut ea, ITERS * 10).expect("after");
        let after_ms = ta0.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(exit_a, exit_b, "{label}: exit parity");
        assert_eq!(ea.cpu().rvv.v[1], eb.cpu().rvv.v[1], "{label}: parity");
        assert_eq!(ja.stats().bailouts, 0, "{label}: zero bailouts");
        println!(
            "BENCH {label}: before={base_ms:.2}ms (t0={} bail={}) after={after_ms:.2}ms (t2={} bail={}) speedup={:.2}x",
            jb.stats().tier0_insns,
            jb.stats().bailouts,
            ja.stats().tier2_insns,
            ja.stats().bailouts,
            base_ms / after_ms.max(0.001),
        );
    }

    // --- AVX2 Gather benchmarks (`vgatherdpd`, `vpgatherqq`, 256-bit) ---
    let x64_isa = isa_x64();
    let gather_cases: &[(&str, u8)] =
        &[("avx2_vgatherdpd_256", 0x92), ("avx2_vpgatherqq_256", 0x91)];
    for &(label, opcode) in gather_cases {
        let mut code = Vec::new();
        let loop_start = code.len();
        // vmovapd ymm2, ymm5 (C5 FD 28 D5 -> VecFloat::Copy in Tier-2 so loop stays 100% in T2!)
        code.extend_from_slice(&[0xc5, 0xfd, 0x28, 0xd5]);
        push_avx2_gather(
            &mut code,
            GatherEnc {
                opcode,
                w: true,
                l256: true,
                dst: 0,
                mask: 2,
                idx: 1,
                base: 7,
                scale_shift: 3,
                disp8: None,
            },
        );
        code.extend_from_slice(&[0x48, 0xff, 0xc9]); // dec rcx
        let rel = (loop_start as isize) - ((code.len() + 2) as isize);
        code.extend_from_slice(&[0x75, rel as i8 as u8, 0xf4]);

        let setup = |e: &mut Emulator| {
            let sp = e.isa_info().default_space;
            for i in 0u64..32 {
                let v = ((i + 1) as f64 * 1.5).to_bits();
                e.mmu_mut()
                    .write_bytes_raw(Address::new(sp, DATA_ADDR + i * 8), &v.to_le_bytes(), true)
                    .expect("ram");
            }
            e.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
            e.set_reg("RCX", u128::from(ITERS)).expect("rcx");
            if opcode == 0x92 {
                write_zmm_u64s(e, "ZMM1", &[0x0000_0003_0000_0001, 0x0000_0007_0000_0005]);
            } else {
                write_zmm_u64s(e, "ZMM1", &[1, 3, 5, 7]);
            }
            write_zmm_u64s(e, "ZMM5", &[u64::MAX, u64::MAX, u64::MAX, u64::MAX]);
        };

        // Baseline: Tier-1 + INTERCEPT_CALLOTHER (mirrors pre-W21 Tier-0 fallback for gathers).
        let mut eb = make_emu(Arc::clone(&x64_isa), &code, true);
        setup(&mut eb);
        let mut jb = make_jit(1, 10_000_000, false);
        jb.set_intercept_mask(INTERCEPT_CALLOTHER);
        let tb0 = Instant::now();
        let exit_b = jb.run(&mut eb, ITERS * 10).expect("baseline");
        let base_ms = tb0.elapsed().as_secs_f64() * 1000.0;

        // After: Tier-2 Cranelift native AVX2 gather lowering (zero Tier-0 exits, zero bailouts).
        let mut ea = make_emu(Arc::clone(&x64_isa), &code, true);
        setup(&mut ea);
        let mut ja = make_jit(1, 2, true);
        let ta0 = Instant::now();
        let exit_a = ja.run(&mut ea, ITERS * 10).expect("after");
        let after_ms = ta0.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(exit_a, exit_b, "{label}: exit parity");
        assert_eq!(
            read_zmm_bytes(&ea, "ZMM0"),
            read_zmm_bytes(&eb, "ZMM0"),
            "{label}: parity"
        );
        assert_eq!(ja.stats().bailouts, 0, "{label}: zero bailouts");
        println!(
            "BENCH {label}: before={base_ms:.2}ms (t0={} bail={}) after={after_ms:.2}ms (t0={} t2={} bail={}) speedup={:.2}x",
            jb.stats().tier0_insns,
            jb.stats().bailouts,
            ja.stats().tier0_insns,
            ja.stats().tier2_insns,
            ja.stats().bailouts,
            base_ms / after_ms.max(0.001),
        );
    }
}
