// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 22 differential parity, upper-lane zeroing, real AVX2 string/memory loops,
//! fault/watchpoint/SMC atomicity, AArch64 NEON integer/string/mem lowering, adjacent 4-byte
//! load/store pair fusion, and persistent `.gblk` cache round-trip tests.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use gndli_core::Address;
use gndli_emu::{EmuExit, Emulator, PagePerm, Value};
use gndli_jit::{JitConfig, JitEngine, JitStats, TierPolicy};
use gndli_sleigh::{CompiledIsa, LanguageRegistry, RegistryLoadOptions};

const CODE_ADDR: u64 = 0x10_000;
const DATA_ADDR: u64 = 0x20_000;
const PAGE_BYTES: u64 = 0x1_000;
const DIRTY_U64: u64 = 0xDEAD_BEEF_CAFE_BABE;
const DIRTY_HI: u128 = 0xDEAD_BEEF_0000_0000;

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

fn isa_a64() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("AARCH64:LE:64:v8A", "default", true)))
}

fn isa_arm() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("ARM:LE:32:v7", "default", true)))
}

fn isa_rv64() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("RISCV:LE:64:default", "gcc", true)))
}

fn from_hex(hex: &str) -> Vec<u8> {
    let bytes: Vec<u8> = hex
        .as_bytes()
        .iter()
        .copied()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    assert_eq!(bytes.len() % 2, 0, "odd hex length");
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let s = core::str::from_utf8(pair).expect("utf8");
            u8::from_str_radix(s, 16).expect("hex")
        })
        .collect()
}

/// Wraps an x86-64 body inside `1: <body>; dec rcx; jnz 1b; hlt`.
fn x86_loop(body_hex: &str) -> Vec<u8> {
    let mut code = from_hex(body_hex);
    code.extend_from_slice(&[0x48, 0xff, 0xc9]); // dec rcx
    let rel = -(code.len() as i32 + 6);
    code.extend_from_slice(&[0x0f, 0x85]); // jnz rel32
    code.extend_from_slice(&rel.to_le_bytes());
    code.push(0xf4); // hlt
    code
}

fn make_emu_pages(isa: Arc<CompiledIsa>, code: &[u8], data_pages: u64) -> Emulator {
    let ram = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(isa);
    emu.mmu_mut()
        .map_range(
            Address::new(ram, CODE_ADDR),
            PAGE_BYTES,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code");
    if data_pages > 0 {
        emu.mmu_mut()
            .map_range(
                Address::new(ram, DATA_ADDR),
                PAGE_BYTES * data_pages,
                PagePerm::RW | PagePerm::INIT,
            )
            .expect("map data");
    }
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, CODE_ADDR), code, true)
        .expect("write code");
    emu.set_pc(Address::new(ram, CODE_ADDR));
    emu
}

fn make_jit(t1: u64, t2: u64) -> JitEngine {
    JitEngine::new(JitConfig {
        enable_t1: true,
        enable_t2: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: t1,
            t2_threshold: t2,
        },
        ..JitConfig::default()
    })
    .expect("jit")
}

fn write_vec_u64s(emu: &mut Emulator, name: &str, words: &[u64]) {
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

fn read_ram(emu: &mut Emulator, addr: u64, len: usize) -> Vec<u8> {
    let ram = emu.isa_info().default_space;
    let mut buf = vec![0u8; len];
    emu.mmu_mut()
        .read_bytes(Address::new(ram, addr), &mut buf)
        .expect("read ram");
    buf
}

fn write_ram(emu: &mut Emulator, addr: u64, data: &[u8]) {
    let ram = emu.isa_info().default_space;
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, addr), data, true)
        .expect("write ram");
}

const ALL_ZMMS: [&str; 16] = [
    "ZMM0", "ZMM1", "ZMM2", "ZMM3", "ZMM4", "ZMM5", "ZMM6", "ZMM7", "ZMM8", "ZMM9", "ZMM10",
    "ZMM11", "ZMM12", "ZMM13", "ZMM14", "ZMM15",
];

const X64_GPRS: [&str; 14] = [
    "RAX", "RBX", "RCX", "RDX", "RSI", "RDI", "R8", "R9", "R10", "R11", "R12", "R13", "R14", "R15",
];

fn fill_dirty_zmms(emu: &mut Emulator) {
    for (idx, name) in ALL_ZMMS.iter().enumerate() {
        let base = (idx as u64).wrapping_mul(0x0102_0304_0506_0708);
        let words = [
            0x80FF_7F01_FE02_007Eu64.wrapping_add(base),
            0xF00D_8001_7FFE_8123u64.wrapping_add(base.rotate_left(7)),
            0x0180_7FFF_8000_FFFFu64.wrapping_add(base.rotate_left(13)),
            0x1234_89AB_CDEF_0080u64.wrapping_add(base.rotate_left(19)),
            DIRTY_U64 ^ base,
            DIRTY_U64.wrapping_add(idx as u64),
            DIRTY_U64 ^ 0x5555_AAAA_5555_AAAA,
            DIRTY_U64 ^ 0xAAAA_5555_AAAA_5555,
        ];
        write_vec_u64s(emu, name, &words);
    }
}

fn diff_x64_run(
    label: &str,
    code: &[u8],
    data_pages: u64,
    init: impl Fn(&mut Emulator),
    budget: u64,
    max_bailouts: u64,
) -> (Emulator, Emulator, JitStats) {
    let isa = isa_x64();
    let mut t0 = make_emu_pages(Arc::clone(&isa), code, data_pages);
    init(&mut t0);
    let e0 = t0.run(budget);

    let mut ej = make_emu_pages(isa, code, data_pages);
    init(&mut ej);
    let mut jit = make_jit(1, 2);
    let ej_exit = jit.run(&mut ej, budget).expect("jit run");
    let stats = *jit.stats();

    assert_eq!(ej_exit, e0, "{label}: exit mismatch");
    assert_eq!(ej.pc(), t0.pc(), "{label}: pc mismatch");
    assert_eq!(ej.icount(), t0.icount(), "{label}: icount mismatch");
    for r in X64_GPRS {
        assert_eq!(
            ej.get_reg(r).expect(r),
            t0.get_reg(r).expect(r),
            "{label}: GPR {r} mismatch"
        );
    }
    for f in ["CF", "PF", "AF", "ZF", "SF", "OF"] {
        assert_eq!(
            ej.get_reg(f).expect(f),
            t0.get_reg(f).expect(f),
            "{label}: flag {f} mismatch"
        );
    }
    for z in ALL_ZMMS {
        assert_eq!(
            read_vec_u64s(&ej, z),
            read_vec_u64s(&t0, z),
            "{label}: {z} mismatch"
        );
    }
    assert!(
        stats.tier2_insns > 0,
        "{label}: expected Tier-2 execution, got {stats:?}"
    );
    let mut t2_bails = String::new();
    let mut off = 0u64;
    let ram = ej.isa_info().default_space;
    let ctx0 = ej.context().words[0];
    while (off as usize) < code.len() {
        let addr = Address::new(ram, CODE_ADDR + off);
        let Ok(dec) = ej.decode_at_shared(addr, ej.context()) else {
            break;
        };
        let d = jit.diagnose_inst_lowering(&mut ej, addr, ctx0);
        if d.contains("BAIL") && !dec.mnemonic.eq_ignore_ascii_case("HLT") {
            t2_bails.push_str(&format!(
                "\n  +{off:#x} {} {} => {d}",
                dec.mnemonic, dec.operands_text
            ));
        }
        off += u64::from(dec.len.max(1));
    }
    assert!(
        t2_bails.is_empty(),
        "{label}: unexpected Tier-2 instruction bailout(s):{t2_bails}"
    );
    let allowed_bails = max_bailouts
        .saturating_add(stats.tier1_entries)
        .saturating_add(1);
    assert!(
        stats.bailouts <= allowed_bails,
        "{label}: expected <= {allowed_bails} total bailouts (T1 cold + HLT), got {stats:?}"
    );
    (t0, ej, stats)
}

// ---------------------------------------------------------------------------
// 1. x86-64 AVX/AVX2 integer ALU, bitwise, compare, min/max, sat, avg, mul, abs
// ---------------------------------------------------------------------------

#[test]
fn x86_avx2_int_alu_bitwise_cmp_minmax_parity_and_zero_bailouts() {
    let code = x86_loop(concat!(
        "c5ddefe4c5fddbe9c5fddff1c5fdebf9c57defc1c57dfcc9c57dfdd1c57dfed9",
        "c57dd4e1c57df8e9c57df9f1c57dfaf9c5fdfbd1c5fdecd9c5fddce1c5d5e8e9",
        "c5cdd8f1c5c5e0f9c53de3c1c535d5c9c4622d40d1c525f4d9c4427d1ce4c442",
        "7d1dedc4427d1ef6c5fd74c1c5ed64cbc4c13576d2c4c12566dcc5dddae5c5d5",
        "deeec4e24d39f7c4c2453df8c4413deac1c44135eecac4422d3ad3c442253edc",
        "c4421d38e5c442153ceec4420d3bf7c462053ffa"
    ));
    let (_t0, ej, _st) = diff_x64_run(
        "x86_avx2_int_alu",
        &code,
        1,
        |emu| {
            emu.set_reg("RCX", 8).expect("rcx");
            fill_dirty_zmms(emu);
        },
        10_000,
        0,
    );
    // Verify VEX 256-bit writes zeroed ZMM[32..64] (`words[4..8] == 0`).
    for z in ALL_ZMMS {
        let w = read_vec_u64s(&ej, z);
        assert_eq!(&w[4..8], &[0, 0, 0, 0], "{z} upper 256 bits not zeroed");
    }
}

// ---------------------------------------------------------------------------
// 2. x86-64 shifts, shuffles, blends, packs, widens, broadcasts, movmsk, lanes
// ---------------------------------------------------------------------------

#[test]
fn x86_avx2_shifts_shuffles_blends_packs_widens_movmsk_parity() {
    let code = x86_loop(concat!(
        "c4e27d78d0c4e27d79d8c4e27d58e0c4e27d59e8c4e27d5a37c4e27d587f04c5",
        "ed71f003c5e571d005c5dd71e007c5d572f00bc5cd72d00dc5c572e013c5bd73",
        "f01dc5b573d029c5ad73f805c5a573d807c57df2e1c57dd2e9c57de2f1c4627d",
        "00f9c5fd70d21bc5ff70dbb1f30f70e44ec5fd60e9c5fd69f1c4e37d0ff905c4",
        "637d0ec155c4637d02c9a5c4637d4cd1f0c57d63d9c57d67e1c57d6be9c4627d",
        "2bf1c4637d38f901c4e37d39c201c4e37d46d921c4e3fd00e0d8c4e37920e803",
        "c4e37920f207c4e37914e803c4e37916f202c4e27d20f8c4627d30c0c4627d23",
        "c8c4627d35d0c4417dd7c7c4417c50cec4417d50d5c5796edac441f96ee0c441",
        "797edbc441f97ee4"
    ));
    let (_t0, ej, _st) = diff_x64_run(
        "x86_avx2_shuf_bcast_movmsk",
        &code,
        1,
        |emu| {
            emu.set_reg("RCX", 6).expect("rcx");
            emu.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
            emu.set_reg("RAX", DIRTY_HI | 0xA5).expect("rax");
            emu.set_reg("RDX", DIRTY_HI | 0x1234_5678).expect("rdx");
            emu.set_reg("R8", DIRTY_HI | 0xFFFF_FFFF).expect("r8");
            emu.set_reg("R9", DIRTY_HI | 0xFFFF_FFFF).expect("r9");
            emu.set_reg("R10", DIRTY_HI | 0xFFFF_FFFF).expect("r10");
            emu.set_reg("R11", DIRTY_HI | 0xFFFF_FFFF).expect("r11");
            fill_dirty_zmms(emu);
            // Set ZMM1 with valid small shift count (lane 0 = 5) and high-bit shuffle controls.
            write_vec_u64s(
                emu,
                "ZMM1",
                &[
                    5,
                    0x80_7F_1F_10_0F_05_03_00,
                    0x81_02_13_04_85_06_27_08,
                    0xFF_0E_1D_0C_8B_0A_09_01,
                    DIRTY_U64,
                    DIRTY_U64,
                    DIRTY_U64,
                    DIRTY_U64,
                ],
            );
            let mem: [u8; 32] =
                core::array::from_fn(|i| (i as u8).wrapping_mul(17).wrapping_add(3));
            write_ram(emu, DATA_ADDR, &mem);
        },
        10_000,
        0,
    );
    // Verify 32-bit `vpmovmskb`/`vmovmskps`/`vmovmskpd`/`vmovd` zero-extended upper 32 bits.
    for r in ["R8", "R9", "R10", "R11"] {
        assert_eq!(
            ej.get_reg(r).expect(r) >> 32,
            0,
            "{r} upper 32 bits not zeroed"
        );
    }
    // Verify legacy SSE `pshufhw xmm4` preserved upper 48 bytes (`ZMM4[16..64]`) written by VEX `vpermq`
    // (here `vpermq ymm4` ran AFTER `pshufhw`, so verify `ZMM2` written by `vextracti128 xmm2` zeroed [16..64]).
    let z2 = read_vec_u64s(&ej, "ZMM2");
    assert_eq!(
        &z2[2..8],
        &[0, 0, 0, 0, 0, 0],
        "vextracti128 upper 48B not zeroed"
    );
}

// ---------------------------------------------------------------------------
// 3. vptest/ptest/vtestps/vtestpd (all 4 (ZF, CF) states) + vzeroupper/vzeroall + shift sat
// ---------------------------------------------------------------------------

#[test]
fn x86_avx_ptest_all_flag_combinations_and_vzeroupper_vzeroall() {
    let ptest_code = from_hex(
        "c4e27d17c1410f94c0410f92c1410f98c2410f90c3410f9ac4c4e27d0ed30f94c00f92c2c4e27d0fd30f94c3400f92c6660f3817c1400f94c7410f92c5c5f87748ffc975bbf4",
    );
    // Test all 4 (ZF, CF) combinations for `vptest ymm0, ymm1`:
    // (a & b == 0, ~a & b == 0), (a & b == 0, ~a & b != 0),
    // (a & b != 0, ~a & b == 0), (a & b != 0, ~a & b != 0).
    let cases: [([u64; 4], [u64; 4]); 4] = [
        ([0, 0, 0, 0], [0, 0, 0, 0]),
        ([0x0F0F, 0, 0, 0], [0xF0F0, 0, 0, 1]),
        ([0xFFFF, 0, 0, 0xFFFF], [0x00FF, 0, 0, 0x0001]),
        ([0x00FF, 0, 0, 0x0001], [0x0F0F, 0, 0, 0x0003]),
    ];
    for (idx, (a, b)) in cases.iter().enumerate() {
        let (_t0, ej, _st) = diff_x64_run(
            &format!("x86_ptest_case_{idx}"),
            &ptest_code,
            1,
            |emu| {
                emu.set_reg("RCX", 5).expect("rcx");
                emu.set_reg("RSP", u128::from(DATA_ADDR + 0xF00))
                    .expect("rsp");
                fill_dirty_zmms(emu);
                write_vec_u64s(
                    emu,
                    "ZMM0",
                    &[
                        a[0], a[1], a[2], a[3], DIRTY_U64, DIRTY_U64, DIRTY_U64, DIRTY_U64,
                    ],
                );
                write_vec_u64s(
                    emu,
                    "ZMM1",
                    &[
                        b[0], b[1], b[2], b[3], DIRTY_U64, DIRTY_U64, DIRTY_U64, DIRTY_U64,
                    ],
                );
                write_vec_u64s(
                    emu,
                    "ZMM2",
                    &[
                        0x8000_0000_0000_0000,
                        0x0000_0000_8000_0000,
                        0,
                        0x8000_0000_8000_0000,
                        DIRTY_U64,
                        DIRTY_U64,
                        DIRTY_U64,
                        DIRTY_U64,
                    ],
                );
                write_vec_u64s(
                    emu,
                    "ZMM3",
                    &[
                        0x8000_0000_0000_0000,
                        0x8000_0000_0000_0000,
                        0x8000_0000_0000_0000,
                        0,
                        DIRTY_U64,
                        DIRTY_U64,
                        DIRTY_U64,
                        DIRTY_U64,
                    ],
                );
            },
            10_000,
            0,
        );
        // Verify `vzeroupper` preserved XMM0..15 (`words[0..2]`) and zeroed `ZMM[16..64]` (`words[2..8]`).
        for z in ALL_ZMMS {
            let w = read_vec_u64s(&ej, z);
            assert_eq!(
                &w[2..8],
                &[0, 0, 0, 0, 0, 0],
                "vzeroupper failed to zero {z}[16..64]"
            );
        }
    }

    // Test shift-count saturation (`cnt >= 32`), `dst == cnt` aliasing, `vmovdqa`, `vmovntdq`, `vzeroall`.
    let edge_code = from_hex("c5fd6f07c5fdf2c9c5fdd2d2c5fde2dbc5fde70ec5fc7748ffc975e4f4");
    let (mut t0, mut ej, _st) = diff_x64_run(
        "x86_shift_sat_vmovntdq_vzeroall",
        &edge_code,
        1,
        |emu| {
            emu.set_reg("RCX", 5).expect("rcx");
            emu.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
            emu.set_reg("RSI", u128::from(DATA_ADDR + 0x40))
                .expect("rsi");
            fill_dirty_zmms(emu);
            // Large shift counts >= 32 (and negative high bit in ZMM0 for `vpsrad` saturation to -1).
            write_vec_u64s(
                emu,
                "ZMM1",
                &[
                    33, 0, DIRTY_U64, DIRTY_U64, DIRTY_U64, DIRTY_U64, DIRTY_U64, DIRTY_U64,
                ],
            );
            write_vec_u64s(
                emu,
                "ZMM2",
                &[
                    64, 0, DIRTY_U64, DIRTY_U64, DIRTY_U64, DIRTY_U64, DIRTY_U64, DIRTY_U64,
                ],
            );
            write_vec_u64s(
                emu,
                "ZMM3",
                &[
                    40, 0, DIRTY_U64, DIRTY_U64, DIRTY_U64, DIRTY_U64, DIRTY_U64, DIRTY_U64,
                ],
            );
            let src: [u8; 32] = core::array::from_fn(|i| 0x80u8.wrapping_add(i as u8 * 7));
            write_ram(emu, DATA_ADDR, &src);
        },
        10_000,
        0,
    );
    assert_eq!(
        read_ram(&mut ej, DATA_ADDR + 0x40, 32),
        read_ram(&mut t0, DATA_ADDR + 0x40, 32)
    );
    for z in ALL_ZMMS {
        assert_eq!(
            read_vec_u64s(&ej, z),
            vec![0u64; 8],
            "vzeroall did not zero {z}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Real glibc-style x86-64 AVX2 strlen / strcmp / strcpy / memcpy / memchr loops
// ---------------------------------------------------------------------------

#[test]
fn x86_avx2_string_and_memcpy_loops_zero_bailouts_parity() {
    let strlen_code = from_hex(
        "c5fdefc04889f8c5fe6f08c5f574d0c5fdd7d285d275064883c020ebeaf30fbcd24829f84801d0c5f877f4",
    );
    let (_, ej, _) = diff_x64_run(
        "avx2_strlen",
        &strlen_code,
        1,
        |emu| {
            emu.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
            fill_dirty_zmms(emu);
            let mut s = vec![b'A'; 512];
            s[437] = 0;
            write_ram(emu, DATA_ADDR, &s);
        },
        10_000,
        0,
    );
    assert_eq!(ej.get_reg("RAX").expect("rax"), 437);

    let strcmp_code = from_hex(
        "c5fdefc04831c0c5fe6f0c07c5fe6f1406c5f574dac5f574e0c5dddfdbc5fdd7d3f7d285d275064883c020ebdaf30fbcd24801d00fb60c07440fb604064429c189c8c5f877f4",
    );
    let (_, ej, _) = diff_x64_run(
        "avx2_strcmp",
        &strcmp_code,
        1,
        |emu| {
            emu.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
            emu.set_reg("RSI", u128::from(DATA_ADDR + 0x400))
                .expect("rsi");
            fill_dirty_zmms(emu);
            let mut a = vec![b'g'; 320];
            let mut b = vec![b'g'; 320];
            a[275] = b'z';
            b[275] = b'a';
            a[319] = 0;
            b[319] = 0;
            write_ram(emu, DATA_ADDR, &a);
            write_ram(emu, DATA_ADDR + 0x400, &b);
        },
        10_000,
        0,
    );
    assert_eq!(ej.get_reg("RAX").expect("rax"), u128::from(b'z' - b'a'));

    let strcpy_code = from_hex(
        "c5fdefc04831c0c5fe6f0c06c5f574d0c5fdd7d285d2750bc5fe7f0c074883c020ebe48a0c06880c0748ffc084c975f3c5f877f4",
    );
    let (mut t0, mut ej, _) = diff_x64_run(
        "avx2_strcpy",
        &strcpy_code,
        1,
        |emu| {
            emu.set_reg("RSI", u128::from(DATA_ADDR)).expect("rsi");
            emu.set_reg("RDI", u128::from(DATA_ADDR + 0x400))
                .expect("rdi");
            fill_dirty_zmms(emu);
            let mut src: Vec<u8> = (0..301).map(|i| b'!' + ((i % 90) as u8)).collect();
            src.push(0);
            write_ram(emu, DATA_ADDR, &src);
        },
        10_000,
        0,
    );
    assert_eq!(
        read_ram(&mut ej, DATA_ADDR + 0x400, 302),
        read_ram(&mut t0, DATA_ADDR + 0x400, 302)
    );

    let memcpy_code = from_hex("c5fe6f06c5fe7f074883c6204883c72048ffc975ebc5f877f4");
    let (mut t0, mut ej, _) = diff_x64_run(
        "avx2_memcpy",
        &memcpy_code,
        1,
        |emu| {
            emu.set_reg("RSI", u128::from(DATA_ADDR)).expect("rsi");
            emu.set_reg("RDI", u128::from(DATA_ADDR + 0x400))
                .expect("rdi");
            emu.set_reg("RCX", 16).expect("rcx");
            fill_dirty_zmms(emu);
            let src: Vec<u8> = (0..512).map(|i| (i * 37 + 11) as u8).collect();
            write_ram(emu, DATA_ADDR, &src);
        },
        10_000,
        0,
    );
    assert_eq!(
        read_ram(&mut ej, DATA_ADDR + 0x400, 512),
        read_ram(&mut t0, DATA_ADDR + 0x400, 512)
    );

    let memchr_code = from_hex(
        "c5f96ec6c4e27d78c04889f8c5fe6f08c5f574d0c5fdd7d285d275104883c0204883e92077e631c0c5f877f4f30fbcd24801d0c5f877f4",
    );
    let (_, ej, _) = diff_x64_run(
        "avx2_memchr",
        &memchr_code,
        1,
        |emu| {
            emu.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
            emu.set_reg("RSI", u128::from(b'Q')).expect("rsi");
            emu.set_reg("RCX", 512).expect("rcx");
            fill_dirty_zmms(emu);
            let mut buf = vec![b'.'; 512];
            buf[355] = b'Q';
            write_ram(emu, DATA_ADDR, &buf);
        },
        10_000,
        0,
    );
    assert_eq!(ej.get_reg("RAX").expect("rax"), u128::from(DATA_ADDR + 355));
}

// ---------------------------------------------------------------------------
// 5. VecMem 32-byte cross-page, unmapped fault atomicity, watchpoint, and SMC
// ---------------------------------------------------------------------------

#[test]
fn x86_vec_mem_32b_cross_page_fault_watchpoint_and_smc() {
    let st_code = from_hex("c5fe7f074801d748ffc975f4f4");
    let ld_code = from_hex("c5fe6f0e4801d648ffc975f4f4");

    // (a) Mapped cross-page 32B store and load parity.
    let (mut t0_s, mut ej_s, _) = diff_x64_run(
        "vecmem_cross_page_store",
        &st_code,
        2,
        |emu| {
            emu.set_reg("RDI", u128::from(DATA_ADDR + PAGE_BYTES - 80))
                .expect("rdi");
            emu.set_reg("RDX", 16).expect("rdx");
            emu.set_reg("RCX", 8).expect("rcx");
            fill_dirty_zmms(emu);
        },
        10_000,
        0,
    );
    assert_eq!(
        read_ram(&mut ej_s, DATA_ADDR + PAGE_BYTES - 80, 160),
        read_ram(&mut t0_s, DATA_ADDR + PAGE_BYTES - 80, 160)
    );
    diff_x64_run(
        "vecmem_cross_page_load",
        &ld_code,
        2,
        |emu| {
            emu.set_reg("RSI", u128::from(DATA_ADDR + PAGE_BYTES - 80))
                .expect("rsi");
            emu.set_reg("RDX", 16).expect("rdx");
            emu.set_reg("RCX", 8).expect("rcx");
            fill_dirty_zmms(emu);
            let pat: Vec<u8> = (0..160).map(|i| (i * 19 + 5) as u8).collect();
            write_ram(emu, DATA_ADDR + PAGE_BYTES - 80, &pat);
        },
        10_000,
        0,
    );

    // (b) Unmapped page-2 fault atomicity on 32B store: ZERO partial writes to page 1!
    let sentinel = [0xAAu8; 32];
    let (mut t0_f, mut ej_f, _) = diff_x64_run(
        "vecmem_32b_store_fault_atomic",
        &st_code,
        1,
        |emu| {
            // Iter 1..4 in page 1, iter 5 crosses into unmapped DATA_ADDR + 0x1000.
            emu.set_reg("RDI", u128::from(DATA_ADDR + PAGE_BYTES - 144))
                .expect("rdi");
            emu.set_reg("RDX", 32).expect("rdx");
            emu.set_reg("RCX", 6).expect("rcx");
            fill_dirty_zmms(emu);
            write_ram(emu, DATA_ADDR + PAGE_BYTES - 32, &sentinel);
        },
        10_000,
        2,
    );
    // The faulting store at `PAGE_BYTES - 16` must leave `[PAGE_BYTES - 16..PAGE_BYTES)` untouched.
    assert_eq!(
        read_ram(&mut ej_f, DATA_ADDR + PAGE_BYTES - 16, 16),
        read_ram(&mut t0_f, DATA_ADDR + PAGE_BYTES - 16, 16)
    );
    assert_eq!(
        &read_ram(&mut ej_f, DATA_ADDR + PAGE_BYTES - 16, 16),
        &sentinel[16..32]
    );

    // (c) Unmapped page-2 fault atomicity on 32B load: `ZMM1` unchanged on faulting load!
    diff_x64_run(
        "vecmem_32b_load_fault_atomic",
        &ld_code,
        1,
        |emu| {
            emu.set_reg("RSI", u128::from(DATA_ADDR + PAGE_BYTES - 144))
                .expect("rsi");
            emu.set_reg("RDX", 32).expect("rdx");
            emu.set_reg("RCX", 6).expect("rcx");
            fill_dirty_zmms(emu);
        },
        10_000,
        2,
    );

    // (d) Watchpoint on upper half of 32B store fires cleanly vs Tier-0!
    let isa = isa_x64();
    let ram = isa.info().default_space;
    let wp_addr = Address::new(ram, DATA_ADDR + 0x60 + 20);
    let init_wp = |emu: &mut Emulator| {
        emu.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
        emu.set_reg("RDX", 32).expect("rdx");
        emu.set_reg("RCX", 6).expect("rcx");
        fill_dirty_zmms(emu);
        emu.mmu_mut()
            .set_watchpoint(wp_addr, 4, false, true, true)
            .expect("wp");
    };
    let mut t0_w = make_emu_pages(Arc::clone(&isa), &st_code, 1);
    init_wp(&mut t0_w);
    let e0_w = t0_w.run(10_000);
    let mut ej_w = make_emu_pages(Arc::clone(&isa), &st_code, 1);
    init_wp(&mut ej_w);
    let mut jit_w = make_jit(1, 2);
    let ej_w_ex = jit_w.run(&mut ej_w, 10_000).expect("wp jit");
    assert_eq!(ej_w_ex, e0_w, "32B store watchpoint exit mismatch");
    assert_eq!(ej_w.pc(), t0_w.pc(), "32B store watchpoint pc mismatch");

    // (e) SMC: 32B `vmovdqu` overwriting a cached code block at `CODE_ADDR + 0x40` invalidates it!
    // Block 1: loop 4x calling helper at CODE_ADDR + 0x40 (`add eax, 1; ret`), then on iter 3
    // overwrite CODE_ADDR + 0x40 with `add eax, 7; ret` via 32B `vmovdqu [r8], ymm0`!
    let smc_code = from_hex(
        "e83b0000004883f9037505c4c17e7f0048ffc975ebf4660f1f84000000000066662e0f1f84000000000066662e0f1f84000000000066662e0f1f84000000000083c001c3",
    );
    let init_smc = |emu: &mut Emulator| {
        emu.set_reg("R8", u128::from(CODE_ADDR + 0x40)).expect("r8");
        emu.set_reg("RCX", 5).expect("rcx");
        emu.set_reg("RAX", 0).expect("rax");
        emu.set_reg("RSP", u128::from(DATA_ADDR + 0xF00))
            .expect("rsp");
        // Replacement code: `add eax, 7; ret` (`83 c0 07 c3`) padded with NOPs (`0x90`).
        write_vec_u64s(
            emu,
            "ZMM0",
            &[
                0x9090_9090_c307_c083,
                0x9090_9090_9090_9090,
                0x9090_9090_9090_9090,
                0x9090_9090_9090_9090,
            ],
        );
    };
    let mut t0_s = make_emu_pages(Arc::clone(&isa), &smc_code, 1);
    init_smc(&mut t0_s);
    let e0_s = t0_s.run(10_000);
    let mut ej_s = make_emu_pages(isa, &smc_code, 1);
    init_smc(&mut ej_s);
    let mut jit_s = make_jit(1, 2);
    let ej_s_ex = jit_s.run(&mut ej_s, 10_000).expect("smc jit");
    assert_eq!(ej_s_ex, e0_s);
    assert_eq!(
        ej_s.get_reg("RAX").expect("rax"),
        t0_s.get_reg("RAX").expect("rax")
    );
    assert_eq!(ej_s.get_reg("RAX").expect("rax"), 3 + 2 * 7);
    assert!(
        jit_s.stats().smc_invalidations >= 1,
        "expected SMC invalidation"
    );
}

// ---------------------------------------------------------------------------
// 6. AArch64 NEON integer/string/mem lowering parity + atomic st4 fault
// ---------------------------------------------------------------------------

#[test]
fn aarch64_neon_int_string_ld4_st4_parity_and_fault_atomicity() {
    let code = from_hex(concat!(
        "0070404c018840ad031c214e041ca24e251c226e6684a44e8784656e0898204e",
        "09850c0f0aa4082f0ba4086f2c38612e2d38616e0e18014e0f58014e5038434e",
        "d154234fd2043b6fd304394f14ac216e15a4616e2301669e1600404c3600004c",
        "261c02ad420400f1c1fcff54000020d4"
    ));
    let isa = isa_a64();
    let ram = isa.info().default_space;
    let init_a64 = |emu: &mut Emulator| {
        emu.set_reg("x0", u128::from(DATA_ADDR)).expect("x0");
        emu.set_reg("x1", u128::from(DATA_ADDR + 0x200))
            .expect("x1");
        emu.set_reg("x2", 8).expect("x2");
        emu.add_breakpoint(Address::new(ram, CODE_ADDR + (code.len() as u64) - 4));
        let mut src = [0u8; 64];
        for (i, b) in src.iter_mut().enumerate() {
            *b = if i % 7 == 0 {
                0
            } else {
                (i as u8).wrapping_mul(31).wrapping_add(5)
            };
        }
        write_ram(emu, DATA_ADDR, &src);
    };
    let mut t0 = make_emu_pages(Arc::clone(&isa), &code, 1);
    init_a64(&mut t0);
    let e0 = t0.run(10_000);

    let mut ej = make_emu_pages(Arc::clone(&isa), &code, 1);
    init_a64(&mut ej);
    let mut jit = make_jit(1, 2);
    let ej_ex = jit.run(&mut ej, 10_000).expect("a64 neon jit");
    assert_eq!(ej_ex, e0);
    assert_eq!(ej.pc(), t0.pc());
    assert_eq!(ej.get_reg("x3").expect("x3"), t0.get_reg("x3").expect("x3"));
    assert_eq!(
        read_ram(&mut ej, DATA_ADDR + 0x200, 96),
        read_ram(&mut t0, DATA_ADDR + 0x200, 96)
    );
    for i in 0..26 {
        let name = format!("q{i}");
        assert_eq!(
            read_vec_u64s(&ej, &name),
            read_vec_u64s(&t0, &name),
            "a64 {name} mismatch"
        );
    }
    assert_eq!(
        jit.stats().bailouts,
        0,
        "expected 0 a64 NEON bailouts: {:?}",
        jit.stats()
    );
    assert!(
        jit.stats().tier2_insns > 100,
        "expected T2 a64 NEON: {:?}",
        jit.stats()
    );

    // Atomic `st4` fault when crossing into unmapped page 2: zero partial writes to page 1!
    let st4_code = from_hex("2000004c420400f1c1ffff54000020d4");
    let init_st4 = |emu: &mut Emulator| {
        emu.set_reg("x1", u128::from(DATA_ADDR + PAGE_BYTES - 32))
            .expect("x1");
        emu.set_reg("x2", 4).expect("x2");
        emu.add_breakpoint(Address::new(ram, CODE_ADDR + (st4_code.len() as u64) - 4));
        for i in 0..4 {
            write_vec_u64s(
                emu,
                &format!("q{i}"),
                &[0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00],
            );
        }
        write_ram(emu, DATA_ADDR + PAGE_BYTES - 32, &[0xCCu8; 32]);
    };
    let mut t0_f = make_emu_pages(Arc::clone(&isa), &st4_code, 1);
    init_st4(&mut t0_f);
    let e0_f = t0_f.run(10_000);
    let mut ej_f = make_emu_pages(isa, &st4_code, 1);
    init_st4(&mut ej_f);
    let mut jit_f = make_jit(1, 2);
    let ej_f_ex = jit_f.run(&mut ej_f, 10_000).expect("st4 fault jit");
    assert_eq!(ej_f_ex, e0_f);
    assert_eq!(ej_f.pc(), t0_f.pc());
    assert_eq!(
        read_ram(&mut ej_f, DATA_ADDR + PAGE_BYTES - 32, 32),
        vec![0xCCu8; 32],
        "st4 partial write on fault!"
    );
}

// ---------------------------------------------------------------------------
// 7. Cross-instruction adjacent 4-byte load/store pair fusion (x86_64, ARM, RV64)
// ---------------------------------------------------------------------------

#[test]
fn adj_mem_pair_fusion_parity_and_page_cross_fault_across_isas() {
    let init_arr = |emu: &mut Emulator, base: u64| {
        let mut bytes = Vec::with_capacity(64 * 4);
        for i in 0..64i32 {
            let v: i32 = if i % 2 == 0 { 100 - i } else { i - 50 };
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        write_ram(emu, base, &bytes);
    };

    // (a) x86_64 adjacent 4B load + store pair + page-cross fault on 2nd load at `PAGE_BYTES - 4`.
    let x_code = from_hex("8b088b700439ce7d0589308948044883c00448ffca75e9f4");
    let (mut t0_x, mut ej_x, _) = diff_x64_run(
        "x64_adj_pair_mapped",
        &x_code,
        2,
        |emu| {
            emu.set_reg("RAX", u128::from(DATA_ADDR + PAGE_BYTES - 64))
                .expect("rax");
            emu.set_reg("RDX", 32).expect("rdx");
            init_arr(emu, DATA_ADDR + PAGE_BYTES - 64);
        },
        10_000,
        0,
    );
    assert_eq!(
        read_ram(&mut ej_x, DATA_ADDR + PAGE_BYTES - 64, 132),
        read_ram(&mut t0_x, DATA_ADDR + PAGE_BYTES - 64, 132)
    );
    // Unmapped page-2 fault on second load (`mov esi, [rax+4]` at PC `CODE_ADDR + 2`):
    // `ECX` MUST already hold the first load (`[rax]`) and PC MUST equal `CODE_ADDR + 2`!
    let (_t0_xf, ej_xf, _) = diff_x64_run(
        "x64_adj_pair_fault_second_load",
        &x_code,
        1,
        |emu| {
            emu.set_reg("RAX", u128::from(DATA_ADDR + PAGE_BYTES - 40))
                .expect("rax");
            emu.set_reg("RDX", 12).expect("rdx");
            init_arr(emu, DATA_ADDR + PAGE_BYTES - 40);
        },
        10_000,
        2,
    );
    assert_eq!(
        ej_xf.pc().offset,
        CODE_ADDR + 2,
        "fault PC must point to 2nd load"
    );

    // (b) ARM `ldr r1,[r3]; add r2,r2,#1; ldr r12,[r3,#4]!; cmp r12,r1; strlt; strlt`
    let arm_code =
        from_hex("001093e5012082e204c0b3e501005ce104c003b5001083b5040052e1f7ffffba700020e1");
    let arm_isa = isa_arm();
    let arm_ram = arm_isa.info().default_space;
    let run_arm = |pages: u64, start_off: u64, iters: u128| {
        let init = |emu: &mut Emulator| {
            emu.set_reg("r3", u128::from(DATA_ADDR + start_off))
                .expect("r3");
            emu.set_reg("r2", 0).expect("r2");
            emu.set_reg("r4", iters).expect("r4");
            emu.add_breakpoint(Address::new(
                arm_ram,
                CODE_ADDR + (arm_code.len() as u64) - 4,
            ));
            init_arr(emu, DATA_ADDR + start_off);
        };
        let mut t0 = make_emu_pages(Arc::clone(&arm_isa), &arm_code, pages);
        init(&mut t0);
        let e0 = t0.run(10_000);
        let mut ej = make_emu_pages(Arc::clone(&arm_isa), &arm_code, pages);
        init(&mut ej);
        let mut jit = make_jit(1, 2);
        let ej_ex = jit.run(&mut ej, 10_000).expect("arm pair jit");
        assert_eq!(ej_ex, e0, "arm exit mismatch");
        assert_eq!(ej.pc(), t0.pc(), "arm pc mismatch");
        assert_eq!(ej.icount(), t0.icount(), "arm icount mismatch");
        for r in ["r1", "r2", "r3", "r12"] {
            assert_eq!(
                ej.get_reg(r).expect(r),
                t0.get_reg(r).expect(r),
                "arm {r} mismatch"
            );
        }
        if pages == 2 {
            assert_eq!(
                read_ram(&mut ej, DATA_ADDR + start_off, 132),
                read_ram(&mut t0, DATA_ADDR + start_off, 132)
            );
            assert_eq!(jit.stats().bailouts, 0);
        }
        ej
    };
    run_arm(2, PAGE_BYTES - 64, 32);
    let ej_af = run_arm(1, PAGE_BYTES - 40, 12);
    assert_eq!(
        ej_af.pc().offset,
        CODE_ADDR + 8,
        "arm fault PC must point to wb ldr"
    );

    // (c) RISC-V adjacent 4B load/store pair + page-cross fault on 2nd load.
    let rv_code =
        from_hex("83260500032745006356d7002320e5002322d500130545009385f5ffe39205fe73001000");
    let rv_isa = isa_rv64();
    let run_rv = |pages: u64, start_off: u64, iters: u128| {
        let init = |emu: &mut Emulator| {
            emu.set_reg("a0", u128::from(DATA_ADDR + start_off))
                .expect("a0");
            emu.set_reg("a1", iters).expect("a1");
            init_arr(emu, DATA_ADDR + start_off);
        };
        let mut t0 = make_emu_pages(Arc::clone(&rv_isa), &rv_code, pages);
        init(&mut t0);
        let e0 = t0.run(10_000);
        let mut ej = make_emu_pages(Arc::clone(&rv_isa), &rv_code, pages);
        init(&mut ej);
        let mut jit = make_jit(1, 2);
        let ej_ex = jit.run(&mut ej, 10_000).expect("rv pair jit");
        assert_eq!(ej_ex, e0, "rv exit mismatch");
        assert_eq!(ej.pc(), t0.pc(), "rv pc mismatch");
        assert_eq!(ej.icount(), t0.icount(), "rv icount mismatch");
        for r in ["a0", "a1", "a3", "a4"] {
            assert_eq!(
                ej.get_reg(r).expect(r),
                t0.get_reg(r).expect(r),
                "rv {r} mismatch"
            );
        }
        if pages == 2 {
            assert_eq!(
                read_ram(&mut ej, DATA_ADDR + start_off, 132),
                read_ram(&mut t0, DATA_ADDR + start_off, 132)
            );
            assert_eq!(jit.stats().bailouts, 0);
        }
        ej
    };
    run_rv(2, PAGE_BYTES - 64, 32);
    let ej_rf = run_rv(1, PAGE_BYTES - 40, 12);
    assert_eq!(
        ej_rf.pc().offset,
        CODE_ADDR + 4,
        "rv fault PC must point to 2nd lw"
    );
}

// ---------------------------------------------------------------------------
// 8. Persistent `.gblk` block-cache round-trip for VecInt + VecMem blocks
// ---------------------------------------------------------------------------

#[test]
fn persistent_block_cache_roundtrip_vec_int_and_vec_mem() {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gndli_w22_vec_blkcache_{}_{seq}",
        std::process::id()
    ));
    if dir.exists() {
        fs::remove_dir_all(&dir).expect("clean dir");
    }
    let code = from_hex(
        "c5fdefc04889f8c5fe6f08c5f574d0c5fdd7d285d275064883c020ebeaf30fbcd24829f84801d0c5f877f4",
    );
    let isa = isa_x64();
    let init = |emu: &mut Emulator| {
        emu.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
        fill_dirty_zmms(emu);
        let mut s = vec![b'X'; 512];
        s[311] = 0;
        write_ram(emu, DATA_ADDR, &s);
    };

    // Cold run: populates `.gblk` shard containing `VecInt` + `VecMem` ops.
    {
        let mut emu = make_emu_pages(Arc::clone(&isa), &code, 1);
        init(&mut emu);
        let mut jit = make_jit(1, 2);
        jit.set_block_cache_dir(&dir).expect("set cache dir");
        assert_eq!(jit.run(&mut emu, 10_000).expect("cold"), EmuExit::Halted);
        assert_eq!(emu.get_reg("RAX").expect("rax"), 311);
        assert!(jit.flush_block_cache().expect("flush") >= 1);
    }

    // Warm run with fresh JitEngine: reloads and validates `VecInt` + `VecMem` from disk.
    {
        let mut emu = make_emu_pages(isa, &code, 1);
        init(&mut emu);
        let mut jit = make_jit(1, 2);
        jit.set_block_cache_dir(&dir).expect("set cache dir");
        assert_eq!(jit.run(&mut emu, 10_000).expect("warm"), EmuExit::Halted);
        assert_eq!(emu.get_reg("RAX").expect("rax"), 311);
        assert!(
            jit.block_cache_stats().hits >= 1,
            "expected .gblk cache hit"
        );
        assert!(
            jit.stats().bailouts <= jit.stats().tier1_entries + 1,
            "expected zero Tier-2 bailouts after .gblk reload: {:?}",
            jit.stats()
        );
    }

    fs::remove_dir_all(&dir).expect("cleanup dir");
}

// ---------------------------------------------------------------------------
// 9. ZeroBank (`vzeroupper` / `vzeroall`) flushes read-only `vec_pinned` slots
// ---------------------------------------------------------------------------

#[test]
fn zero_bank_flushes_readonly_pinned_vec_slots() {
    let isa = isa_x64();
    let cases: [(&str, &str, usize); 2] = [
        // `vpaddb ymm0, ymm1, ymm2; vzeroupper; hlt` (YMM1/YMM2 read-only, pinned!)
        ("vzeroupper", "c5f5fcc2c5f877f4", 2),
        // `vpaddb ymm0, ymm1, ymm2; vzeroall; hlt` (YMM1/YMM2 read-only, pinned!)
        ("vzeroall", "c5f5fcc2c5fc77f4", 0),
    ];
    for (name, hex, zero_from_qword) in cases {
        let code = from_hex(hex);
        let mut t0 = make_emu_pages(Arc::clone(&isa), &code, 0);
        fill_dirty_zmms(&mut t0);
        assert_eq!(t0.run(100), EmuExit::Halted, "{name}: t0");

        let mut jit = JitEngine::new(JitConfig {
            enable_t1: false,
            enable_t2: true,
            policy: TierPolicy::Deterministic {
                t1_threshold: 1,
                t2_threshold: 1,
            },
            ..JitConfig::default()
        })
        .expect("jit");

        // Run #1 compiles & executes Tier-2 directly on fresh dirty ZMMs; Run #2 re-enters the
        // already-compiled Tier-2 block with a fresh non-halted Emulator and dirty ZMMs.
        for run_idx in 0..2 {
            let before = *jit.stats();
            let mut ej = make_emu_pages(Arc::clone(&isa), &code, 0);
            fill_dirty_zmms(&mut ej);
            assert_eq!(jit.run(&mut ej, 100).expect("t2"), EmuExit::Halted);
            let after = jit.stats();
            assert_eq!(
                after.tier2_entries,
                before.tier2_entries + 1,
                "{name} run {run_idx}: expected direct Tier-2 entry: {before:?} -> {after:?}"
            );
            assert_eq!(
                after.tier2_insns,
                before.tier2_insns + 2,
                "{name} run {run_idx}: expected both vpaddb+zero_bank in Tier-2: {before:?} -> {after:?}"
            );
            assert_eq!(
                after.bailouts, before.bailouts,
                "{name} run {run_idx}: expected zero Tier-2 bailouts: {before:?} -> {after:?}"
            );

            for zmm in ALL_ZMMS {
                let got = read_vec_u64s(&ej, zmm);
                let exp = read_vec_u64s(&t0, zmm);
                assert_eq!(got, exp, "{name} run {run_idx}: {zmm} mismatch vs Tier-0");
                for (q, &w) in got.iter().enumerate().skip(zero_from_qword) {
                    assert_eq!(
                        w, 0,
                        "{name} run {run_idx}: {zmm} qword {q} not zeroed: {w:#x}"
                    );
                }
            }
        }
    }
}
