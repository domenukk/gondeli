// SPDX-License-Identifier: MIT OR Apache-2.0
//! Differential Tier-0 vs `JitEngine` (Tier-1 + Tier-2 Cranelift) parity tests for native JIT
//! lowering of AArch64 SHA-1 and SHA-256 vector crypto `CALLOTHER` ops (`sha1c`, `sha1p`, `sha1m`,
//! `sha1su0`, `sha1su1`, `sha256h`, `sha256h2`, `sha256su0`, `sha256su1`).

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use gndli_core::Address;
use gndli_emu::{EmuExit, Emulator, PagePerm, Value};
use gndli_jit::{JitConfig, JitEngine, TierPolicy};
use gndli_sleigh::{CompiledIsa, LanguageRegistry, RegistryLoadOptions};

const CODE_ADDR: u64 = 0x10_000;
const STACK_TOP: u64 = 0x20_800;
const PAGE_BYTES: u64 = 0x1_000;

const OP_SHA1C_Q0_S1_V2: u32 = 0x5e02_0020;
const OP_SHA1P_Q0_S1_V2: u32 = 0x5e02_1020;
const OP_SHA1M_Q0_S1_V2: u32 = 0x5e02_2020;
const OP_SHA1SU0_V0_V1_V2: u32 = 0x5e02_3020;
const OP_SHA1SU1_V0_V1: u32 = 0x5e28_1820;
const OP_SHA256H_Q0_Q1_V2: u32 = 0x5e02_4020;
const OP_SHA256H2_Q0_Q1_V2: u32 = 0x5e02_5020;
const OP_SHA256SU0_V0_V1: u32 = 0x5e28_2820;
const OP_SHA256SU1_V0_V1_V2: u32 = 0x5e02_6020;
const OP_SUB_X0_X0_1: u32 = 0xd100_0400;
const OP_CBNZ_X0_BACK_40: u32 = 0xb5ff_fec0;
const OP_CBNZ_X0_BACK_20: u32 = 0xb5ff_ff60;
const OP_BRK_0: u32 = 0xd420_0000;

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

fn setup_emu(isa: Arc<CompiledIsa>, words: &[u32]) -> Emulator {
    let ram = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(isa);
    for (base, perm) in [
        (CODE_ADDR, PagePerm::RWX | PagePerm::INIT),
        (STACK_TOP - 0x800, PagePerm::RW | PagePerm::INIT),
    ] {
        emu.mmu_mut()
            .map_range(Address::new(ram, base), PAGE_BYTES, perm)
            .expect("map");
    }
    let mut code = Vec::with_capacity(words.len() * 4);
    for &w in words {
        code.extend_from_slice(&w.to_le_bytes());
    }
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, CODE_ADDR), &code, true)
        .expect("write code");
    emu.set_pc(Address::new(ram, CODE_ADDR));
    emu.set_reg("sp", u128::from(STACK_TOP)).expect("sp");
    for (i, &w) in words.iter().enumerate() {
        if w == OP_BRK_0 {
            emu.add_breakpoint(Address::new(ram, CODE_ADDR + (i as u64) * 4));
        }
    }
    emu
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

fn read_q_u32s(emu: &Emulator, idx: usize) -> [u32; 4] {
    let name = format!("q{idx}");
    let vn = emu
        .isa_info()
        .registers
        .varnode_by_name(&name)
        .expect(&name);
    let val = emu.cpu().read_varnode(vn).expect(&name);
    let b = val.as_le_bytes();
    [
        u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
        u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
    ]
}

fn sha256_round4_ref(mut x: [u32; 4], mut y: [u32; 4], w: [u32; 4], part1: bool) -> [u32; 4] {
    for &wk in &w {
        let ch = (y[0] & y[1]) ^ (!y[0] & y[2]);
        let maj = (x[0] & x[1]) ^ (x[0] & x[2]) ^ (x[1] & x[2]);
        let s1 = y[0].rotate_right(6) ^ y[0].rotate_right(11) ^ y[0].rotate_right(25);
        let s0 = x[0].rotate_right(2) ^ x[0].rotate_right(13) ^ x[0].rotate_right(22);
        let t1 = y[3].wrapping_add(ch).wrapping_add(s1).wrapping_add(wk);
        let new_e = x[3].wrapping_add(t1);
        let new_a = t1.wrapping_add(maj).wrapping_add(s0);
        x = [new_a, x[0], x[1], x[2]];
        y = [new_e, y[0], y[1], y[2]];
    }
    if part1 { x } else { y }
}

fn assert_crypto_parity(hot: bool, words: &[u32], iters: u64, seeds: [[u32; 4]; 3]) -> [u32; 4] {
    let isa = load_a64(hot);
    let mut t0 = setup_emu(Arc::clone(&isa), words);
    t0.set_reg("x0", u128::from(iters)).expect("x0");
    for (idx, lanes) in seeds.iter().enumerate() {
        write_q_u32s(&mut t0, idx, *lanes);
    }
    let t0_exit = t0.run(iters * 16 + 16);
    assert!(
        matches!(t0_exit, EmuExit::Breakpoint(_)),
        "tier0 expected Breakpoint, got {t0_exit:?}"
    );
    let expected = read_q_u32s(&t0, 0);

    let mut jit_emu = setup_emu(isa, words);
    jit_emu.set_reg("x0", u128::from(iters)).expect("x0");
    for (idx, lanes) in seeds.iter().enumerate() {
        write_q_u32s(&mut jit_emu, idx, *lanes);
    }
    let cfg = JitConfig {
        enable_t1: true,
        enable_t2: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: 3,
        },
        ..JitConfig::default()
    };
    let mut jit = JitEngine::new(cfg).expect("jit");
    let jit_exit = jit.run(&mut jit_emu, iters * 16 + 16);
    assert!(
        matches!(jit_exit, Ok(EmuExit::Breakpoint(_))),
        "jit expected Breakpoint, got {jit_exit:?}"
    );
    assert_eq!(
        read_q_u32s(&jit_emu, 0),
        expected,
        "q0 mismatch (hot={hot})"
    );
    assert_eq!(
        read_q_u32s(&jit_emu, 1),
        read_q_u32s(&t0, 1),
        "q1 mismatch (hot={hot})"
    );
    assert_eq!(
        read_q_u32s(&jit_emu, 2),
        read_q_u32s(&t0, 2),
        "q2 mismatch (hot={hot})"
    );
    let stats = jit.stats();
    assert!(
        stats.tier2_insns > 0,
        "expected Tier-2 execution for native SHA lowering, stats={stats:?}"
    );
    assert_eq!(
        stats.tier0_insns, 0,
        "all 9 SHA-1/SHA-256 ops must lower natively without Tier-0 fallback, stats={stats:?}"
    );
    expected
}

#[test]
fn a64_sha1_and_sha256_all_9_ops_lower_natively_and_match_tier0() {
    // Loop of 9 SHA-1 + SHA-256 ops + sub + cbnz (11 insns, branch back 10 insns = -40 bytes).
    let all9_loop: [u32; 12] = [
        OP_SHA1C_Q0_S1_V2,
        OP_SHA1P_Q0_S1_V2,
        OP_SHA1M_Q0_S1_V2,
        OP_SHA1SU0_V0_V1_V2,
        OP_SHA1SU1_V0_V1,
        OP_SHA256H_Q0_Q1_V2,
        OP_SHA256H2_Q0_Q1_V2,
        OP_SHA256SU0_V0_V1,
        OP_SHA256SU1_V0_V1_V2,
        OP_SUB_X0_X0_1,
        OP_CBNZ_X0_BACK_40,
        OP_BRK_0,
    ];
    let seeds = [
        [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476],
        [0xc3d2_e1f0, 0x510e_527f, 0x9b05_688c, 0x1f83_d9ab],
        [0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5],
    ];
    let out_default = assert_crypto_parity(false, &all9_loop, 8, seeds);
    let out_fast = assert_crypto_parity(true, &all9_loop, 8, seeds);
    assert_eq!(out_default, out_fast);

    // Cross-check `sha256h` and `sha256h2` directly against independent Rust round math across
    // 4 iterations (so the loop promotes into Tier-2 Cranelift with zero Tier-0 fallback).
    let mut x = [0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a];
    let mut y = [0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19];
    let w = [0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5];
    let sha256h_loop: [u32; 7] = [
        OP_SHA256H_Q0_Q1_V2,
        OP_SUB_X0_X0_1,
        OP_SUB_X0_X0_1,
        OP_SUB_X0_X0_1,
        OP_SUB_X0_X0_1,
        OP_CBNZ_X0_BACK_20,
        OP_BRK_0,
    ];
    let mut expected_h = x;
    for _ in 0..4 {
        expected_h = sha256_round4_ref(expected_h, y, w, true);
    }
    let got_h = assert_crypto_parity(true, &sha256h_loop, 16, [x, y, w]);
    assert_eq!(got_h, expected_h);

    let sha256h2_loop: [u32; 7] = [
        OP_SHA256H2_Q0_Q1_V2,
        OP_SUB_X0_X0_1,
        OP_SUB_X0_X0_1,
        OP_SUB_X0_X0_1,
        OP_SUB_X0_X0_1,
        OP_CBNZ_X0_BACK_20,
        OP_BRK_0,
    ];
    let mut expected_h2 = y;
    for _ in 0..4 {
        expected_h2 = sha256_round4_ref(x, expected_h2, w, false);
    }
    let got_h2 = assert_crypto_parity(true, &sha256h2_loop, 16, [y, x, w]);
    assert_eq!(got_h2, expected_h2);
    x = expected_h;
    y = expected_h2;
    assert_ne!(x, y);
}
