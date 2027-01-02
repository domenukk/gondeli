// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 22 regression tests for:
//! 1. ARM/Thumb-2 `IT` + `BL<cc>` context preservation (`pcode_opt.rs` / `apply_arm_call_tmode`):
//!    verifies `it eq; bleq target; add.w r0, r5, #0x280000` clears `IT` bits on BOTH not-taken
//!    fallthrough (`Z=0`) and taken callee entry (`Z=1`), and conditional TMode-switching
//!    `it eq; blxeq <arm_target>` bails cleanly without corrupting `fallthrough_ctx_w0`.
//! 2. `MAX_STORE_SPAN_BYTES = 128` coalescing for Cortex-M33 / Thumb-2 `vpush {d5-d15}` (`88 B`,
//!    22 FP stores), including in-page fast path, cross-page writes, and atomic fault rollback.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use gndli_core::Address;
use gndli_emu::{EmuExit, Emulator, PagePerm};
use gndli_jit::{JitConfig, JitEngine, JitStats, TierPolicy};
use gndli_sleigh::{CompiledIsa, LanguageRegistry, RegistryLoadOptions};

const CODE_ADDR: u64 = 0x10_000;
const DATA_ADDR: u64 = 0x20_000;
const PAGE_BYTES: u64 = 0x1_000;

fn load_isa(id: &str) -> Arc<CompiledIsa> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
    let mut reg = LanguageRegistry::new();
    assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
    Arc::new(
        reg.load_language_with_options(id, Some("default"), RegistryLoadOptions::with_hot_isa())
            .expect("load isa"),
    )
}

fn isa_arm_v7() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("ARM:LE:32:v7")))
}

fn isa_arm_v8m() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("ARM:LE:32:v8-m")))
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

fn make_thumb_emu(
    isa: Arc<CompiledIsa>,
    code: &[u8],
    callee_off: Option<(u64, &[u8])>,
    data_pages: u64,
) -> Emulator {
    let ram = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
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
    if let Some((off, callee)) = callee_off {
        emu.mmu_mut()
            .write_bytes_raw(Address::new(ram, CODE_ADDR + off), callee, true)
            .expect("write callee");
    }
    let mut ctx = isa.info().default_context;
    isa.info()
        .set_context_field(&mut ctx, "TMode", 1)
        .expect("set TMode");
    emu.set_context(ctx);
    emu.set_pc(Address::new(ram, CODE_ADDR));
    emu
}

fn read_ram(emu: &mut Emulator, addr: u64, len: usize) -> Vec<u8> {
    let ram = emu.isa_info().default_space;
    let mut buf = vec![0u8; len];
    emu.mmu_mut()
        .read_bytes(Address::new(ram, addr), &mut buf)
        .expect("read ram");
    buf
}

fn assert_arm_parity(label: &str, got: &Emulator, exp: &Emulator) {
    assert_eq!(got.pc(), exp.pc(), "{label}: pc mismatch");
    assert_eq!(got.icount(), exp.icount(), "{label}: icount mismatch");
    assert_eq!(got.context(), exp.context(), "{label}: context mismatch");
    for r in [
        "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "sp", "lr", "cpsr",
    ] {
        if let (Ok(gv), Ok(ev)) = (got.get_reg(r), exp.get_reg(r)) {
            assert_eq!(gv, ev, "{label}: {r} mismatch ({gv:#x} vs {ev:#x})");
        }
    }
}

fn run_all_tiers(
    label: &str,
    isa: &Arc<CompiledIsa>,
    code: &[u8],
    callee: Option<(u64, &[u8])>,
    data_pages: u64,
    init: impl Fn(&mut Emulator),
    budget: u64,
) -> (Emulator, EmuExit, JitStats) {
    let mut t0 = make_thumb_emu(Arc::clone(isa), code, callee, data_pages);
    init(&mut t0);
    let e0 = t0.run(budget);

    let configs: [(&str, JitConfig); 3] = [
        (
            "t1_only",
            JitConfig {
                enable_t1: true,
                enable_t2: false,
                policy: TierPolicy::Deterministic {
                    t1_threshold: 1,
                    t2_threshold: 1000,
                },
                ..JitConfig::default()
            },
        ),
        (
            "t2_direct",
            JitConfig {
                enable_t1: false,
                enable_t2: true,
                policy: TierPolicy::Deterministic {
                    t1_threshold: 1,
                    t2_threshold: 1,
                },
                ..JitConfig::default()
            },
        ),
        (
            "t1_to_t2",
            JitConfig {
                enable_t1: true,
                enable_t2: true,
                policy: TierPolicy::Deterministic {
                    t1_threshold: 1,
                    t2_threshold: 3,
                },
                ..JitConfig::default()
            },
        ),
    ];

    let mut t2_direct_stats = JitStats::default();
    for (mode, cfg) in configs {
        let mut ej = make_thumb_emu(Arc::clone(isa), code, callee, data_pages);
        init(&mut ej);
        let mut jit = JitEngine::new(cfg).expect("jit");
        let ex = jit.run(&mut ej, budget).expect("jit run");
        assert_eq!(ex, e0, "{label}/{mode}: exit mismatch");
        assert_arm_parity(&format!("{label}/{mode}"), &ej, &t0);
        if mode == "t2_direct" {
            t2_direct_stats = *jit.stats();
        }
    }
    (t0, e0, t2_direct_stats)
}

#[test]
fn thumb2_it_eq_bleq_clears_it_context_on_not_taken_and_taken() {
    // 0x10000: cmp r4, #0                (00 2c)
    // 0x10002: it eq                     (08 bf)
    // 0x10004: bleq 0x10020              (00 f0 0c f8)
    // 0x10008: add.w r0, r5, #0x280000   (05 f5 20 10)
    // 0x1000c: adds r6, r6, r0           (36 18)
    // 0x1000e: adds r5, r5, #1           (01 35)
    // 0x10010: eors r4, r7               (7c 40)
    // 0x10012: subs r2, r2, #1           (01 3a)
    // 0x10014: bne 0x10000               (f4 d1)
    // 0x10016: bkpt #0                   (00 be)
    let code = from_hex("002c 08bf 00f00cf8 05f52010 3618 0135 7c40 013a f4d1 00be");
    // 0x10020 (Thumb callee):
    //   adds r3, r3, #7                  (07 33)
    //   adds r1, r1, #3                  (03 31)
    //   bx lr                            (70 47)
    let callee = from_hex("0733 0331 7047");

    for (isa_name, isa) in [("armv7", isa_arm_v7()), ("armv8m", isa_arm_v8m())] {
        for (case_name, r4_init, r7_toggle, iters) in [
            ("z0_not_taken", 1u128, 0u128, 16u128),
            ("z1_taken", 0u128, 0u128, 16u128),
            ("alternating", 1u128, 1u128, 20u128),
        ] {
            let label = format!("{isa_name}/{case_name}");
            let (t0, _e0, t2_stats) = run_all_tiers(
                &label,
                &isa,
                &code,
                Some((0x20, &callee)),
                0,
                |emu| {
                    emu.set_reg("r0", 0xDEAD_BEEF).expect("r0");
                    emu.set_reg("r1", 0).expect("r1");
                    emu.set_reg("r2", iters).expect("r2");
                    emu.set_reg("r3", 0).expect("r3");
                    emu.set_reg("r4", r4_init).expect("r4");
                    emu.set_reg("r5", 0x1000).expect("r5");
                    emu.set_reg("r6", 0).expect("r6");
                    emu.set_reg("r7", r7_toggle).expect("r7");
                },
                10_000,
            );
            // Verify `add.w r0, r5, #0x280000` actually executed on the final iteration!
            let expected_last_r0 = 0x1000 + (iters - 1) + 0x28_0000;
            assert_eq!(
                t0.get_reg("r0").expect("r0"),
                expected_last_r0,
                "{label}: add.w did not compute expected r0"
            );
            let expected_calls = match case_name {
                "z0_not_taken" => 0,
                "z1_taken" => iters,
                _ => iters / 2,
            };
            assert_eq!(
                t0.get_reg("r3").expect("r3"),
                expected_calls * 7,
                "{label}: callee call count mismatch"
            );
            assert!(
                t2_stats.tier2_entries >= 4,
                "{label}: expected Tier-2 execution: {t2_stats:?}"
            );
        }
    }
}

#[test]
fn thumb2_it_eq_blxeq_arm_target_bails_cleanly_without_corrupting_fallthrough_tmode() {
    // 0x10000: cmp r4, #0                (00 2c)
    // 0x10002: it eq                     (08 bf)
    // 0x10004: blxeq 0x10020 (ARM!)      (00 f0 0c e8)
    // 0x10008: add.w r0, r5, #0x280000   (05 f5 20 10)
    // 0x1000c: adds r6, r6, r0           (36 18)
    // 0x1000e: adds r5, r5, #1           (01 35)
    // 0x10010: eors r4, r7               (7c 40)
    // 0x10012: subs r2, r2, #1           (01 3a)
    // 0x10014: bne 0x10000               (f4 d1)
    // 0x10016: bkpt #0                   (00 be)
    let code = from_hex("002c 08bf 00f00ce8 05f52010 3618 0135 7c40 013a f4d1 00be");
    // 0x10020 (ARM callee, TMode = 0):
    //   add r3, r3, #7                   (07 30 83 e2)
    //   bx lr                            (1e ff 2f e1)
    let arm_callee = from_hex("073083e2 1eff2fe1");
    let isa = isa_arm_v7();

    for (case_name, r4_init, r7_toggle, iters) in [
        ("z0_not_taken", 1u128, 0u128, 12u128),
        ("z1_taken", 0u128, 0u128, 12u128),
        ("alternating", 1u128, 1u128, 16u128),
    ] {
        let label = format!("blxeq/{case_name}");
        let (t0, _e0, _t2_stats) = run_all_tiers(
            &label,
            &isa,
            &code,
            Some((0x20, &arm_callee)),
            0,
            |emu| {
                emu.set_reg("r0", 0xDEAD_BEEF).expect("r0");
                emu.set_reg("r2", iters).expect("r2");
                emu.set_reg("r3", 0).expect("r3");
                emu.set_reg("r4", r4_init).expect("r4");
                emu.set_reg("r5", 0x2000).expect("r5");
                emu.set_reg("r6", 0).expect("r6");
                emu.set_reg("r7", r7_toggle).expect("r7");
            },
            10_000,
        );
        assert_eq!(
            t0.get_reg("r0").expect("r0"),
            0x2000 + (iters - 1) + 0x28_0000,
            "{label}: add.w r0 mismatch"
        );
        let expected_calls = match case_name {
            "z0_not_taken" => 0,
            "z1_taken" => iters,
            _ => iters / 2,
        };
        assert_eq!(
            t0.get_reg("r3").expect("r3"),
            expected_calls * 7,
            "{label}: ARM callee call count mismatch"
        );
    }
}

#[test]
fn thumb2_vpush_d5_d15_88b_span_parity_and_fault_atomicity() {
    // In-page loop preceded by `push {r0}; pop {r0}` to warm the write TLB so the 88-byte
    // `StoreRamSpan` hits Tier-2's inline TLB fast path directly with zero bailouts:
    // 0x10000: push {r0}                 (01 b4)
    // 0x10002: pop {r0}                  (01 bc)
    // 0x10004: vpush {d5-d15}            (2d ed 16 5b)  ; 11 double regs = 88 bytes
    // 0x10008: add sp, #88               (16 b0)
    // 0x1000a: subs r2, r2, #1           (01 3a)
    // 0x1000c: bne 0x10004               (fa d1)
    // 0x1000e: bkpt #0                   (00 be)
    let code_in = from_hex("01b4 01bc 2ded165b 16b0 013a fad1 00be");
    // Direct loop (without warmup) for cross-page and cross-page fault tests:
    // 0x10000: vpush {d5-d15}            (2d ed 16 5b)
    // 0x10004: add sp, #88               (16 b0)
    // 0x10006: subs r2, r2, #1           (01 3a)
    // 0x10008: bne 0x10000               (fa d1)
    // 0x1000a: bkpt #0                   (00 be)
    let code = from_hex("2ded165b 16b0 013a fad1 00be");
    let isa = isa_arm_v8m();

    let init_vfp = |emu: &mut Emulator, sp_val: u64, iters: u128| {
        emu.set_reg("sp", u128::from(sp_val)).expect("sp");
        emu.set_reg("r2", iters).expect("r2");
        for idx in 5..=15u64 {
            let name = format!("d{idx}");
            let pat = 0x1122_3344_5566_7700u64 | idx | (idx << 32);
            emu.set_reg(&name, u128::from(pat)).expect(&name);
        }
    };

    // 1. In-page 88-byte vpush {d5-d15} parity across Tier-0, Tier-1, Tier-2 (0 Tier-2 bailouts!).
    let in_page_sp = DATA_ADDR + 0x400;
    let (mut t0_in, e0_in, _) = run_all_tiers(
        "vpush88/in_page",
        &isa,
        &code_in,
        None,
        1,
        |emu| init_vfp(emu, in_page_sp, 10),
        10_000,
    );
    let mut ej_in = make_thumb_emu(Arc::clone(&isa), &code_in, None, 1);
    init_vfp(&mut ej_in, in_page_sp, 10);
    let mut jit_in = JitEngine::new(JitConfig {
        enable_t1: false,
        enable_t2: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: 1,
        },
        ..JitConfig::default()
    })
    .expect("jit");
    let ex_in = jit_in.run(&mut ej_in, 10_000).expect("t2 in_page");
    assert_eq!(ex_in, e0_in, "vpush88 in_page exit");
    assert_eq!(
        jit_in.stats().bailouts,
        0,
        "vpush88 in-page inline TLB fast path must have 0 bailouts: {:?}",
        jit_in.stats()
    );
    assert!(
        jit_in.stats().tier2_insns >= 40,
        "vpush88 in-page must execute loop in Tier-2: {:?}",
        jit_in.stats()
    );
    let got_mem = read_ram(&mut ej_in, in_page_sp - 88, 88);
    let exp_mem = read_ram(&mut t0_in, in_page_sp - 88, 88);
    assert_eq!(got_mem, exp_mem, "vpush88 in_page stack bytes mismatch");
    for idx in 5..=15u64 {
        let off = ((idx - 5) * 8) as usize;
        let word = u64::from_le_bytes(got_mem[off..off + 8].try_into().expect("8B"));
        assert_eq!(word, 0x1122_3344_5566_7700u64 | idx | (idx << 32));
    }

    // 2. Cross-page 88-byte vpush {d5-d15} across 2 mapped pages (48B page 0 + 40B page 1).
    let cross_sp = DATA_ADDR + PAGE_BYTES + 40;
    let (mut t0_x, e0_x, _) = run_all_tiers(
        "vpush88/cross_page",
        &isa,
        &code,
        None,
        2,
        |emu| init_vfp(emu, cross_sp, 6),
        10_000,
    );
    let mut ej_x = make_thumb_emu(Arc::clone(&isa), &code, None, 2);
    init_vfp(&mut ej_x, cross_sp, 6);
    let mut jit_x = JitEngine::new(JitConfig {
        enable_t1: false,
        enable_t2: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: 1,
        },
        ..JitConfig::default()
    })
    .expect("jit");
    let ex_x = jit_x.run(&mut ej_x, 10_000).expect("t2 cross");
    assert_eq!(ex_x, e0_x, "vpush88 cross exit");
    assert_eq!(
        read_ram(&mut ej_x, cross_sp - 88, 88),
        read_ram(&mut t0_x, cross_sp - 88, 88),
        "vpush88 cross_page stack bytes mismatch"
    );

    // 3. Cross-page fault atomicity: only page 0 mapped; upper 40 bytes unmapped -> clean fault
    //    at `0x10000` with `sp` and page 0 bytes completely untouched!
    let mut t0_f = make_thumb_emu(Arc::clone(&isa), &code, None, 1);
    init_vfp(&mut t0_f, cross_sp, 2);
    let e0_f = t0_f.run(100);
    assert!(
        matches!(e0_f, EmuExit::MemFault { .. }),
        "expected mem fault: {e0_f:?}"
    );
    let mut ej_f = make_thumb_emu(Arc::clone(&isa), &code, None, 1);
    init_vfp(&mut ej_f, cross_sp, 2);
    let mut jit_f = JitEngine::new(JitConfig {
        enable_t1: false,
        enable_t2: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: 1,
        },
        ..JitConfig::default()
    })
    .expect("jit");
    let ex_f = jit_f.run(&mut ej_f, 100).expect("t2 fault");
    assert_eq!(ex_f, e0_f, "vpush88 fault exit mismatch");
    assert_arm_parity("vpush88/fault", &ej_f, &t0_f);
    assert_eq!(ej_f.pc().offset, CODE_ADDR, "fault PC must point to vpush");
    assert_eq!(
        ej_f.get_reg("sp").expect("sp"),
        u128::from(cross_sp),
        "sp must roll back atomically on cross-page vpush fault"
    );
    assert_eq!(
        read_ram(&mut ej_f, cross_sp - 88, 48),
        vec![0u8; 48],
        "page 0 bytes must stay zero on atomic vpush cross-page fault"
    );
}
