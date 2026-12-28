//! Real 4-ISA `Tier-0 == Tier-1 == Tier-2` differential execution tests against Ghidra SLEIGH
//! specs (`x86_64`, `aarch64`, `arm`, `riscv64`).
//!
//! Skipped cleanly unless `GONDELI_SLEIGH_DIR` is set. Each ISA is compiled, executed, and
//! dropped sequentially so peak RSS stays well below 1,024 MiB.

use std::env;
use std::path::PathBuf;
use std::sync::Arc;

use gndli_core::Address;
use gndli_emu::{EmuExit, Emulator, PagePerm};
use gndli_jit::{JitConfig, JitEngine, TierPolicy};
use gndli_sleigh::{CompiledIsa, LanguageRegistry};

fn load_isa_from(
    env_var: &str,
    lang_id: &str,
    compiler_id: Option<&str>,
) -> Option<Arc<CompiledIsa>> {
    let dir = env::var_os(env_var)?;
    let path = PathBuf::from(dir);
    assert!(
        path.is_dir(),
        "{env_var}={} is not a directory",
        path.display()
    );
    let mut reg = LanguageRegistry::new();
    let count = reg.scan_processors_dir(&path).expect("scan processors dir");
    assert!(count > 0);
    let isa = reg
        .load_language(lang_id, compiler_id)
        .unwrap_or_else(|err| panic!("failed to load {lang_id}: {err}"));
    Some(Arc::new(isa))
}

fn load_isa(lang_id: &str, compiler_id: Option<&str>) -> Option<Arc<CompiledIsa>> {
    load_isa_from("GONDELI_SLEIGH_DIR", lang_id, compiler_id)
}

fn load_sla_v4(lang_id: &str, compiler_id: Option<&str>) -> Option<Arc<CompiledIsa>> {
    load_isa_from("GONDELI_GHIDRA_SLA_DIR", lang_id, compiler_id)
}

fn run_case(
    isa: &Arc<CompiledIsa>,
    code: &[u8],
    base: u64,
    init: impl Fn(&mut Emulator),
    cfg: JitConfig,
    steps: u64,
    thumb: bool,
) -> (EmuExit, [u8; 32], u64, u64, u64, u64) {
    let mut emu = Emulator::from_compiled_isa(Arc::clone(isa));
    let space = isa.info().default_space;
    let code_addr = Address {
        space,
        offset: base,
    };
    emu.mmu_mut()
        .map_range(
            code_addr,
            0x2000,
            PagePerm::READ | PagePerm::WRITE | PagePerm::EXEC | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut().write_bytes(code_addr, code).expect("write");
    let stack_addr = Address {
        space,
        offset: 0x1_0000,
    };
    emu.mmu_mut()
        .map_range(
            stack_addr,
            0x2000,
            PagePerm::READ | PagePerm::WRITE | PagePerm::INIT,
        )
        .expect("map stack");
    if thumb {
        let mut ctx = isa.info().default_context;
        isa.info()
            .set_context_field(&mut ctx, "TMode", 1)
            .expect("set TMode");
        emu.set_context(ctx);
    }
    emu.set_pc(code_addr);
    init(&mut emu);
    let mut engine = JitEngine::new(cfg).expect("engine");
    let exit = engine.run(&mut emu, steps).expect("run");
    assert!(engine.check_no_rwx().is_empty(), "RWX mapping detected");
    (
        exit,
        emu.cpu().arch_digest(),
        emu.pc().offset,
        emu.icount(),
        engine.stats().tier1_insns,
        engine.stats().tier2_insns,
    )
}

fn check_3tier(
    label: &str,
    isa: &Arc<CompiledIsa>,
    code: &[u8],
    init: impl Fn(&mut Emulator),
    steps: u64,
    thumb: bool,
) {
    let cfg_t0 = JitConfig::interpreter_only();
    let cfg_t1 = JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: u64::MAX,
        },
        enable_t1: true,
        enable_t2: false,
        arena_bytes: 8 * 1024 * 1024,
        slab_bytes: 64 * 1024,
        ..JitConfig::default()
    };
    let cfg_t2 = JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: u64::MAX,
            t2_threshold: 1,
        },
        enable_t1: false,
        enable_t2: true,
        arena_bytes: 8 * 1024 * 1024,
        slab_bytes: 64 * 1024,
        ..JitConfig::default()
    };
    let (x0, d0, p0, i0, _, _) = run_case(isa, code, 0x1000, &init, cfg_t0, steps, thumb);
    let (x1, d1, p1, i1, t1_insns, _) = run_case(isa, code, 0x1000, &init, cfg_t1, steps, thumb);
    let (x2, d2, p2, i2, _, t2_insns) = run_case(isa, code, 0x1000, &init, cfg_t2, steps, thumb);
    assert_eq!((&x0, d0, p0, i0), (&x1, d1, p1, i1), "{label}: T0 != T1");
    assert_eq!((&x0, d0, p0, i0), (&x2, d2, p2, i2), "{label}: T0 != T2");
    #[cfg(all(feature = "cit-runtime", target_arch = "x86_64"))]
    assert!(t1_insns > 0, "{label}: expected Tier-1 to retire > 0 insns");
    #[cfg(feature = "cranelift")]
    assert!(t2_insns > 0, "{label}: expected Tier-2 to retire > 0 insns");
    let _used = (t1_insns, t2_insns);
}

#[test]
fn real_four_isa_parity_t0_t1_t2() {
    // 1. x86_64: sum 1..=10 loop + push/pop + hlt
    //   xor eax, eax; mov ecx, 10; loop: add eax, ecx; push rax; pop rdx; dec ecx; jnz loop; hlt
    if let Some(isa) = load_isa("x86:LE:64:default", Some("gcc")) {
        let code: &[u8] = &[
            0x31, 0xC0, // xor eax, eax
            0xB9, 0x0A, 0x00, 0x00, 0x00, // mov ecx, 10
            0x01, 0xC8, // add eax, ecx
            0x50, // push rax
            0x5A, // pop rdx
            0xFF, 0xC9, // dec ecx
            0x75, 0xF8, // jnz -8 (to add eax, ecx)
            0xF4, // hlt
        ];
        check_3tier(
            "x86_64",
            &isa,
            code,
            |e| {
                e.set_reg("RSP", 0x1_1000).expect("rsp");
            },
            200,
            false,
        );
    } else {
        return;
    }

    // 2. AArch64: sum 1..=10 loop
    //   mov x0, #0; mov x1, #10; loop: add x0, x0, x1; subs x1, x1, #1; b.ne loop
    if let Some(isa) = load_isa("AARCH64:LE:64:v8A", Some("default")) {
        let words: &[u32] = &[
            0xD280_0000, // mov x0, #0
            0xD280_0141, // mov x1, #10
            0x8B01_0000, // add x0, x0, x1
            0xF100_0421, // subs x1, x1, #1
            0x54FF_FFC1, // b.ne -8
            0xD503_201F, // nop
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        check_3tier("aarch64", &isa, &code, |_| {}, 32, false);
    }

    // 3. ARM (ARM32): sum 1..=10 loop
    //   mov r0, #0; mov r1, #10; loop: add r0, r0, r1; subs r1, r1, #1; bne loop
    if let Some(isa) = load_isa("ARM:LE:32:v8", Some("default")) {
        let words: &[u32] = &[
            0xE3A0_0000, // mov r0, #0
            0xE3A0_100A, // mov r1, #10
            0xE080_0001, // add r0, r0, r1
            0xE251_1001, // subs r1, r1, #1
            0x1AFF_FFFC, // bne -16 + 8 = -8
            0xE1A0_0000, // nop
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        check_3tier("arm32", &isa, &code, |_| {}, 32, false);
    }

    // 4. RISC-V 64: sum 1..=10 loop (including zero-reg write via addi x0, x0, 0)
    //   addi a0, x0, 0; addi a1, x0, 10; loop: add a0, a0, a1; addi a1, a1, -1; bne a1, x0, -8
    if let Some(isa) = load_isa("RISCV:LE:64:default", None) {
        let words: &[u32] = &[
            0x0000_0513, // addi x10, x0, 0
            0x00A0_0593, // addi x11, x0, 10
            0x00B5_0533, // add x10, x10, x11
            0xFFF5_8593, // addi x11, x11, -1
            0xFE05_9CE3, // bne x11, x0, -8
            0x0000_0013, // nop (addi x0, x0, 0)
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        check_3tier("riscv64", &isa, &code, |_| {}, 32, false);
    }
}

#[test]
fn real_x86_64_sla_v4_rip_relative_jit_parity_and_fault_rollback() {
    let Some(isa) = load_sla_v4("x86:LE:64:default", Some("gcc")) else {
        return;
    };
    let space = isa.info().default_space;
    // 0x1000: mov rax, [rip + 0xff9]            -> load  [0x2000] = 19 (len 7)
    // 0x1007: add rax, [rip + 0xffa]            -> add   [0x2008] = 23 -> 42 (len 7)
    // 0x100e: mov [rip + 0xffb], rax            -> store [0x2010] = 42 (len 7)
    // 0x1015: add [rip + 0xff4], rax            -> RMW   [0x2010] = 84 (len 7)
    // 0x101c: inc qword ptr [rip + 0xfed]       -> RMW   [0x2010] = 85 (len 7)
    // 0x1023: cmp qword ptr [rip + 0xfe5], 0x55 -> cmp   [0x2010], 85  (len 8)
    // 0x102b: jmp qword ptr [rip + 0xfe7]       -> jmp  *[0x2018] = 0x1040 (len 6)
    // 0x1031..0x1040: nop (x15)
    // 0x1040: hlt
    let code: &[u8] = &[
        0x48, 0x8B, 0x05, 0xF9, 0x0F, 0x00, 0x00, 0x48, 0x03, 0x05, 0xFA, 0x0F, 0x00, 0x00, 0x48,
        0x89, 0x05, 0xFB, 0x0F, 0x00, 0x00, 0x48, 0x01, 0x05, 0xF4, 0x0F, 0x00, 0x00, 0x48, 0xFF,
        0x05, 0xED, 0x0F, 0x00, 0x00, 0x48, 0x83, 0x3D, 0xE5, 0x0F, 0x00, 0x00, 0x55, 0xFF, 0x25,
        0xE7, 0x0F, 0x00, 0x00, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        0x90, 0x90, 0x90, 0x90, 0xF4,
    ];
    let init = |emu: &mut Emulator| {
        emu.mmu_mut()
            .write_bytes(
                Address {
                    space,
                    offset: 0x2000,
                },
                &19u64.to_le_bytes(),
            )
            .expect("write 0x2000");
        emu.mmu_mut()
            .write_bytes(
                Address {
                    space,
                    offset: 0x2008,
                },
                &23u64.to_le_bytes(),
            )
            .expect("write 0x2008");
        emu.mmu_mut()
            .write_bytes(
                Address {
                    space,
                    offset: 0x2018,
                },
                &0x1040u64.to_le_bytes(),
            )
            .expect("write got");
    };
    let (x0, d0, p0, i0, _, _) = run_case(
        &isa,
        code,
        0x1000,
        init,
        JitConfig::interpreter_only(),
        16,
        false,
    );
    let (x1, d1, p1, i1, t1_insns, _) = run_case(
        &isa,
        code,
        0x1000,
        init,
        JitConfig {
            policy: TierPolicy::Deterministic {
                t1_threshold: 0,
                t2_threshold: u64::MAX,
            },
            enable_t1: true,
            enable_t2: false,
            arena_bytes: 8 * 1024 * 1024,
            slab_bytes: 64 * 1024,
            ..JitConfig::default()
        },
        16,
        false,
    );
    assert_eq!((&x0, d0, p0, i0), (&x1, d1, p1, i1), "rip-rel T0 != T1");
    #[cfg(all(feature = "cit-runtime", target_arch = "x86_64"))]
    assert_eq!(
        t1_insns, 7,
        "all 7 RIP-relative insns (incl. RMW) should run in Tier-1"
    );
    let _used_t1 = t1_insns;

    // Verify zero bailouts (except the terminating HLT) and exact stored value at 0x2010.
    let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
    let base = Address {
        space,
        offset: 0x1000,
    };
    emu.mmu_mut()
        .map_range(
            base,
            0x2000,
            PagePerm::READ | PagePerm::WRITE | PagePerm::EXEC | PagePerm::INIT,
        )
        .expect("map");
    emu.mmu_mut().write_bytes(base, code).expect("write code");
    init(&mut emu);
    emu.set_pc(base);
    let mut eng = JitEngine::new(JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: u64::MAX,
            t2_threshold: 0,
        },
        enable_t1: false,
        enable_t2: true,
        ..JitConfig::default()
    })
    .expect("engine");
    assert_eq!(eng.run(&mut emu, 16).expect("run"), EmuExit::Halted);
    assert_eq!(emu.get_reg("RAX").expect("RAX"), 42);
    assert_eq!(emu.get_reg("ZF").expect("ZF"), 1);
    let mut stored = [0u8; 8];
    emu.mmu_mut()
        .read_bytes(
            Address {
                space,
                offset: 0x2010,
            },
            &mut stored,
        )
        .expect("read stored");
    assert_eq!(u64::from_le_bytes(stored), 85);
    #[cfg(feature = "cranelift")]
    assert_eq!(
        eng.stats().tier2_insns,
        7,
        "all 7 RIP-relative instructions (incl. RMW) should execute in Tier-2 without bailout (stats={:?})",
        eng.stats()
    );

    // Unmapped RIP-relative read/write must fault with identical state across T0/T1/T2.
    // 0x1000: mov rax, [rip + 0x5ff9] -> [0x7000] (unmapped)
    let fault_code: &[u8] = &[0x48, 0x8B, 0x05, 0xF9, 0x5F, 0x00, 0x00];
    let (x0, d0, p0, i0, _, _) = run_case(
        &isa,
        fault_code,
        0x1000,
        |e| e.set_reg("RAX", 0x99).expect("RAX"),
        JitConfig::interpreter_only(),
        4,
        false,
    );
    let (x2, d2, p2, i2, _, _) = run_case(
        &isa,
        fault_code,
        0x1000,
        |e| e.set_reg("RAX", 0x99).expect("RAX"),
        JitConfig {
            policy: TierPolicy::Deterministic {
                t1_threshold: u64::MAX,
                t2_threshold: 0,
            },
            enable_t1: false,
            enable_t2: true,
            ..JitConfig::default()
        },
        4,
        false,
    );
    assert!(matches!(x0, EmuExit::MemFault { addr, .. } if addr.offset == 0x7000));
    assert_eq!((&x0, d0, p0, i0), (&x2, d2, p2, i2));

    // Read-only RIP-relative RMW (`inc qword ptr [rip + 0x1ff9]` -> [0x3000]) must fault and
    // roll back flags identically across T0 and T2.
    let ro_code: &[u8] = &[0x48, 0xFF, 0x05, 0xF9, 0x1F, 0x00, 0x00];
    let init_ro = |e: &mut Emulator| {
        e.mmu_mut()
            .map_range(
                Address {
                    space,
                    offset: 0x3000,
                },
                0x1000,
                PagePerm::READ | PagePerm::INIT,
            )
            .expect("map ro");
        e.set_reg("ZF", 1).expect("ZF");
    };
    let (rx0, rd0, rp0, ri0, _, _) = run_case(
        &isa,
        ro_code,
        0x1000,
        init_ro,
        JitConfig::interpreter_only(),
        4,
        false,
    );
    let (rx2, rd2, rp2, ri2, _, _) = run_case(
        &isa,
        ro_code,
        0x1000,
        init_ro,
        JitConfig {
            policy: TierPolicy::Deterministic {
                t1_threshold: u64::MAX,
                t2_threshold: 0,
            },
            enable_t1: false,
            enable_t2: true,
            ..JitConfig::default()
        },
        4,
        false,
    );
    assert!(matches!(rx0, EmuExit::MemFault { addr, .. } if addr.offset == 0x3000));
    assert_eq!((&rx0, rd0, rp0, ri0), (&rx2, rd2, rp2, ri2));

    // AArch64 PC-relative literal load (`ldr x0, [pc, #0x100]`) stays compiled in Tier-2.
    if let Some(a64) = load_isa("AARCH64:LE:64:v8A", Some("default")) {
        let a64_sp = a64.info().default_space;
        // 0x1000: ldr x0, [pc, #0x100]; 0x1004: nop; 0x1008: b 0x1010
        let words: &[u32] = &[0x5800_0800, 0xD503_201F, 0x1400_0002];
        let a64_code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut a64_emu = Emulator::from_compiled_isa(Arc::clone(&a64));
        let a64_base = Address {
            space: a64_sp,
            offset: 0x1000,
        };
        a64_emu
            .mmu_mut()
            .map_range(
                a64_base,
                0x2000,
                PagePerm::READ | PagePerm::WRITE | PagePerm::EXEC | PagePerm::INIT,
            )
            .expect("map a64");
        a64_emu
            .mmu_mut()
            .write_bytes(a64_base, &a64_code)
            .expect("write a64 code");
        let want = 0xCAFE_BABE_1234_5678u64;
        a64_emu
            .mmu_mut()
            .write_bytes(
                Address {
                    space: a64_sp,
                    offset: 0x1100,
                },
                &want.to_le_bytes(),
            )
            .expect("write literal");
        a64_emu.set_pc(a64_base);
        let mut a64_eng = JitEngine::new(JitConfig {
            policy: TierPolicy::Deterministic {
                t1_threshold: u64::MAX,
                t2_threshold: 0,
            },
            enable_t1: false,
            enable_t2: true,
            ..JitConfig::default()
        })
        .expect("a64 eng");
        assert_eq!(
            a64_eng.run(&mut a64_emu, 3).expect("a64 run"),
            EmuExit::StepLimit
        );
        assert_eq!(a64_emu.get_reg("x0").expect("x0"), u128::from(want));
        assert_eq!(a64_emu.pc().offset, 0x1010);
        #[cfg(feature = "cranelift")]
        assert_eq!(
            a64_eng.stats().tier2_insns,
            3,
            "a64 ldr literal block should stay in Tier-2 (stats={:?})",
            a64_eng.stats()
        );
    }
}

#[test]
fn real_aarch64_stp_ldp_pair_coalescing_jit_parity_and_cross_page_fault() {
    let Some(isa) = load_isa("AARCH64:LE:64:v8A", Some("default")) else {
        return;
    };
    let space = isa.info().default_space;
    // 0x1000: ldp w4, w3, [x1]        (29400c24)
    // 0x1004: stp w3, w4, [x1]        (29001023) - swap 32-bit pair in place
    // 0x1008: stp w3, w4, [x1, #8]!   (29811023) - pre-indexed pair store
    // 0x100c: stp w4, w3, [x1], #8    (28810c24) - post-indexed pair store
    // 0x1010: b 0x1018                (14000002)
    let words: &[u32] = &[
        0x2940_0C24,
        0x2900_1023,
        0x2981_1023,
        0x2881_0C24,
        0x1400_0002,
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let init = |e: &mut Emulator| {
        e.set_reg("x1", 0x1_0000).expect("x1");
        e.mmu_mut()
            .write_bytes(
                Address {
                    space,
                    offset: 0x1_0000,
                },
                &0xAAAA_BBBBu32.to_le_bytes(),
            )
            .expect("w0");
        e.mmu_mut()
            .write_bytes(
                Address {
                    space,
                    offset: 0x1_0004,
                },
                &0xCCCC_DDDDu32.to_le_bytes(),
            )
            .expect("w1");
    };
    let (x0, d0, p0, i0, _, _) = run_case(
        &isa,
        &code,
        0x1000,
        init,
        JitConfig::interpreter_only(),
        5,
        false,
    );
    let (x1, d1, p1, i1, t1_insns, _) = run_case(
        &isa,
        &code,
        0x1000,
        init,
        JitConfig {
            policy: TierPolicy::Deterministic {
                t1_threshold: 0,
                t2_threshold: u64::MAX,
            },
            enable_t1: true,
            enable_t2: false,
            arena_bytes: 8 * 1024 * 1024,
            slab_bytes: 64 * 1024,
            ..JitConfig::default()
        },
        5,
        false,
    );
    let (x2, d2, p2, i2, _, t2_insns) = run_case(
        &isa,
        &code,
        0x1000,
        init,
        JitConfig {
            policy: TierPolicy::Deterministic {
                t1_threshold: u64::MAX,
                t2_threshold: 0,
            },
            enable_t1: false,
            enable_t2: true,
            arena_bytes: 8 * 1024 * 1024,
            slab_bytes: 64 * 1024,
            ..JitConfig::default()
        },
        5,
        false,
    );
    assert_eq!((&x0, d0, p0, i0), (&x1, d1, p1, i1), "a64 stp/ldp T0 != T1");
    assert_eq!((&x0, d0, p0, i0), (&x2, d2, p2, i2), "a64 stp/ldp T0 != T2");
    #[cfg(all(feature = "cit-runtime", target_arch = "x86_64"))]
    assert_eq!(
        t1_insns, 5,
        "all 5 a64 ldp/stp insns should execute in Tier-1"
    );
    #[cfg(feature = "cranelift")]
    assert_eq!(
        t2_insns, 5,
        "all 5 a64 ldp/stp insns should execute in Tier-2"
    );
    let _used = (t1_insns, t2_insns);

    // Cross-page fault on pre-indexed `stp w3, w4, [x1, #8]!` where [0x1_1ffc] is writable and
    // [0x1_2000] is unmapped: must leave [0x1_1ffc] untouched and roll back x1 identically on T0/T2.
    let fault_words: &[u32] = &[0x2981_1023, 0x1400_0001];
    let fault_code: Vec<u8> = fault_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let init_fault = |e: &mut Emulator| {
        e.set_reg("x1", 0x1_1FF4).expect("x1");
        e.set_reg("x3", 0x1111_2222).expect("x3");
        e.set_reg("x4", 0x3333_4444).expect("x4");
        e.mmu_mut()
            .write_bytes(
                Address {
                    space,
                    offset: 0x1_1FFC,
                },
                &0x5555_6666u32.to_le_bytes(),
            )
            .expect("sentinel");
    };
    let (fx0, fd0, fp0, fi0, _, _) = run_case(
        &isa,
        &fault_code,
        0x1000,
        init_fault,
        JitConfig::interpreter_only(),
        2,
        false,
    );
    let (fx2, fd2, fp2, fi2, _, _) = run_case(
        &isa,
        &fault_code,
        0x1000,
        init_fault,
        JitConfig {
            policy: TierPolicy::Deterministic {
                t1_threshold: u64::MAX,
                t2_threshold: 0,
            },
            enable_t1: false,
            enable_t2: true,
            ..JitConfig::default()
        },
        2,
        false,
    );
    assert!(matches!(fx0, EmuExit::MemFault { addr, .. } if addr.offset == 0x1_2000));
    assert_eq!((&fx0, fd0, fp0, fi0), (&fx2, fd2, fp2, fi2));
}

struct ArmRunOutcome {
    exit: EmuExit,
    digest: [u8; 32],
    pc: u64,
    icount: u64,
    r0: u64,
    #[cfg(feature = "cranelift")]
    tier2_compiles: u64,
    #[cfg(feature = "cranelift")]
    tier2_insns: u64,
}

fn run_arm_with_stats(
    isa: &Arc<CompiledIsa>,
    code: &[u8],
    cfg: JitConfig,
    steps: u64,
    thumb: bool,
) -> ArmRunOutcome {
    const BASE: u64 = 0x1000;
    let mut emu = Emulator::from_compiled_isa(Arc::clone(isa));
    let space = isa.info().default_space;
    let code_addr = Address {
        space,
        offset: BASE,
    };
    emu.mmu_mut()
        .map_range(
            code_addr,
            0x2000,
            PagePerm::READ | PagePerm::WRITE | PagePerm::EXEC | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut().write_bytes(code_addr, code).expect("write");
    if thumb {
        let mut ctx = isa.info().default_context;
        isa.info()
            .set_context_field(&mut ctx, "TMode", 1)
            .expect("set TMode");
        emu.set_context(ctx);
    }
    emu.set_pc(code_addr);
    let mut engine = JitEngine::new(cfg).expect("engine");
    let exit = engine.run(&mut emu, steps).expect("run");
    assert!(engine.check_no_rwx().is_empty(), "RWX mapping detected");
    #[cfg(feature = "cranelift")]
    let stats = *engine.stats();
    ArmRunOutcome {
        exit,
        digest: emu.cpu().arch_digest(),
        pc: emu.pc().offset,
        icount: emu.icount(),
        r0: emu.get_reg("r0").expect("r0") as u64,
        #[cfg(feature = "cranelift")]
        tier2_compiles: stats.tier2_compiles,
        #[cfg(feature = "cranelift")]
        tier2_insns: stats.tier2_insns,
    }
}

#[test]
fn real_arm32_sla_v4_blcond_diamond_and_branch_into_it_parity() {
    let Some(isa) = load_sla_v4("ARM:LE:32:v8", Some("default")) else {
        return;
    };
    let cfg_t1 = JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: u64::MAX,
        },
        enable_t1: true,
        enable_t2: false,
        ..JitConfig::default()
    };
    let cfg_t2 = JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: u64::MAX,
            t2_threshold: 1,
        },
        enable_t1: false,
        enable_t2: true,
        ..JitConfig::default()
    };
    // 20-insn ARM32 `bleq` fallthrough diamond (200 iters):
    //   odd (100): adds r7, r4, #1; add r0, r0, #1; b merge
    //   even %4==0 (50): bleq helper (+2, cmp r5, r5 [Z=1], bx lr) -> merge addeq +1
    //   even %4==2 (50): bleq not taken -> falls through to merge with Z=0
    // Expected r0 = 100 + 50 * 3 = 250.
    const BLEQ_DIAMOND: [u8; 80] = [
        0x00, 0x00, 0xa0, 0xe3, 0xc8, 0x40, 0xa0, 0xe3, 0x01, 0x50, 0xa0, 0xe3, 0x02, 0x60, 0xa0,
        0xe3, 0x01, 0x00, 0x14, 0xe3, 0x06, 0x00, 0x00, 0x1a, 0x06, 0x00, 0x55, 0xe1, 0x02, 0x00,
        0x14, 0xe3, 0x07, 0x00, 0x00, 0x0b, 0x01, 0x00, 0x80, 0x02, 0x01, 0x40, 0x54, 0xe2, 0xf7,
        0xff, 0xff, 0x1a, 0x02, 0x00, 0x00, 0xea, 0x01, 0x70, 0x94, 0xe2, 0x01, 0x00, 0x80, 0xe2,
        0xf8, 0xff, 0xff, 0xea, 0x70, 0x00, 0x20, 0xe1, 0x02, 0x00, 0x80, 0xe2, 0x05, 0x00, 0x55,
        0xe1, 0x1e, 0xff, 0x2f, 0xe1,
    ];
    let t0 = run_arm_with_stats(
        &isa,
        &BLEQ_DIAMOND,
        JitConfig::interpreter_only(),
        20_000,
        false,
    );
    let t1 = run_arm_with_stats(&isa, &BLEQ_DIAMOND, cfg_t1, 20_000, false);
    let t2 = run_arm_with_stats(&isa, &BLEQ_DIAMOND, cfg_t2, 20_000, false);
    assert_eq!(t0.r0, 250, "expected r0 == 250 on ARM32 bleq diamond");
    assert_eq!(
        (&t0.exit, t0.digest, t0.pc, t0.icount),
        (&t1.exit, t1.digest, t1.pc, t1.icount)
    );
    assert_eq!(
        (&t0.exit, t0.digest, t0.pc, t0.icount),
        (&t2.exit, t2.digest, t2.pc, t2.icount)
    );
    #[cfg(feature = "cranelift")]
    assert!(
        t2.tier2_compiles >= 1 && t2.tier2_insns > 0,
        "expected Tier-2 to compile ARM32 bleq diamond (compiles={}, insns={})",
        t2.tier2_compiles,
        t2.tier2_insns
    );

    // Thumb-2 branch-into-IT loop: even iterations enter `it eq; adds r0, #1` with Z=0 (skipped),
    // odd iterations jump directly into `adds r0, #1` without IT context (executed).
    const THUMB_BRANCH_INTO_IT: [u8; 28] = [
        0x00, 0x20, 0x28, 0x24, 0x01, 0x21, 0x21, 0x40, 0x00, 0x29, 0x05, 0xd1, 0x09, 0x29, 0x08,
        0xbf, 0x01, 0x30, 0x01, 0x3c, 0xf6, 0xd1, 0x00, 0xe0, 0xfa, 0xe7, 0x00, 0xbe,
    ];
    let it0 = run_arm_with_stats(
        &isa,
        &THUMB_BRANCH_INTO_IT,
        JitConfig::interpreter_only(),
        10_000,
        true,
    );
    let it1 = run_arm_with_stats(&isa, &THUMB_BRANCH_INTO_IT, cfg_t1, 10_000, true);
    let it2 = run_arm_with_stats(&isa, &THUMB_BRANCH_INTO_IT, cfg_t2, 10_000, true);
    assert_eq!(it0.r0, 20, "expected r0 == 20 on Thumb-2 branch-into-IT");
    assert_eq!(
        (&it0.exit, it0.digest, it0.pc, it0.icount),
        (&it1.exit, it1.digest, it1.pc, it1.icount)
    );
    assert_eq!(
        (&it0.exit, it0.digest, it0.pc, it0.icount),
        (&it2.exit, it2.digest, it2.pc, it2.icount)
    );
}
