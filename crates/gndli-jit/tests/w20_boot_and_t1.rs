// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 20 Tracks 2 + 4 regression tests:
//! 1. EL2 `!cur_paging` TLB flush preserves cached EL1 high-VA code blocks while still catching
//!    both EL1 page-table PA remaps and unpaged EL2 physical-address SMC writes.
//! 2. Branch-tolerant LL/SC pairing across early-exit `CBranch`es on real `AArch64`
//!    (`ldaxr`/`stlxr`, 2-branch `cbz`+`b.ne`, `ldaxp`/`stlxp`, `clrex`, `!single_vcpu`) and
//!    `RISC-V64` (`lr.d.aq`/`sc.d.rl`).
//! 3. Tier-1 `x86_64` wide memory ops (`LoadRamPair`, `StoreRamPair`, `StoreRamQuad`), `UMulHi`,
//!    `UDiv128`/`SDiv128`, and `RegValCache` partial-register / helper-call / branch-merge
//!    soundness against the Tier-0 oracle.

#![forbid(unsafe_code)]
#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use gndli_core::{Address, AddressSpaceId, MmuMode};
use gndli_emu::{
    EmuExit, Emulator, MemFaultKind, PagePerm, PhysReadCallback, PhysWriteCallback, VaAccess,
    VaTranslation, VaTranslator,
};
use gndli_jit::{JitConfig, JitEngine, TierPolicy};
use gndli_sleigh::{CompiledIsa, LanguageRegistry};

fn load_isa(lang_id: &str, compiler: Option<&str>) -> Arc<CompiledIsa> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
    let mut reg = LanguageRegistry::new();
    assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
    Arc::new(reg.load_language(lang_id, compiler).expect("load isa"))
}

fn a64_isa() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("AARCH64:LE:64:v8A", Some("default"))))
}

fn rv64_isa() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("RISCV:LE:64:default", None)))
}

fn x64_isa() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("x86:LE:64:default", Some("gcc"))))
}

fn tier1_only_config(single_vcpu: bool) -> JitConfig {
    JitConfig {
        enable_t1: true,
        enable_t2: false,
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: u64::MAX,
        },
        single_vcpu,
        deterministic: true,
        ..JitConfig::default()
    }
}

fn write_words(emu: &mut Emulator, base: u64, words: &[u32]) {
    let sp = emu.isa_info().default_space;
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    emu.mmu_mut()
        .write_bytes(Address::new(sp, base), &bytes)
        .expect("write words");
}

struct El1HighVaTranslator {
    el1_va_page: u64,
    el1_pa_page: Arc<AtomicU64>,
}

impl VaTranslator for El1HighVaTranslator {
    fn is_enabled(&self) -> bool {
        true
    }

    fn translate(
        &self,
        _space: AddressSpaceId,
        va: u64,
        _access: VaAccess,
        _phys_read: PhysReadCallback<'_>,
        _phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        Ok(VaTranslation {
            paddr: va,
            page_size: 4_096,
            writable: true,
            executable: true,
        })
    }

    fn translate_in_mode(
        &self,
        mode: MmuMode,
        _space: AddressSpaceId,
        va: u64,
        _access: VaAccess,
        _phys_read: PhysReadCallback<'_>,
        _phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        let va_page = va & !0xFFF;
        if mode == MmuMode(1) && va_page == self.el1_va_page {
            let pa_page = self.el1_pa_page.load(Ordering::Acquire);
            return Ok(VaTranslation {
                paddr: pa_page | (va & 0xFFF),
                page_size: 4_096,
                writable: true,
                executable: true,
            });
        }
        Ok(VaTranslation {
            paddr: va,
            page_size: 4_096,
            writable: true,
            executable: true,
        })
    }
}

/// Target 1 regression test: EL1 high-VA blocks must survive EL2 `!cur_paging` TLB flushes, yet
/// MUST be invalidated if EL2 remaps their PA OR modifies their physical backing code bytes!
#[test]
fn el2_unpaged_tlb_flush_preserves_el1_blocks_and_catches_remap_and_smc() {
    const EL1_VA: u64 = 0xFFFF_8000_0000_1000;
    const EL1_PA_A: u64 = 0x0010_0000;
    const EL1_PA_B: u64 = 0x0010_1000;
    const EL2_PA: u64 = 0x0020_0000;

    let isa = a64_isa();
    let sp = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(isa);
    let rwx = PagePerm::READ | PagePerm::WRITE | PagePerm::EXEC | PagePerm::INIT;
    for base in [EL1_PA_A, EL1_PA_B, EL2_PA] {
        emu.mmu_mut()
            .map_range(Address::new(sp, base), 0x1000, rwx)
            .expect("map");
    }

    // PA_A: `movz x0, #0x1111; b .` (loops in place after setting x0 = 0x1111)
    let code_a: [u32; 2] = [0xD282_2220, 0x1400_0000];
    // PA_B: `movz x0, #0x2222; b .`
    let code_b: [u32; 2] = [0xD284_4440, 0x1400_0000];
    // PA_B patched via unpaged SMC: `movz x0, #0x3333; b .`
    let code_c: [u32; 2] = [0xD286_6660, 0x1400_0000];
    // EL2 code: `add x1, x1, #1; b .`
    let code_el2: [u32; 2] = [0x9100_0421, 0x1400_0000];

    write_words(&mut emu, EL1_PA_A, &code_a);
    write_words(&mut emu, EL1_PA_B, &code_b);
    write_words(&mut emu, EL2_PA, &code_el2);

    let pa_slot = Arc::new(AtomicU64::new(EL1_PA_A));
    emu.mmu_mut()
        .set_translator(Some(Arc::new(El1HighVaTranslator {
            el1_va_page: EL1_VA,
            el1_pa_page: Arc::clone(&pa_slot),
        })));

    let mut jit = JitEngine::new(tier1_only_config(true)).expect("jit");

    // 1. Run EL1 high-VA code with paging ON so `EL1_VA` compiles and caches in `MmuMode(1)`.
    emu.mmu_mut().set_paging_enabled(true);
    emu.set_mmu_mode(MmuMode(1));
    emu.set_pc(Address::new(sp, EL1_VA));
    assert_eq!(
        jit.run(&mut emu, 20).expect("el1 run 1"),
        EmuExit::StepLimit
    );
    assert_eq!(emu.get_reg("x0").expect("x0") as u64, 0x1111);
    let t1_after_el1 = jit.stats().tier1_compiles;
    assert!(t1_after_el1 >= 1);

    // 2. Switch to EL2 (`paging_enabled = false`, `MmuMode(2)`), execute EL2, and flush TLBs.
    emu.mmu_mut().set_paging_enabled(false);
    emu.set_mmu_mode(MmuMode(2));
    emu.set_pc(Address::new(sp, EL2_PA));
    assert_eq!(jit.run(&mut emu, 10).expect("el2 run"), EmuExit::StepLimit);
    for _ in 0..3 {
        emu.mmu_mut().flush_all_tlbs();
        assert_eq!(
            jit.run(&mut emu, 4).expect("el2 post-flush"),
            EmuExit::StepLimit
        );
    }
    let smc_before_return = jit.stats().smc_invalidations;
    let t1_after_el2 = jit.stats().tier1_compiles;

    // 3. Return to EL1 (`paging_enabled = true`, `MmuMode(1)`): cached EL1 blocks MUST survive!
    emu.mmu_mut().set_paging_enabled(true);
    emu.set_mmu_mode(MmuMode(1));
    emu.set_pc(Address::new(sp, EL1_VA));
    emu.set_reg("x0", 0).expect("clr x0");
    assert_eq!(
        jit.run(&mut emu, 20).expect("el1 run 2"),
        EmuExit::StepLimit
    );
    assert_eq!(emu.get_reg("x0").expect("x0") as u64, 0x1111);
    assert_eq!(
        jit.stats().smc_invalidations,
        smc_before_return,
        "EL2 !cur_paging TLB flush must not wipe valid EL1 high-VA blocks"
    );
    assert_eq!(
        jit.stats().tier1_compiles,
        t1_after_el2,
        "EL1 high-VA block must stay cached without recompilation"
    );

    // 4. Soundness A: EL2 remaps EL1's page table (`PA_A -> PA_B`) + flushes TLBs while unpaged.
    emu.mmu_mut().set_paging_enabled(false);
    emu.set_mmu_mode(MmuMode(2));
    pa_slot.store(EL1_PA_B, Ordering::Release);
    emu.mmu_mut().flush_all_tlbs();
    emu.set_pc(Address::new(sp, EL2_PA));
    assert_eq!(
        jit.run(&mut emu, 4).expect("el2 after remap"),
        EmuExit::StepLimit
    );

    emu.mmu_mut().set_paging_enabled(true);
    emu.set_mmu_mode(MmuMode(1));
    emu.set_pc(Address::new(sp, EL1_VA));
    emu.set_reg("x0", 0).expect("clr x0");
    assert_eq!(
        jit.run(&mut emu, 20).expect("el1 run 3"),
        EmuExit::StepLimit
    );
    assert_eq!(
        emu.get_reg("x0").expect("x0") as u64,
        0x2222,
        "EL1 high-VA block must be invalidated when its PA mapping actually changed"
    );

    // 5. Soundness B: EL2 overwrites physical bytes at `EL1_PA_B` while `!paging_enabled()`.
    emu.mmu_mut().set_paging_enabled(false);
    emu.set_mmu_mode(MmuMode(2));
    write_words(&mut emu, EL1_PA_B, &code_c);
    emu.set_pc(Address::new(sp, EL2_PA));
    assert_eq!(
        jit.run(&mut emu, 4).expect("el2 after smc"),
        EmuExit::StepLimit
    );

    emu.mmu_mut().set_paging_enabled(true);
    emu.set_mmu_mode(MmuMode(1));
    emu.set_pc(Address::new(sp, EL1_VA));
    emu.set_reg("x0", 0).expect("clr x0");
    assert_eq!(
        jit.run(&mut emu, 20).expect("el1 run 4"),
        EmuExit::StepLimit
    );
    assert_eq!(
        emu.get_reg("x0").expect("x0") as u64,
        0x3333,
        "EL1 high-VA block must be invalidated when EL2 modifies its backing physical bytes"
    );
}

fn setup_a64_emu(code: &[u32], mem_init: &[u64]) -> Emulator {
    const CODE_BASE: u64 = 0x0010_0000;
    const DATA_BASE: u64 = 0x0020_0000;
    let isa = a64_isa();
    let sp = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(isa);
    let rwx = PagePerm::READ | PagePerm::WRITE | PagePerm::EXEC | PagePerm::INIT;
    emu.mmu_mut()
        .map_range(Address::new(sp, CODE_BASE), 0x1000, rwx)
        .expect("map code");
    emu.mmu_mut()
        .map_range(Address::new(sp, DATA_BASE), 0x1000, rwx)
        .expect("map data");
    write_words(&mut emu, CODE_BASE, code);
    for (i, &w) in mem_init.iter().enumerate() {
        emu.mmu_mut()
            .write_bytes(
                Address::new(sp, DATA_BASE + (i as u64) * 8),
                &w.to_le_bytes(),
            )
            .expect("write data");
    }
    emu.set_reg("x0", u128::from(DATA_BASE)).expect("x0");
    emu.set_pc(Address::new(sp, CODE_BASE));
    emu
}

fn read_u64(emu: &Emulator, addr: u64) -> u64 {
    let sp = emu.isa_info().default_space;
    let mut b = [0u8; 8];
    emu.mmu()
        .read_bytes_ro(Address::new(sp, addr), &mut b)
        .expect("read u64");
    u64::from_le_bytes(b)
}

fn assert_excl_equiv(
    actual: gndli_emu::ExclusiveMonitor,
    expected: gndli_emu::ExclusiveMonitor,
    ctx: &str,
) {
    assert_eq!(actual.valid, expected.valid, "{ctx}: exclusive.valid");
    assert_eq!(
        actual.pending_pass, expected.pending_pass,
        "{ctx}: exclusive.pending_pass"
    );
    if expected.valid {
        assert_eq!(
            actual, expected,
            "{ctx}: live exclusive reservation mismatch"
        );
    }
}

/// Target 2 regression test (AArch64): branch-tolerant LL/SC pairing for kernel `cmpxchg`,
/// 2-early-exit `cbz`+`b.ne`, 128-bit `ldaxp`/`stlxp`, `clrex` break, and `!single_vcpu` guard.
#[test]
fn a64_branch_tolerant_llsc_cmpxchg_and_ldaxp_stlxp() {
    const CODE_BASE: u64 = 0x0010_0000;
    const DATA_BASE: u64 = 0x0020_0000;

    // 1. Standard Linux kernel `cmpxchg` loop:
    //    0: ldaxr x2, [x0]
    //    4: cmp x2, x3
    //    8: b.ne +12 (-> 20)
    //   12: stlxr w5, x4, [x0]
    //   16: cbnz w5, -16 (-> 0)
    //   20: add x1, x1, #1
    //   24: b .
    let cmpxchg: [u32; 7] = [
        0xC85F_FC02,
        0xEB03_005F,
        0x5400_0061,
        0xC805_FC04,
        0x35FF_FF85,
        0x9100_0421,
        0x1400_0000,
    ];
    for (init_mem, expected, new_val, expect_commit) in
        [(42u64, 42u64, 99u64, true), (42u64, 77u64, 99u64, false)]
    {
        let mut ref_emu = setup_a64_emu(&cmpxchg, &[init_mem]);
        let mut jit_emu = setup_a64_emu(&cmpxchg, &[init_mem]);
        for e in [&mut ref_emu, &mut jit_emu] {
            e.set_reg("x1", 0).expect("x1");
            e.set_reg("x3", u128::from(expected)).expect("x3");
            e.set_reg("x4", u128::from(new_val)).expect("x4");
            e.set_reg("x5", 0xDEAD).expect("x5");
        }
        let mut jit = JitEngine::new(tier1_only_config(true)).expect("jit");
        assert_eq!(ref_emu.run(12), EmuExit::StepLimit);
        assert_eq!(
            jit.run(&mut jit_emu, 12).expect("jit run"),
            EmuExit::StepLimit
        );
        assert_eq!(
            read_u64(&jit_emu, DATA_BASE),
            if expect_commit { new_val } else { init_mem }
        );
        assert_eq!(read_u64(&jit_emu, DATA_BASE), read_u64(&ref_emu, DATA_BASE));
        assert_eq!(
            jit_emu.get_reg("x2").expect("x2"),
            ref_emu.get_reg("x2").expect("x2")
        );
        assert_eq!(
            jit_emu.get_reg("x1").expect("x1"),
            ref_emu.get_reg("x1").expect("x1")
        );
        assert_excl_equiv(jit_emu.cpu().exclusive, ref_emu.cpu().exclusive, "cmpxchg");
        if expect_commit {
            assert_eq!(jit_emu.get_reg("x5").expect("x5") as u64, 0);
            assert!(
                !jit_emu.cpu().exclusive.valid,
                "committed paired cmpxchg must clear exclusive.valid"
            );
            assert_eq!(
                jit.stats().tier0_insns,
                0,
                "committed paired cmpxchg must execute 100% in JIT with zero Tier-0 insns"
            );
        }
    }

    // 2. Two early-exit `CBranch`es (`cbz x2, exit` + `cmp x2, x3; b.ne exit`).
    let two_exit: [u32; 8] = [
        0xC85F_FC02, // ldaxr x2, [x0]
        0xB400_00A2, // cbz x2, +20 (-> 24)
        0xEB03_005F, // cmp x2, x3
        0x5400_0061, // b.ne +12 (-> 24)
        0xC805_FC04, // stlxr w5, x4, [x0]
        0x35FF_FF65, // cbnz w5, -20 (-> 0)
        0x9100_0421, // add x1, x1, #1
        0x1400_0000, // b .
    ];
    for (init_mem, expected, expect_commit) in
        [(0u64, 0u64, false), (5u64, 6u64, false), (5u64, 5u64, true)]
    {
        let mut ref_emu = setup_a64_emu(&two_exit, &[init_mem]);
        let mut jit_emu = setup_a64_emu(&two_exit, &[init_mem]);
        for e in [&mut ref_emu, &mut jit_emu] {
            e.set_reg("x3", u128::from(expected)).expect("x3");
            e.set_reg("x4", 0xABCD).expect("x4");
        }
        let mut jit = JitEngine::new(tier1_only_config(true)).expect("jit");
        assert_eq!(ref_emu.run(12), EmuExit::StepLimit);
        assert_eq!(
            jit.run(&mut jit_emu, 12).expect("jit 2-exit"),
            EmuExit::StepLimit
        );
        assert_eq!(read_u64(&jit_emu, DATA_BASE), read_u64(&ref_emu, DATA_BASE));
        assert_excl_equiv(jit_emu.cpu().exclusive, ref_emu.cpu().exclusive, "two_exit");
        if expect_commit {
            assert_eq!(jit.stats().tier0_insns, 0);
        }
    }

    // 3. 128-bit `ldaxp`/`stlxp` with early exit.
    let pair_cmpxchg: [u32; 7] = [
        0xC87F_8C02, // ldaxp x2, x3, [x0]
        0xEB04_005F, // cmp x2, x4
        0x5400_0061, // b.ne +12 (-> 20)
        0xC827_9805, // stlxp w7, x5, x6, [x0]
        0x35FF_FF87, // cbnz w7, -16 (-> 0)
        0x9100_0421, // add x1, x1, #1
        0x1400_0000, // b .
    ];
    for (expect_x4, expect_commit) in [(0x1111u64, true), (0x9999u64, false)] {
        let mut ref_emu = setup_a64_emu(&pair_cmpxchg, &[0x1111, 0x2222]);
        let mut jit_emu = setup_a64_emu(&pair_cmpxchg, &[0x1111, 0x2222]);
        for e in [&mut ref_emu, &mut jit_emu] {
            e.set_reg("x4", u128::from(expect_x4)).expect("x4");
            e.set_reg("x5", 0xAAAA).expect("x5");
            e.set_reg("x6", 0xBBBB).expect("x6");
            e.set_reg("x7", 0xEE).expect("x7");
        }
        let mut jit = JitEngine::new(tier1_only_config(true)).expect("jit");
        assert_eq!(ref_emu.run(12), EmuExit::StepLimit);
        assert_eq!(
            jit.run(&mut jit_emu, 12).expect("jit ldaxp"),
            EmuExit::StepLimit
        );
        assert_eq!(read_u64(&jit_emu, DATA_BASE), read_u64(&ref_emu, DATA_BASE));
        assert_eq!(
            read_u64(&jit_emu, DATA_BASE + 8),
            read_u64(&ref_emu, DATA_BASE + 8)
        );
        assert_eq!(
            read_u64(&jit_emu, DATA_BASE),
            if expect_commit { 0xAAAA } else { 0x1111 }
        );
        assert_eq!(
            read_u64(&jit_emu, DATA_BASE + 8),
            if expect_commit { 0xBBBB } else { 0x2222 }
        );
        assert_excl_equiv(
            jit_emu.cpu().exclusive,
            ref_emu.cpu().exclusive,
            "pair_cmpxchg",
        );
        if expect_commit {
            assert_eq!(jit.stats().tier0_insns, 0);
        }
    }

    // 4. `clrex` between `ldaxr` and `stlxr` MUST NOT pair (`stlxr` must fail with `w5 == 1`).
    let clrex_prog: [u32; 4] = [
        0xC85F_FC02, // ldaxr x2, [x0]
        0xD503_3F5F, // clrex
        0xC805_FC04, // stlxr w5, x4, [x0]
        0x1400_0000, // b .
    ];
    let mut clrex_emu = setup_a64_emu(&clrex_prog, &[0x1234]);
    clrex_emu.set_reg("x4", 0x5678).expect("x4");
    let mut jit = JitEngine::new(tier1_only_config(true)).expect("jit");
    assert_eq!(
        jit.run(&mut clrex_emu, 6).expect("clrex run"),
        EmuExit::StepLimit
    );
    assert_eq!(read_u64(&clrex_emu, DATA_BASE), 0x1234);
    assert_eq!(clrex_emu.get_reg("x5").expect("x5") as u64, 1);

    // 5. `!single_vcpu` (multi-core MTTCG) MUST disable LL/SC pairing (uses Tier-0).
    let mut mp_emu = setup_a64_emu(&cmpxchg, &[42]);
    mp_emu.set_reg("x3", 42).expect("x3");
    mp_emu.set_reg("x4", 99).expect("x4");
    let mut mp_jit = JitEngine::new(tier1_only_config(false)).expect("mp jit");
    assert_eq!(
        mp_jit.run(&mut mp_emu, 12).expect("mp run"),
        EmuExit::StepLimit
    );
    assert_eq!(read_u64(&mp_emu, DATA_BASE), 99);
    assert!(mp_jit.stats().tier0_insns > 0);
    assert_eq!(mp_emu.pc().offset, CODE_BASE + 24);
}

/// Target 2 diamond soundness regression test: AArch64 LL/SC diamond where the early-exit branch
/// targets an alternate `stlxr` that relies on `cpu.exclusive` remaining armed after `ldaxr`.
/// Exercises BOTH Tier-1 and Tier-2 (including lazy `NZCV` deferral across `cmp -> b.eq` and
/// cross-block direct chaining into the LL/SC block) against the Tier-0 oracle.
#[test]
fn a64_branch_tolerant_llsc_diamond_preserves_monitor_tier1_and_tier2() {
    const DATA_BASE: u64 = 0x0020_0000;

    let tier2_only_cfg = || JitConfig {
        enable_t1: false,
        enable_t2: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: u64::MAX,
            t2_threshold: 1,
        },
        single_vcpu: true,
        deterministic: true,
        ..JitConfig::default()
    };

    // Diamond 1: `ldaxr w1, [x0]; cbz w1, alt; sub w1, w1, #1; stlxr w2, w1, [x0]; cbnz w2, loop;
    //             b done; alt: mov w3, #42; stlxr w2, w3, [x0]; cbnz w2, loop; done: add x6,x6,#1; b .`
    let cbz_diamond: [u32; 11] = [
        0x885F_FC01, // 0x00: ldaxr w1, [x0]
        0x3400_00A1, // 0x04: cbz w1, +20 (-> 0x18 alt)
        0x5100_0421, // 0x08: sub w1, w1, #1
        0x8802_FC01, // 0x0C: stlxr w2, w1, [x0]
        0x35FF_FF82, // 0x10: cbnz w2, -16 (-> 0x00 loop)
        0x1400_0004, // 0x14: b +16 (-> 0x24 done)
        0x5280_0543, // 0x18: movz w3, #42
        0x8802_FC03, // 0x1C: stlxr w2, w3, [x0]
        0x35FF_FF02, // 0x20: cbnz w2, -32 (-> 0x00 loop)
        0x9100_04C6, // 0x24: add x6, x6, #1
        0x1400_0000, // 0x28: b .
    ];

    // Diamond 2: caller block chaining into `cmp` + `b.eq alt` diamond (tests Tier-2 lazy NZCV
    // materialization on `BailIfNonZero` + cross-block direct chaining into paired LL/SC).
    let cmp_diamond: [u32; 14] = [
        0x9100_04E7, // 0x00: add x7, x7, #1
        0x1400_0001, // 0x04: b +4 (-> 0x08 loop)
        0x885F_FC01, // 0x08: ldaxr w1, [x0]
        0x6B04_003F, // 0x0C: cmp w1, w4
        0x5400_00A0, // 0x10: b.eq +20 (-> 0x24 alt)
        0x5100_0421, // 0x14: sub w1, w1, #1
        0x8802_FC01, // 0x18: stlxr w2, w1, [x0]
        0x35FF_FF62, // 0x1C: cbnz w2, -20 (-> 0x08 loop)
        0x1400_0004, // 0x20: b +16 (-> 0x30 done)
        0x5280_0C63, // 0x24: movz w3, #99
        0x8802_FC03, // 0x28: stlxr w2, w3, [x0]
        0x35FF_FEE2, // 0x2C: cbnz w2, -36 (-> 0x08 loop)
        0x9100_04C6, // 0x30: add x6, x6, #1
        0x1400_0000, // 0x34: b .
    ];

    for (label, cfg) in [
        ("tier1", tier1_only_config(true)),
        ("tier2", tier2_only_cfg()),
    ] {
        for (init_val, expect_mem, expect_commit_fast) in [(0u64, 42u64, false), (5u64, 4u64, true)]
        {
            let mut ref_emu = setup_a64_emu(&cbz_diamond, &[init_val]);
            let mut jit_emu = setup_a64_emu(&cbz_diamond, &[init_val]);
            for e in [&mut ref_emu, &mut jit_emu] {
                e.set_reg("x2", 0xDEAD).expect("x2");
                e.set_reg("x6", 0).expect("x6");
            }
            let mut jit = JitEngine::new(cfg).expect("jit");
            assert_eq!(ref_emu.run(20), EmuExit::StepLimit);
            assert_eq!(
                jit.run(&mut jit_emu, 20).expect("cbz diamond"),
                EmuExit::StepLimit
            );
            assert_eq!(
                read_u64(&jit_emu, DATA_BASE),
                expect_mem,
                "{label} cbz diamond init={init_val} mem"
            );
            assert_eq!(read_u64(&jit_emu, DATA_BASE), read_u64(&ref_emu, DATA_BASE));
            assert_eq!(jit_emu.get_reg("x2").expect("x2") as u64, 0);
            assert_eq!(jit_emu.get_reg("x6").expect("x6") as u64, 1);
            assert_excl_equiv(
                jit_emu.cpu().exclusive,
                ref_emu.cpu().exclusive,
                "cbz_diamond",
            );
            assert!(!jit_emu.cpu().exclusive.valid);
            if expect_commit_fast {
                assert_eq!(
                    jit.stats().tier0_insns,
                    0,
                    "{label} commit path must stay 100% JIT"
                );
            }
        }

        for (init_val, expect_mem, expect_commit_fast) in [(7u64, 99u64, false), (9u64, 8u64, true)]
        {
            let mut ref_emu = setup_a64_emu(&cmp_diamond, &[init_val]);
            let mut jit_emu = setup_a64_emu(&cmp_diamond, &[init_val]);
            for e in [&mut ref_emu, &mut jit_emu] {
                e.set_reg("x2", 0xDEAD).expect("x2");
                e.set_reg("x4", 7).expect("x4");
                e.set_reg("x6", 0).expect("x6");
                e.set_reg("x7", 0).expect("x7");
            }
            let mut jit = JitEngine::new(cfg).expect("jit");
            assert_eq!(ref_emu.run(24), EmuExit::StepLimit);
            assert_eq!(
                jit.run(&mut jit_emu, 24).expect("cmp diamond"),
                EmuExit::StepLimit
            );
            assert_eq!(
                read_u64(&jit_emu, DATA_BASE),
                expect_mem,
                "{label} cmp diamond init={init_val} mem"
            );
            assert_eq!(read_u64(&jit_emu, DATA_BASE), read_u64(&ref_emu, DATA_BASE));
            assert_eq!(jit_emu.get_reg("x2").expect("x2") as u64, 0);
            assert_eq!(jit_emu.get_reg("x6").expect("x6") as u64, 1);
            assert_eq!(jit_emu.get_reg("x7").expect("x7") as u64, 1);
            assert_excl_equiv(
                jit_emu.cpu().exclusive,
                ref_emu.cpu().exclusive,
                "cmp_diamond",
            );
            assert!(!jit_emu.cpu().exclusive.valid);
            if expect_commit_fast {
                assert_eq!(
                    jit.stats().tier0_insns,
                    0,
                    "{label} cmp diamond commit path must stay 100% JIT"
                );
            }
        }
    }
}

/// Target 2 regression test (RISC-V64): branch-tolerant `lr.d.aq` / `bne` / `sc.d.rl` pairing.
#[test]
fn riscv64_branch_tolerant_lr_sc_cmpxchg() {
    const CODE_BASE: u64 = 0x0010_0000;
    const DATA_BASE: u64 = 0x0020_0000;

    // 0: lr.d.aq a2, (a0)
    // 4: bne a2, a3, +12 (-> 16)
    // 8: sc.d.rl a5, a4, (a0)
    // 12: bne a5, zero, -12 (-> 0)
    // 16: addi a1, a1, 1
    // 20: jal zero, 0 (loop in place: 0x0000_006F)
    let rv_prog: [u32; 6] = [
        0x1405_362F,
        0x00D6_1663,
        0x1AE5_37AF,
        0xFE07_9AE3,
        0x0015_8593,
        0x0000_006F,
    ];
    let isa = rv64_isa();
    let sp = isa.info().default_space;

    for (init_mem, expected, new_val, expect_commit) in
        [(55u64, 55u64, 88u64, true), (55u64, 99u64, 88u64, false)]
    {
        let make = || {
            let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
            let rwx = PagePerm::READ | PagePerm::WRITE | PagePerm::EXEC | PagePerm::INIT;
            emu.mmu_mut()
                .map_range(Address::new(sp, CODE_BASE), 0x1000, rwx)
                .expect("map code");
            emu.mmu_mut()
                .map_range(Address::new(sp, DATA_BASE), 0x1000, rwx)
                .expect("map data");
            write_words(&mut emu, CODE_BASE, &rv_prog);
            emu.mmu_mut()
                .write_bytes(Address::new(sp, DATA_BASE), &init_mem.to_le_bytes())
                .expect("write data");
            emu.set_reg("a0", u128::from(DATA_BASE)).expect("a0");
            emu.set_reg("a1", 0).expect("a1");
            emu.set_reg("a3", u128::from(expected)).expect("a3");
            emu.set_reg("a4", u128::from(new_val)).expect("a4");
            emu.set_reg("a5", 0xBEEF).expect("a5");
            emu.set_pc(Address::new(sp, CODE_BASE));
            emu
        };
        let mut ref_emu = make();
        let mut jit_emu = make();
        let mut jit = JitEngine::new(tier1_only_config(true)).expect("rv jit");
        assert_eq!(ref_emu.run(12), EmuExit::StepLimit);
        assert_eq!(
            jit.run(&mut jit_emu, 12).expect("rv jit run"),
            EmuExit::StepLimit
        );
        assert_eq!(
            read_u64(&jit_emu, DATA_BASE),
            if expect_commit { new_val } else { init_mem }
        );
        assert_eq!(read_u64(&jit_emu, DATA_BASE), read_u64(&ref_emu, DATA_BASE));
        assert_eq!(
            jit_emu.get_reg("a2").expect("a2"),
            ref_emu.get_reg("a2").expect("a2")
        );
        assert_eq!(
            jit_emu.get_reg("a1").expect("a1"),
            ref_emu.get_reg("a1").expect("a1")
        );
        assert_eq!(
            jit.stats().tier0_insns,
            0,
            "RISC-V lr/sc cmpxchg must pair in JIT"
        );
    }
}

/// Target 4 regression test (x86-64 host Tier-1): exercises `LoadRamPair`, `StoreRamPair`,
/// `StoreRamQuad`, `UMulHi`, `UDiv128`/`SDiv128`, and `RegValCache` partial-register overlaps,
/// helper-call preservation, and intra-op conditional moves against the Tier-0 oracle.
#[test]
fn tier1_wide_ops_umulhi_div128_and_reg_val_cache_match_tier0() {
    const DATA_BASE: u64 = 0x0020_0000;

    // Part A: AArch64 guest running `ldp`, `stp`, `stp q0, q1` (StoreRamQuad), `umulh`, and `csel`
    // purely on Tier-1 (`enable_t2: false`).
    let a64_code: [u32; 7] = [
        0xA940_0C02, // ldp x2, x3, [x0]
        0x9BC3_7C44, // umulh x4, x2, x3
        0xA900_1004, // stp x4, x4, [x0, #0]  (Wait: store to [x0 + 0x20] via x1 below)
        0xAD00_0420, // stp q0, q1, [x1]
        0xEB03_005F, // cmp x2, x3
        0x9A83_2045, // csel x5, x2, x3, cs
        0x1400_0000, // b .
    ];
    let mut ref_a = setup_a64_emu(&a64_code, &[0xFFFF_FFFF_FFFF_FFFE, 0xFFFF_FFFF_FFFF_FFFD]);
    let mut jit_a = setup_a64_emu(&a64_code, &[0xFFFF_FFFF_FFFF_FFFE, 0xFFFF_FFFF_FFFF_FFFD]);
    for e in [&mut ref_a, &mut jit_a] {
        e.set_reg("x1", u128::from(DATA_BASE + 0x40)).expect("x1");
        e.set_reg("q0", 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00u128)
            .expect("q0");
        e.set_reg("q1", 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10u128)
            .expect("q1");
    }
    let mut jit = JitEngine::new(tier1_only_config(true)).expect("jit");
    assert_eq!(ref_a.run(12), EmuExit::StepLimit);
    assert_eq!(
        jit.run(&mut jit_a, 12).expect("jit a64 wide"),
        EmuExit::StepLimit
    );
    assert_eq!(jit.stats().tier0_insns, 0);
    assert_eq!(
        jit_a.get_reg("x4").expect("x4"),
        ref_a.get_reg("x4").expect("x4")
    );
    assert_eq!(
        jit_a.get_reg("x5").expect("x5"),
        ref_a.get_reg("x5").expect("x5")
    );
    for off in [0u64, 8, 0x40, 0x48, 0x50, 0x58] {
        assert_eq!(
            read_u64(&jit_a, DATA_BASE + off),
            read_u64(&ref_a, DATA_BASE + off)
        );
    }

    // Part B: x86-64 guest exercising partial-register writes (`rax`/`eax`/`ax`/`al`), `cmovne`
    // intra-op branch merge, slow memory TLB miss in the middle of live cached regs, `mul rcx`,
    // and 128/64 `div rbx` purely on Tier-1!
    const X64_CODE: u64 = 0x0010_0000;
    const X64_DATA: u64 = 0x0020_0000;
    let x64_bytes: &[u8] = &[
        // add rax, rbx; mov al, 0x5a; add ax, 0x1234; mov [rdi], rax; mov rdx, [rdi];
        // cmp rax, rbx; cmovne rax, rcx; mul rcx; xor rdx, rdx; div rbx; jmp .
        0x48, 0x01, 0xD8, 0xB0, 0x5A, 0x66, 0x05, 0x34, 0x12, 0x48, 0x89, 0x07, 0x48, 0x8B, 0x17,
        0x48, 0x39, 0xD8, 0x48, 0x0F, 0x45, 0xC1, 0x48, 0xF7, 0xE1, 0x48, 0x31, 0xD2, 0x48, 0xF7,
        0xF3, 0xEB, 0xFE,
    ];
    let isa_x64 = x64_isa();
    let sp = isa_x64.info().default_space;
    let make_x64 = || {
        let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa_x64));
        let rwx = PagePerm::READ | PagePerm::WRITE | PagePerm::EXEC | PagePerm::INIT;
        emu.mmu_mut()
            .map_range(Address::new(sp, X64_CODE), 0x1000, rwx)
            .expect("map x64 code");
        emu.mmu_mut()
            .map_range(Address::new(sp, X64_DATA), 0x1000, rwx)
            .expect("map x64 data");
        emu.mmu_mut()
            .write_bytes(Address::new(sp, X64_CODE), x64_bytes)
            .expect("write x64 code");
        emu.set_reg("RAX", 0x1122_3344_5566_7700).expect("rax");
        emu.set_reg("RBX", 0x0000_0000_0000_0107).expect("rbx");
        emu.set_reg("RCX", 0xDEAD_BEEF_CAFE_BABE).expect("rcx");
        emu.set_reg("RDI", u128::from(X64_DATA)).expect("rdi");
        emu.set_pc(Address::new(sp, X64_CODE));
        emu
    };
    let mut ref_x = make_x64();
    let mut jit_x = make_x64();
    let mut jit2 = JitEngine::new(tier1_only_config(true)).expect("jit x64");
    assert_eq!(ref_x.run(16), EmuExit::StepLimit);
    assert_eq!(
        jit2.run(&mut jit_x, 16).expect("jit x64 run"),
        EmuExit::StepLimit
    );
    assert_eq!(jit2.stats().tier0_insns, 0);
    for reg in ["RAX", "RBX", "RCX", "RDX"] {
        assert_eq!(
            jit_x.get_reg(reg).expect(reg),
            ref_x.get_reg(reg).expect(reg),
            "register {reg} mismatch vs Tier-0"
        );
    }
    assert_eq!(read_u64(&jit_x, X64_DATA), read_u64(&ref_x, X64_DATA));
}
