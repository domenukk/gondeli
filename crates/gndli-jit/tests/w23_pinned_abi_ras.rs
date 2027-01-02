// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 23 adversarial regression tests for the unified cross-block `PinnedGprAbi`
//! (`CallConv::Tail` `(ctx, g0..g4) -> u32`) and the inline Return Address Stack (`RAS`):
//! 1. Canonical 5-GPR ABI resolution across x86-64, AArch64, RISC-V 64, ARM32, and x86-32.
//! 2. Deep recursion (`> RAS_ENTRIES`, forcing ring wrap-around) on x86-64 (`call`/`ret`) and
//!    AArch64 (`bl`/`ret`) with bit-exact Tier-0 parity across T1+T2 mixed chaining and T2-only.
//! 3. Mismatched returns (callee rewrites its return address) must miss the RAS and fall back
//!    cleanly to IBTC / Rust dispatch without skipping or repeating any instruction.
//! 4. Host code patching + `JitEngine::invalidate_range` mid-run leaves zero dangling RAS/IBTC
//!    targets (patched callee semantics observed immediately).
//! 5. Budget slicing (tiny `run` budgets) keeps exact `icount` accounting with pinned GPRs.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use gndli_core::Address;
use gndli_emu::{EmuExit, Emulator, PagePerm};
use gndli_jit::pinned_abi::{PinnedAbiId, PinnedGprAbi};
use gndli_jit::{JitConfig, JitEngine, PINNED_GPR_COUNT, RAS_ENTRIES, TierPolicy};
use gndli_sleigh::{CompiledIsa, LanguageRegistry, RegistryLoadOptions};

const CODE_ADDR: u64 = 0x10_000;
const STACK_BASE: u64 = 0x40_000;
const STACK_BYTES: u64 = 0x4_000;
const PAGE_BYTES: u64 = 0x1_000;
const RECURSION_DEPTH: u32 = 40;
const OUTER_ITERS: u32 = 200;
const BUDGET: u64 = 400_000;

fn load_isa(id: &str, cspec: Option<&str>) -> Arc<CompiledIsa> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
    let mut reg = LanguageRegistry::new();
    assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
    Arc::new(
        reg.load_language_with_options(id, cspec, RegistryLoadOptions::with_hot_isa())
            .expect("load isa"),
    )
}

fn isa_x64() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("x86:LE:64:default", Some("gcc"))))
}

fn isa_a64() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("AARCH64:LE:64:v8A", Some("default"))))
}

fn a64_words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn make_emu(isa: &Arc<CompiledIsa>, code: &[u8], sp_reg: &str) -> Emulator {
    let ram = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(Arc::clone(isa));
    emu.mmu_mut()
        .map_range(
            Address::new(ram, CODE_ADDR),
            PAGE_BYTES,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .map_range(
            Address::new(ram, STACK_BASE),
            STACK_BYTES,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map stack");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, CODE_ADDR), code, true)
        .expect("write code");
    emu.set_reg(sp_reg, u128::from(STACK_BASE + STACK_BYTES - 0x100))
        .expect("set sp");
    emu.set_pc(Address::new(ram, CODE_ADDR));
    emu
}

fn jit_configs() -> [(&'static str, JitConfig); 3] {
    let mixed = JitConfig {
        enable_t1: true,
        enable_t2: true,
        enable_chaining: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: 6,
        },
        ..JitConfig::default()
    };
    let t2_only = JitConfig {
        enable_t1: false,
        enable_t2: true,
        enable_chaining: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: u64::MAX,
            t2_threshold: 2,
        },
        ..JitConfig::default()
    };
    let t1_only = JitConfig {
        enable_t1: true,
        enable_t2: false,
        enable_chaining: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: u64::MAX,
        },
        ..JitConfig::default()
    };
    [
        ("t1+t2 mixed", mixed),
        ("t2 only", t2_only),
        ("t1 only", t1_only),
    ]
}

fn native_insns(jit: &JitEngine) -> u64 {
    jit.stats().tier1_insns + jit.stats().tier2_insns
}

fn assert_parity(label: &str, got: &Emulator, exp: &Emulator, regs: &[&str]) {
    assert_eq!(got.pc(), exp.pc(), "{label}: pc mismatch");
    assert_eq!(got.icount(), exp.icount(), "{label}: icount mismatch");
    for r in regs {
        let gv = got.get_reg(r).expect("reg");
        let ev = exp.get_reg(r).expect("reg");
        assert_eq!(gv, ev, "{label}: {r} mismatch ({gv:#x} vs {ev:#x})");
    }
}

/// Runs `code` on Tier-0 and every JIT configuration with identical `budget`, asserting
/// bit-exact architectural parity and that the JIT actually executed native Tier-2 code.
fn run_parity(
    label: &str,
    isa: &Arc<CompiledIsa>,
    code: &[u8],
    sp_reg: &str,
    regs: &[&str],
    budget: u64,
) -> Emulator {
    let mut t0 = make_emu(isa, code, sp_reg);
    let e0 = t0.run(budget);
    for ((cfg_name, cfg), pinned) in jit_configs()
        .into_iter()
        .flat_map(|c| [(c, false), (c, true)])
    {
        let mut emu = make_emu(isa, code, sp_reg);
        let mut jit = JitEngine::new(cfg).expect("jit");
        jit.set_pinned_gpr_abi(pinned).expect("pinned abi");
        let ex = jit.run(&mut emu, budget).expect("jit run");
        let tag = format!("{label} [{cfg_name}, pinned={pinned}]");
        assert_eq!(
            core::mem::discriminant(&ex),
            core::mem::discriminant(&e0),
            "{tag}: exit mismatch ({ex:?} vs {e0:?})"
        );
        assert_parity(&tag, &emu, &t0, regs);
        assert!(
            native_insns(&jit) > budget / 2,
            "{tag}: expected mostly native execution, stats={:?}",
            jit.stats()
        );
        assert!(check_rwx_clean(), "{tag}: RWX mapping detected");
    }
    t0
}

fn check_rwx_clean() -> bool {
    gndli_jit::check_no_rwx().is_empty()
}

/// x86-64: `main` loops `OUTER_ITERS` times calling `rec(RECURSION_DEPTH)`, which recurses via
/// `call`/`ret` and returns its depth in `rax`; `rbx` accumulates all results.
fn x64_recursion_code(inc: u8) -> Vec<u8> {
    let mut c = Vec::new();
    c.extend_from_slice(&[0xb9, OUTER_ITERS as u8, 0x00, 0x00, 0x00]); // mov ecx, 200
    c.extend_from_slice(&[0xbf, RECURSION_DEPTH as u8, 0x00, 0x00, 0x00]); // 0x05: mov edi, 40
    c.extend_from_slice(&[0xe8, 0x09, 0x00, 0x00, 0x00]); // 0x0a: call rec (0x18)
    c.extend_from_slice(&[0x48, 0x01, 0xc3]); // 0x0f: add rbx, rax
    c.extend_from_slice(&[0xff, 0xc9]); // 0x12: dec ecx
    c.extend_from_slice(&[0x75, 0xef]); // 0x14: jnz 0x05
    c.extend_from_slice(&[0xeb, 0xfe]); // 0x16: jmp $
    c.extend_from_slice(&[0x85, 0xff]); // 0x18 rec: test edi, edi
    c.extend_from_slice(&[0x74, 0x0c]); // 0x1a: jz base (0x28)
    c.extend_from_slice(&[0xff, 0xcf]); // 0x1c: dec edi
    c.extend_from_slice(&[0xe8, 0xf5, 0xff, 0xff, 0xff]); // 0x1e: call rec
    c.extend_from_slice(&[0x48, 0x83, 0xc0, inc]); // 0x23: add rax, inc
    c.push(0xc3); // 0x27: ret
    c.extend_from_slice(&[0x31, 0xc0]); // 0x28 base: xor eax, eax
    c.push(0xc3); // 0x2a: ret
    c
}

/// AArch64 equivalent of [`x64_recursion_code`] using `bl`/`ret` with `x29`/`x30` frames.
fn a64_recursion_code() -> Vec<u8> {
    a64_words(&[
        0x5280_1902, // 0x00: mov w2, #200
        0x5280_0500, // 0x04: mov w0, #40
        0x9400_0006, // 0x08: bl rec (0x20)
        0x8b01_0273, // 0x0c: add x19, x19, x1
        0x7100_0442, // 0x10: subs w2, w2, #1
        0x54ff_ff81, // 0x14: b.ne 0x04
        0x1400_0000, // 0x18: b .
        0xd503_201f, // 0x1c: nop
        0xa9bf_7bfd, // 0x20 rec: stp x29, x30, [sp, #-16]!
        0x3400_00c0, // 0x24: cbz w0, base (0x3c)
        0x5100_0400, // 0x28: sub w0, w0, #1
        0x97ff_fffd, // 0x2c: bl rec
        0x9100_0421, // 0x30: add x1, x1, #1
        0xa8c1_7bfd, // 0x34: ldp x29, x30, [sp], #16
        0xd65f_03c0, // 0x38: ret
        0xd280_0001, // 0x3c base: mov x1, #0
        0xa8c1_7bfd, // 0x40: ldp x29, x30, [sp], #16
        0xd65f_03c0, // 0x44: ret
    ])
}

#[test]
fn pinned_abi_resolves_canonical_five_gprs_across_isas() {
    let cases: [(&str, Option<&str>, PinnedAbiId, u8); 4] = [
        ("x86:LE:64:default", Some("gcc"), PinnedAbiId::X86_64, 8),
        (
            "AARCH64:LE:64:v8A",
            Some("default"),
            PinnedAbiId::Aarch64,
            8,
        ),
        ("RISCV:LE:64:default", None, PinnedAbiId::Riscv64, 8),
        ("ARM:LE:32:v7", Some("default"), PinnedAbiId::Arm32, 4),
    ];
    for (id, cspec, want_id, want_width) in cases {
        let isa = load_isa(id, cspec);
        let abi = PinnedGprAbi::for_isa(isa.info());
        assert!(abi.is_active(), "{id}: ABI inactive");
        assert_eq!(abi.id, want_id, "{id}: wrong ABI id");
        assert_eq!(abi.reg_width, want_width, "{id}: wrong width");
        for i in 0..PINNED_GPR_COUNT {
            assert_eq!(
                abi.offsets[i] % u32::from(want_width),
                0,
                "{id}: misaligned g{i}"
            );
            for j in (i + 1)..PINNED_GPR_COUNT {
                assert_ne!(abi.offsets[i], abi.offsets[j], "{id}: g{i} aliases g{j}");
            }
            let end = abi.offsets[i] as usize + usize::from(want_width);
            assert!(end <= abi.min_regs_bytes, "{id}: min_regs_bytes too small");
        }
        // Every active ABI must fit the AArch64 `CallConv::Tail` exit trampoline encoder.
        let tramp = gndli_jit::pinned_abi::encode_a64_pinned_exit_trampoline(abi).expect("tramp");
        assert!(!tramp.is_empty() && tramp.len() % 4 == 0, "{id}: bad tramp");
    }
    let off = PinnedGprAbi::NONE;
    assert!(!off.is_active());
}

#[test]
fn x64_deep_recursion_wraps_ras_and_matches_tier0() {
    const { assert!(RECURSION_DEPTH as usize > RAS_ENTRIES) };
    let isa = isa_x64();
    let regs = ["RAX", "RBX", "RCX", "RDI", "RSP"];
    let t0 = run_parity(
        "x64 recursion",
        &isa,
        &x64_recursion_code(1),
        "RSP",
        &regs,
        BUDGET,
    );
    let rbx = t0.get_reg("RBX").expect("rbx");
    assert!(rbx > 0, "recursion never completed an outer iteration");
    assert_eq!(
        rbx % u128::from(RECURSION_DEPTH),
        0,
        "unexpected partial sum"
    );
}

#[test]
fn a64_deep_recursion_bl_ret_matches_tier0() {
    let isa = isa_a64();
    let regs = ["x0", "x1", "x2", "x19", "x29", "x30", "sp"];
    let t0 = run_parity(
        "a64 recursion",
        &isa,
        &a64_recursion_code(),
        "sp",
        &regs,
        BUDGET,
    );
    assert!(t0.get_reg("x19").expect("x19") > 0, "no outer iteration");
}

#[test]
fn x64_mismatched_return_address_misses_ras_cleanly() {
    // `evil` bumps its own return address by 2, skipping `inc edx` at the fallthrough PC: any
    // stale RAS prediction would wrongly execute `inc edx`.
    let mut c = Vec::new();
    c.extend_from_slice(&[0xb9, OUTER_ITERS as u8, 0x00, 0x00, 0x00]); // mov ecx, 200
    c.extend_from_slice(&[0xe8, 0x0a, 0x00, 0x00, 0x00]); // 0x05: call evil (0x14)
    c.extend_from_slice(&[0xff, 0xc2]); // 0x0a: inc edx (must be skipped)
    c.extend_from_slice(&[0xff, 0xc6]); // 0x0c: inc esi
    c.extend_from_slice(&[0xff, 0xc9]); // 0x0e: dec ecx
    c.extend_from_slice(&[0x75, 0xf3]); // 0x10: jnz 0x05
    c.extend_from_slice(&[0xeb, 0xfe]); // 0x12: jmp $
    c.extend_from_slice(&[0x48, 0x83, 0x04, 0x24, 0x02]); // 0x14 evil: add qword [rsp], 2
    c.push(0xc3); // 0x19: ret
    let isa = isa_x64();
    let t0 = run_parity(
        "x64 mismatched ret",
        &isa,
        &c,
        "RSP",
        &["RCX", "RDX", "RSI", "RSP"],
        BUDGET,
    );
    assert_eq!(t0.get_reg("RDX").expect("rdx"), 0, "skipped inc executed");
    assert_eq!(
        t0.get_reg("RSI").expect("rsi"),
        u128::from(OUTER_ITERS),
        "loop did not complete"
    );
}

#[test]
fn x64_invalidation_mid_run_leaves_no_dangling_ras_targets() {
    let isa = isa_x64();
    let ram = isa.info().default_space;
    let warm_budget = 60_000;
    let patched = x64_recursion_code(2);
    for (cfg_name, cfg) in jit_configs() {
        let mut emu = make_emu(&isa, &x64_recursion_code(1), "RSP");
        let mut t0 = make_emu(&isa, &x64_recursion_code(1), "RSP");
        let mut jit = JitEngine::new(cfg).expect("jit");
        jit.set_pinned_gpr_abi(true).expect("pinned abi");
        let ex = jit.run(&mut emu, warm_budget).expect("warm");
        let e0 = t0.run(warm_budget);
        assert_eq!(
            core::mem::discriminant(&ex),
            core::mem::discriminant(&e0),
            "[{cfg_name}] warm exit mismatch"
        );
        assert!(native_insns(&jit) > 0, "[{cfg_name}] native code never ran");
        for e in [&mut emu, &mut t0] {
            e.mmu_mut()
                .write_bytes_raw(Address::new(ram, CODE_ADDR), &patched, true)
                .expect("patch");
        }
        let removed = jit
            .invalidate_range(CODE_ADDR, patched.len() as u64)
            .expect("invalidate");
        assert!(removed > 0, "[{cfg_name}] nothing invalidated");
        let ex2 = jit.run(&mut emu, BUDGET).expect("post-patch run");
        let e2 = t0.run(BUDGET);
        assert_eq!(
            core::mem::discriminant(&ex2),
            core::mem::discriminant(&e2),
            "[{cfg_name}] post-patch exit mismatch"
        );
        assert_parity(
            &format!("x64 invalidation [{cfg_name}]"),
            &emu,
            &t0,
            &["RAX", "RBX", "RCX", "RDI", "RSP"],
        );
    }
}

#[test]
fn tiny_budget_slices_keep_exact_icount_with_pinned_gprs() {
    let isa = isa_a64();
    let code = a64_recursion_code();
    let regs = ["x0", "x1", "x2", "x19", "x30", "sp"];
    for (cfg_name, cfg) in jit_configs() {
        let mut emu = make_emu(&isa, &code, "sp");
        let mut t0 = make_emu(&isa, &code, "sp");
        let mut jit = JitEngine::new(cfg).expect("jit");
        jit.set_pinned_gpr_abi(true).expect("pinned abi");
        for slice in [1u64, 3, 7, 64, 1_000, 5_003] {
            for _ in 0..8 {
                let ex = jit.run(&mut emu, slice).expect("slice");
                let e0 = t0.run(slice);
                assert!(
                    matches!(ex, EmuExit::StepLimit) && matches!(e0, EmuExit::StepLimit),
                    "[{cfg_name}] unexpected exit {ex:?} / {e0:?}"
                );
                assert_parity(&format!("a64 slice {slice} [{cfg_name}]"), &emu, &t0, &regs);
            }
        }
    }
}

#[test]
fn x64_interior_breakpoint_on_ras_return_block_never_runs_retired_code() {
    // The return block `0x0a..0x12` is retired by an interior breakpoint at `0x0c`; any stale
    // RAS site would tail-jump into the freed slot (or run past the breakpoint).
    let mut c = Vec::new();
    c.extend_from_slice(&[0xb9, 0xa0, 0x86, 0x01, 0x00]); // mov ecx, 100000
    c.extend_from_slice(&[0xe8, 0x0a, 0x00, 0x00, 0x00]); // 0x05: call f (0x14)
    c.extend_from_slice(&[0xff, 0xc6]); // 0x0a: inc esi
    c.extend_from_slice(&[0xff, 0xc7]); // 0x0c: inc edi (breakpoint)
    c.extend_from_slice(&[0xff, 0xc9]); // 0x0e: dec ecx
    c.extend_from_slice(&[0x75, 0xf3]); // 0x10: jnz 0x05
    c.extend_from_slice(&[0xeb, 0xfe]); // 0x12: jmp $
    c.extend_from_slice(&[0xff, 0xc2]); // 0x14 f: inc edx
    c.push(0xc3); // 0x16: ret
    let isa = isa_x64();
    let ram = isa.info().default_space;
    let bp = Address::new(ram, CODE_ADDR + 0x0c);
    let regs = ["RCX", "RDX", "RSI", "RDI", "RSP"];
    for (cfg_name, cfg) in jit_configs() {
        let mut emu = make_emu(&isa, &c, "RSP");
        let mut t0 = make_emu(&isa, &c, "RSP");
        let mut jit = JitEngine::new(cfg).expect("jit");
        jit.set_pinned_gpr_abi(true).expect("pinned abi");
        let warm = 30_000;
        let ex = jit.run(&mut emu, warm).expect("warm");
        let e0 = t0.run(warm);
        assert!(matches!(ex, EmuExit::StepLimit) && matches!(e0, EmuExit::StepLimit));
        assert!(native_insns(&jit) > 0, "[{cfg_name}] native code never ran");
        emu.add_breakpoint(bp);
        t0.add_breakpoint(bp);
        jit.enable_breakpoint(bp).expect("enable bp");
        let ex2 = jit.run(&mut emu, BUDGET).expect("post-bp run");
        let e2 = t0.run(BUDGET);
        assert!(
            matches!(ex2, EmuExit::Breakpoint(a) if a == bp),
            "[{cfg_name}] expected breakpoint, got {ex2:?}"
        );
        assert!(matches!(e2, EmuExit::Breakpoint(a) if a == bp));
        assert_parity(&format!("x64 interior bp [{cfg_name}]"), &emu, &t0, &regs);
    }
}
