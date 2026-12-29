// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-8 integration tests verifying `JitEngine` coherence with `SharedRamRegion`:
//! - shared-RAM pages bypass `NativeTlb` (no stale raw pointers on cross-core reads/writes),
//! - structural `data_version` changes invalidate TLB/L1 without flushing the compiled code cache,
//! - cross-core `smc_epoch` changes flush the compiled code cache on peer cores (Tier-1 & Tier-2),
//! - two OS threads running `JitEngine` concurrently communicate coherently through shared RAM.

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

use std::sync::Arc;
use std::thread;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{Emulator, EmulatorConfig, PagePerm, SharedRamRegion};
use gndli_jit::{JitConfig, JitEngine, TierPolicy, check_no_rwx};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);

const SHARED_BASE: u64 = 0x4000;
const CODE_OFF: u64 = 0x0000;
const DATA_A: u64 = SHARED_BASE + 0x1000;
const DATA_B: u64 = SHARED_BASE + 0x1008;

struct TinySharedDecoder {
    info: IsaInfo,
    digest: [u8; 32],
}

impl TinySharedDecoder {
    fn new() -> Self {
        let info = IsaInfo {
            language_id: "tinyshared:LE:64:default".to_string(),
            arch: ArchId::Custom(0x5453_4852),
            endian: Endianness::Little,
            addr_bits: 64,
            spaces: vec![
                SpaceDef {
                    id: CONST_SP,
                    name: "const".to_string(),
                    kind: AddressSpaceKind::Constant,
                    addr_bytes: 8,
                    wordsize: 1,
                    is_default: false,
                    big_endian: false,
                },
                SpaceDef {
                    id: RAM_SP,
                    name: "ram".to_string(),
                    kind: AddressSpaceKind::Ram,
                    addr_bytes: 8,
                    wordsize: 1,
                    is_default: true,
                    big_endian: false,
                },
                SpaceDef {
                    id: REG_SP,
                    name: "register".to_string(),
                    kind: AddressSpaceKind::Register,
                    addr_bytes: 4,
                    wordsize: 1,
                    is_default: false,
                    big_endian: false,
                },
                SpaceDef {
                    id: UNIQ_SP,
                    name: "unique".to_string(),
                    kind: AddressSpaceKind::Unique,
                    addr_bytes: 4,
                    wordsize: 1,
                    is_default: false,
                    big_endian: false,
                },
            ],
            default_space: RAM_SP,
            const_space: CONST_SP,
            register_space: REG_SP,
            unique_space: UNIQ_SP,
            registers: RegisterMap::new(
                REG_SP,
                vec![
                    RegisterDef {
                        name: "R0".to_string(),
                        offset: 0,
                        size: 8,
                    },
                    RegisterDef {
                        name: "R1".to_string(),
                        offset: 8,
                        size: 8,
                    },
                    RegisterDef {
                        name: "R2".to_string(),
                        offset: 16,
                        size: 8,
                    },
                    RegisterDef {
                        name: "PC".to_string(),
                        offset: 64,
                        size: 8,
                    },
                ],
            ),
            context_fields: Vec::new(),
            user_ops: Vec::new(),
            program_counter: Some("PC".to_string()),
            stack_pointer: None,
            default_context: ContextState::ZERO,
            noflow_mask: ContextState::ZERO,
            max_inst_len: 8,
            unique_base: 0,
            unique_mask: 0,
        };
        Self {
            info,
            digest: [0x5au8; 32],
        }
    }
}

fn c(val: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST_SP,
        offset: val,
        size,
    }
}

fn r(off: u64) -> Varnode {
    Varnode {
        space: REG_SP,
        offset: off,
        size: 8,
    }
}

fn op(op: PcodeOp, out: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op,
        output: out,
        inputs,
        target_space: None,
        user_op: None,
    }
}

impl Decoder for TinySharedDecoder {
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let &tag = bytes
            .first()
            .ok_or(SleighError::NoMatch { addr, available: 0 })?;
        let (len, ops) = match tag {
            // 0x01 <imm8>: R0 = R0 + imm8
            0x01 => {
                let imm = u64::from(
                    *bytes
                        .get(1)
                        .ok_or(SleighError::NoMatch { addr, available: 1 })?,
                );
                (
                    2,
                    vec![op(PcodeOp::IntAdd, Some(r(0)), vec![r(0), c(imm, 8)])],
                )
            }
            // 0x02: R1 = *(u64*)DATA_A
            0x02 => (
                1,
                vec![PcodeInst {
                    op: PcodeOp::Load,
                    output: Some(r(8)),
                    inputs: vec![c(1, 4), c(DATA_A, 8)],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            // 0x03: *(u64*)DATA_B = R0
            0x03 => (
                1,
                vec![PcodeInst {
                    op: PcodeOp::Store,
                    output: None,
                    inputs: vec![c(1, 4), c(DATA_B, 8), r(0)],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            // 0x04: *(u64*)DATA_A = R0
            0x04 => (
                1,
                vec![PcodeInst {
                    op: PcodeOp::Store,
                    output: None,
                    inputs: vec![c(1, 4), c(DATA_A, 8), r(0)],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            // 0x05: R2 = *(u64*)DATA_B
            0x05 => (
                1,
                vec![PcodeInst {
                    op: PcodeOp::Load,
                    output: Some(r(16)),
                    inputs: vec![c(1, 4), c(DATA_B, 8)],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            // 0x06: branch back to SHARED_BASE + CODE_OFF
            0x06 => (
                1,
                vec![op(
                    PcodeOp::Branch,
                    None,
                    vec![Varnode {
                        space: RAM_SP,
                        offset: SHARED_BASE + CODE_OFF,
                        size: 8,
                    }],
                )],
            ),
            _ => {
                return Err(SleighError::Decode {
                    addr,
                    detail: format!("unknown opcode {tag:#x}"),
                });
            }
        };
        Ok(DecodedInst {
            addr,
            len,
            mnemonic: format!("ts{tag:02x}"),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }

    fn spec_digest(&self) -> [u8; 32] {
        self.digest
    }

    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }
}

fn new_shared_emu(shared: SharedRamRegion, pc: u64) -> Emulator {
    let dec = Arc::new(TinySharedDecoder::new());
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .attach_shared_ram(RAM_SP, SHARED_BASE, shared)
        .expect("attach shared ram");
    emu.set_pc(Address::new(RAM_SP, pc));
    emu
}

fn run_smc_coherence_case(cfg: JitConfig) {
    let shared = SharedRamRegion::new(0x4000);
    // Program: R0 += 5; R1 = *DATA_A; *DATA_B = R0; jmp SHARED_BASE
    let prog = [0x01u8, 5, 0x02, 0x03, 0x06];
    shared.write_bytes(CODE_OFF, &prog).expect("write prog");
    shared
        .write_bytes(0x1000, &11u64.to_le_bytes())
        .expect("init A");

    let mut emu = new_shared_emu(shared.clone(), SHARED_BASE + CODE_OFF);
    let mut jit = JitEngine::new(cfg).expect("jit");

    // 4 instructions per loop iteration; run 3 iterations (12 insns) so JIT compiles & runs.
    let _exit = jit.run(&mut emu, 12).expect("run 1");
    assert_eq!(emu.get_reg("R0").expect("R0"), 15);
    assert_eq!(emu.get_reg("R1").expect("R1"), 11);
    let mut b_bytes = [0u8; 8];
    shared.read_bytes(0x1008, &mut b_bytes).expect("read B");
    assert_eq!(u64::from_le_bytes(b_bytes), 15);
    let compiled = jit.stats().tier1_compiles + jit.stats().tier2_compiles;
    assert!(compiled >= 1, "expected block to compile in shared RAM");
    let flushes_after_warm = jit.stats().flushes;

    // Peer writes DATA_A: core 0 MUST observe updated value (no stale NativeTlb entry) with 0 flushes.
    shared
        .write_bytes(0x1000, &77u64.to_le_bytes())
        .expect("peer write A");
    let _exit = jit.run(&mut emu, 4).expect("run 2");
    assert_eq!(emu.get_reg("R0").expect("R0"), 20);
    assert_eq!(emu.get_reg("R1").expect("R1"), 77);
    assert_eq!(jit.stats().flushes, flushes_after_warm);

    // Structural protect_range on an unrelated non-code page bumps data_version only (no flush).
    shared
        .protect_range(0x3000, 0x1000, PagePerm::R | PagePerm::INIT)
        .expect("protect data");
    let _exit = jit.run(&mut emu, 4).expect("run 3");
    assert_eq!(emu.get_reg("R0").expect("R0"), 25);
    assert_eq!(jit.stats().flushes, flushes_after_warm);

    // Peer patches code from `R0 += 5` to `R0 += 20` -> smc_epoch advances -> JIT MUST flush!
    let smc_before = shared.smc_epoch();
    shared.write_bytes(CODE_OFF + 1, &[20]).expect("peer patch");
    assert!(shared.smc_epoch() > smc_before);
    let _exit = jit.run(&mut emu, 4).expect("run 4");
    assert_eq!(emu.get_reg("R0").expect("R0"), 45);
    assert!(
        jit.stats().flushes > flushes_after_warm,
        "expected cross-core SMC to flush JIT cache"
    );
    assert!(check_no_rwx().is_empty());
}

#[cfg(target_arch = "x86_64")]
#[test]
fn jit_tier1_shared_ram_cross_core_smc_coherence() {
    let cfg = JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: u64::MAX,
        },
        enable_t1: true,
        enable_t2: false,
        single_vcpu: false,
        arena_bytes: 8 * 1024 * 1024,
        slab_bytes: 64 * 1024,
        ..JitConfig::default()
    };
    run_smc_coherence_case(cfg);
}

#[cfg(feature = "cranelift")]
#[test]
fn jit_tier2_shared_ram_cross_core_smc_coherence() {
    let cfg = JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: u64::MAX,
            t2_threshold: 1,
        },
        enable_t1: false,
        enable_t2: true,
        single_vcpu: false,
        arena_bytes: 8 * 1024 * 1024,
        slab_bytes: 64 * 1024,
        ..JitConfig::default()
    };
    run_smc_coherence_case(cfg);
}

#[cfg(any(target_arch = "x86_64", feature = "cranelift"))]
#[test]
fn jit_two_threads_ping_pong_shared_ram() {
    let shared = SharedRamRegion::new(0x4000);
    // Core 0 program at +0x000: R0 += 1; *DATA_A = R0; R2 = *DATA_B; jmp +0x000
    shared
        .write_bytes(0x0000, &[0x01, 1, 0x04, 0x05, 0x06])
        .expect("prog 0");
    // Core 1 program at +0x100: R1 = *DATA_A; *DATA_B = R0; jmp +0x100 (driven per quantum)
    shared.write_bytes(0x0100, &[0x02]).expect("prog 1");

    let s0 = shared.clone();
    let s1 = shared.clone();
    let rounds = 64u64;

    let t0 = thread::spawn(move || {
        let mut emu = new_shared_emu(s0.clone(), SHARED_BASE);
        let mut jit = JitEngine::new(JitConfig {
            policy: TierPolicy::Deterministic {
                t1_threshold: 1,
                t2_threshold: if cfg!(feature = "cranelift") {
                    2
                } else {
                    u64::MAX
                },
            },
            enable_t1: cfg!(target_arch = "x86_64"),
            enable_t2: cfg!(feature = "cranelift"),
            single_vcpu: false,
            arena_bytes: 8 * 1024 * 1024,
            slab_bytes: 64 * 1024,
            ..JitConfig::default()
        })
        .expect("jit 0");
        for step in 1..=rounds {
            let _exit = jit.run(&mut emu, 4).expect("c0 run");
            assert_eq!(emu.get_reg("R0").expect("c0 R0"), u128::from(step));
            // Wait until core 1 echoes `step` into DATA_B.
            loop {
                let mut buf = [0u8; 8];
                s0.read_bytes(0x1008, &mut buf).expect("c0 read B");
                if u64::from_le_bytes(buf) == step {
                    break;
                }
                thread::yield_now();
            }
        }
    });

    let t1 = thread::spawn(move || {
        let mut emu = new_shared_emu(s1.clone(), SHARED_BASE + 0x100);
        let mut jit = JitEngine::new(JitConfig {
            policy: TierPolicy::Deterministic {
                t1_threshold: 1,
                t2_threshold: if cfg!(feature = "cranelift") {
                    2
                } else {
                    u64::MAX
                },
            },
            enable_t1: cfg!(target_arch = "x86_64"),
            enable_t2: cfg!(feature = "cranelift"),
            single_vcpu: false,
            arena_bytes: 8 * 1024 * 1024,
            slab_bytes: 64 * 1024,
            ..JitConfig::default()
        })
        .expect("jit 1");
        let mut last = 0u64;
        while last < rounds {
            emu.set_pc(Address::new(RAM_SP, SHARED_BASE + 0x100));
            let _exit = jit.run(&mut emu, 1).expect("c1 run");
            let seen = emu.get_reg("R1").expect("c1 R1") as u64;
            if seen > last {
                s1.write_bytes(0x1008, &seen.to_le_bytes())
                    .expect("c1 write B");
                last = seen;
            } else {
                thread::yield_now();
            }
        }
    });

    t0.join().expect("t0");
    t1.join().expect("t1");
}

#[cfg(any(target_arch = "x86_64", feature = "cranelift"))]
#[test]
fn jit_detach_epoch_collision_flushes_code_cache() {
    let a = SharedRamRegion::new(0x4000);
    let b = SharedRamRegion::new(0x4000);
    // Program A at SHARED_BASE: R0 += 5; jmp SHARED_BASE
    a.write_bytes(0, &[0x01, 5, 0x06]).expect("write A");
    let mut emu = new_shared_emu(a.clone(), SHARED_BASE);
    // Give A smc_epoch = 1 and data_version = 1.
    a.mark_code_range(0x100, 4).expect("mark A");
    a.write_bytes(0x100, &[0x90]).expect("smc A -> 1");
    a.protect_range(0x2000, 0x1000, PagePerm::R | PagePerm::INIT)
        .expect("dv A -> 1");
    emu.mmu_mut()
        .attach_shared_ram(RAM_SP, SHARED_BASE + 0x1_0000, b)
        .expect("attach B");
    assert_eq!(emu.mmu().shared_ram_epochs().smc_epoch, 3);
    assert_eq!(emu.mmu().shared_ram_epochs().data_version, 3);

    let cfg = JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: if cfg!(target_arch = "x86_64") {
                1
            } else {
                u64::MAX
            },
            t2_threshold: if cfg!(feature = "cranelift") {
                1
            } else {
                u64::MAX
            },
        },
        enable_t1: cfg!(target_arch = "x86_64") && !cfg!(feature = "cranelift"),
        enable_t2: cfg!(feature = "cranelift"),
        single_vcpu: false,
        arena_bytes: 8 * 1024 * 1024,
        slab_bytes: 64 * 1024,
        ..JitConfig::default()
    };
    let mut jit = JitEngine::new(cfg).expect("jit");
    let _exit = jit.run(&mut emu, 2).expect("run A");
    assert_eq!(emu.get_reg("R0").expect("R0"), 5);
    let flushes_before = jit.stats().flushes;

    // Detach A and map private RAM at SHARED_BASE containing `R0 += 99; jmp SHARED_BASE`.
    let _det = emu.mmu_mut().detach_shared_ram(RAM_SP, SHARED_BASE);
    assert_eq!(emu.mmu().shared_ram_epochs().smc_epoch, 4);
    assert_eq!(emu.mmu().shared_ram_epochs().data_version, 4);
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, SHARED_BASE),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map priv");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, SHARED_BASE), &[0x01, 99, 0x06])
        .expect("write priv");
    let _exit = jit.run(&mut emu, 2).expect("run priv");
    assert_eq!(emu.get_reg("R0").expect("R0 after detach"), 104);
    assert!(jit.stats().flushes > flushes_before);
}

#[cfg(any(target_arch = "x86_64", feature = "cranelift"))]
struct RacingDecodePatcher {
    inner: TinySharedDecoder,
    shared: SharedRamRegion,
    armed: core::sync::atomic::AtomicBool,
}

#[cfg(any(target_arch = "x86_64", feature = "cranelift"))]
impl Decoder for RacingDecodePatcher {
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let decoded = self.inner.decode(addr, bytes, ctx)?;
        // Simulate a peer core patching `imm8` from `5` to `42` immediately after `fetch_bytes`
        // returned the old byte and before `compile_and_install` installs/dispatches the block.
        if addr.offset == SHARED_BASE
            && bytes.get(1) == Some(&5)
            && self.armed.swap(false, core::sync::atomic::Ordering::AcqRel)
        {
            self.shared
                .write_bytes(CODE_OFF + 1, &[42])
                .expect("peer race patch");
        }
        Ok(decoded)
    }

    fn spec_digest(&self) -> [u8; 32] {
        self.inner.spec_digest()
    }

    fn isa_info(&self) -> &IsaInfo {
        self.inner.isa_info()
    }
}

#[cfg(any(target_arch = "x86_64", feature = "cranelift"))]
fn run_compile_toctou_case(cfg: JitConfig) {
    let shared = SharedRamRegion::new(0x4000);
    shared
        .write_bytes(CODE_OFF, &[0x01, 5, 0x06])
        .expect("write prog");
    let dec = Arc::new(RacingDecodePatcher {
        inner: TinySharedDecoder::new(),
        shared: shared.clone(),
        armed: core::sync::atomic::AtomicBool::new(true),
    });
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .attach_shared_ram(RAM_SP, SHARED_BASE, shared)
        .expect("attach");
    emu.set_pc(Address::new(RAM_SP, SHARED_BASE));

    let mut jit = JitEngine::new(cfg).expect("jit");
    let _exit = jit.run(&mut emu, 2).expect("run");
    assert_eq!(
        emu.get_reg("R0").expect("R0"),
        42,
        "stale pre-patch instruction must not execute after compile-time peer SMC"
    );
    assert!(
        jit.stats().flushes >= 1,
        "compile-time peer SMC must flush stale compiled block before dispatch"
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn jit_tier1_compile_time_smc_toctou_flushes() {
    run_compile_toctou_case(JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: u64::MAX,
        },
        enable_t1: true,
        enable_t2: false,
        single_vcpu: false,
        arena_bytes: 8 * 1024 * 1024,
        slab_bytes: 64 * 1024,
        ..JitConfig::default()
    });
}

#[cfg(feature = "cranelift")]
#[test]
fn jit_tier2_compile_time_smc_toctou_flushes() {
    run_compile_toctou_case(JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: u64::MAX,
            t2_threshold: 1,
        },
        enable_t1: false,
        enable_t2: true,
        single_vcpu: false,
        arena_bytes: 8 * 1024 * 1024,
        slab_bytes: 64 * 1024,
        ..JitConfig::default()
    });
}

#[cfg(any(target_arch = "x86_64", feature = "cranelift"))]
#[test]
fn jit_shared_ram_persistent_tlb_survives_and_invalidates_on_snapshot_and_watchpoint() {
    let shared = SharedRamRegion::new(0x4000);
    // Program: R0 += 1; *(u64*)DATA_A = R0; R1 = *(u64*)DATA_A; jmp SHARED_BASE
    shared
        .write_bytes(CODE_OFF, &[0x01, 1, 0x04, 0x02, 0x06])
        .expect("write prog");
    // Pre-materialize the DATA_A page so steady-state runs hit the persistent direct TLB.
    shared
        .write_bytes(0x1000, &0u64.to_le_bytes())
        .expect("warm data");

    let mut emu = new_shared_emu(shared.clone(), SHARED_BASE);
    let mut jit = JitEngine::new(JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: if cfg!(target_arch = "x86_64") {
                1
            } else {
                u64::MAX
            },
            t2_threshold: if cfg!(feature = "cranelift") {
                2
            } else {
                u64::MAX
            },
        },
        enable_t1: cfg!(target_arch = "x86_64"),
        enable_t2: cfg!(feature = "cranelift"),
        single_vcpu: true,
        arena_bytes: 8 * 1024 * 1024,
        slab_bytes: 64 * 1024,
        ..JitConfig::default()
    })
    .expect("jit");

    // Warm up Tier-1/Tier-2 compilation (which marks fetched code bytes with `IN_CODE_CACHE`).
    for iter in 1..=2u64 {
        let exit = jit.run(&mut emu, 4).expect("warmup run");
        assert_eq!(exit, gndli_emu::EmuExit::StepLimit);
        assert_eq!(emu.get_reg("R0").expect("R0"), u128::from(iter));
        assert_eq!(emu.get_reg("R1").expect("R1"), u128::from(iter));
    }

    // Consecutive steady-state runs keep persistent shared-RAM TLB entries warm without bumping
    // `tlb_epoch`.
    let epoch_before = shared.tlb_epoch();
    for iter in 3..=5u64 {
        let exit = jit.run(&mut emu, 4).expect("steady run");
        assert_eq!(exit, gndli_emu::EmuExit::StepLimit);
        assert_eq!(emu.get_reg("R0").expect("R0"), u128::from(iter));
        assert_eq!(emu.get_reg("R1").expect("R1"), u128::from(iter));
    }
    assert_eq!(shared.tlb_epoch(), epoch_before);

    // Take an immutable CoW snapshot between runs (bumps tlb_epoch ONLY, NOT data_version).
    let dv_before = shared.data_version();
    let snap = shared.snapshot();
    assert_eq!(shared.data_version(), dv_before);
    assert!(shared.tlb_epoch() > epoch_before);

    // Next JIT store MUST invalidate the stale writable TLB entry and CoW-clone DATA_A instead of
    // mutating the frozen snapshot page in place.
    let exit = jit.run(&mut emu, 4).expect("post-snapshot run");
    assert_eq!(exit, gndli_emu::EmuExit::StepLimit);
    assert_eq!(emu.get_reg("R0").expect("R0"), 6);
    assert_eq!(emu.get_reg("R1").expect("R1"), 6);

    let mut live_buf = [0u8; 8];
    shared.read_bytes(0x1000, &mut live_buf).expect("live read");
    assert_eq!(u64::from_le_bytes(live_buf), 6);

    // Restoring `snap` must recover the pre-store value `5` (snapshot integrity preserved).
    shared.restore(&snap).expect("restore snap");
    shared
        .read_bytes(0x1000, &mut live_buf)
        .expect("restored read");
    assert_eq!(
        u64::from_le_bytes(live_buf),
        5,
        "persistent TLB must not mutate frozen snapshot pages after snapshot()"
    );

    // Re-warm persistent TLB on DATA_A, then arm a write watchpoint between runs.
    let _warm = jit.run(&mut emu, 4).expect("rewarm");
    shared
        .set_watchpoint(0x1000, 8, false, true, true)
        .expect("arm write watchpoint");
    let wp_exit = jit.run(&mut emu, 4).expect("watchpoint run");
    assert!(
        matches!(
            wp_exit,
            gndli_emu::EmuExit::Watchpoint {
                addr,
                is_write: true
            } if addr == Address::new(RAM_SP, DATA_A)
        ),
        "persistent TLB must invalidate when a watchpoint is armed between runs; got {wp_exit:?}"
    );
    shared
        .set_watchpoint(0x1000, 8, false, true, false)
        .expect("clear write watchpoint");

    // Verify contention fallback: a peer thread briefly holding `try_lock_direct` must not race
    // or stall JIT execution.
    let peer_shared = shared.clone();
    let hold_ready = Arc::new(std::sync::Barrier::new(2));
    let ready_clone = Arc::clone(&hold_ready);
    let peer = thread::spawn(move || {
        let guard = peer_shared.try_lock_direct().expect("peer direct lock");
        let _w = ready_clone.wait();
        thread::sleep(std::time::Duration::from_millis(5));
        drop(guard);
    });
    let _w = hold_ready.wait();
    let contended_exit = jit.run(&mut emu, 4).expect("contended run");
    assert_eq!(contended_exit, gndli_emu::EmuExit::StepLimit);
    peer.join().expect("peer join");
}
