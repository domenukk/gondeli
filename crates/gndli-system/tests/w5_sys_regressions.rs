// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-5 regression tests for `gndli-system`:
//! - `Chip::restore_fast_core_snapshot_report` / `CoreFuzzDriver` (`#658` #2 JIT-drained SMC
//!   and newly-written/executed RWX pages vs zero-SMC pure-data fast path)
//! - `Chip::install_user_op_overlay` (`#694` MINOR-2: preserves `SysUserOpHandler`, `PrivGuard`,
//!   CPL3/PL0 guards, `523b9be`, and survives `set_auto_sync_paging`/`set_el3`/`restore`)
//! - `G19` `SpeculationSim` all 10 transient channels (`SpectreV1`/`V2`/`V4`, `Bhi`, `GhostRace`,
//!   `Lvi`, `Mds`, `Sls`, `Dmp`, `TikTag`) + `Barrier` + `window == 0`
//! - 4-vCPU `VcpuCluster` determinism (`PSCI_CPU_ON`, `SBI_HSM`, `LAPIC SIPI`, `reset_vcpu`,
//!   `introspect_vcpu`, `snapshot`/`restore`) + 4-thread `ParallelMttcg` & `AtomicExclusiveMonitor`
//!   high-contention stress test

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{EmuExit, PagePerm, UserOpContext, UserOpHandler, UserOpOutcome, Value};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};
use gndli_system::{
    AtomicExclusiveMonitor, Chip, ChipConfig, ChipId, CoreResetOptions, DEFAULT_MONITOR_STRIPES,
    EXCLUSIVE_GRANULE_BYTES, IoPortRouter, IpiDeliveryMode, IpiShorthand, LapicIpi,
    PSCI_ALREADY_ON, PSCI_CPU_OFF, PSCI_CPU_ON, PSCI_SUCCESS, PSCI_VERSION, PSCI_VERSION_1_1,
    ParallelMttcg, PrivGuard, RegInit, SBI_ERR_ALREADY_AVAILABLE, SBI_HSM_HART_GET_STATUS,
    SBI_HSM_HART_START, SBI_HSM_HART_STOP, SBI_SUCCESS, SpecTraceOp, SpeculationSim, SysExit,
    TransientKind, VcpuCluster, VcpuState,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);

struct W5Dec(IsaInfo);

impl W5Dec {
    fn new(arch: ArchId) -> Arc<Self> {
        let mut regs = Vec::new();
        for (idx, name) in [
            "r0", "x0", "x1", "a0", "a1", "RAX", "RDX", "RCX", "SP", "PC", "cpsr",
        ]
        .iter()
        .enumerate()
        {
            regs.push(RegisterDef {
                name: (*name).into(),
                offset: (idx as u64) * 8,
                size: 8,
            });
        }
        Arc::new(Self(IsaInfo {
            language_id: format!("w5:{arch:?}"),
            arch,
            endian: Endianness::Little,
            addr_bits: 64,
            spaces: vec![
                SpaceDef {
                    id: RAM,
                    name: "ram".into(),
                    kind: AddressSpaceKind::Ram,
                    addr_bytes: 8,
                    wordsize: 1,
                    big_endian: false,
                    is_default: true,
                },
                SpaceDef {
                    id: CONST,
                    name: "const".into(),
                    kind: AddressSpaceKind::Constant,
                    addr_bytes: 8,
                    wordsize: 1,
                    big_endian: false,
                    is_default: false,
                },
                SpaceDef {
                    id: REG,
                    name: "register".into(),
                    kind: AddressSpaceKind::Register,
                    addr_bytes: 4,
                    wordsize: 1,
                    big_endian: false,
                    is_default: false,
                },
            ],
            default_space: RAM,
            const_space: CONST,
            register_space: REG,
            unique_space: REG,
            registers: RegisterMap::new(REG, regs),
            context_fields: Vec::new(),
            user_ops: vec![
                "halt".into(),
                "custom_op".into(),
                "wrmsr".into(),
                "rdmsr".into(),
                "sysret".into(),
                "__gndli_arm_sys".into(),
                "coproc_moveto_Control".into(),
                "coprocessor_movetoRt".into(),
                "mret".into(),
                "TLBI_ALLE2".into(),
            ],
            program_counter: Some("PC".into()),
            stack_pointer: Some("SP".into()),
            default_context: ContextState::default(),
            noflow_mask: ContextState::default(),
            max_inst_len: 1,
            unique_base: 0,
            unique_mask: 0,
        }))
    }
}

impl Decoder for W5Dec {
    fn isa_info(&self) -> &IsaInfo {
        &self.0
    }
    fn spec_digest(&self) -> [u8; 32] {
        [0x5a; 32]
    }
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let &op = bytes.first().ok_or_else(|| SleighError::Decode {
            addr,
            detail: "eof".into(),
        })?;
        let r0 = Varnode {
            space: REG,
            offset: 0,
            size: 8,
        };
        let callother = |uid: u32, out: Option<Varnode>| {
            vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: out,
                inputs: vec![Varnode {
                    space: CONST,
                    offset: u64::from(uid),
                    size: 4,
                }],
                target_space: None,
                user_op: Some(UserOpId(uid)),
            }]
        };
        let ops = match op {
            0x00 => Vec::new(),
            // r0 += 1
            0x01 => vec![PcodeInst {
                op: PcodeOp::IntAdd,
                output: Some(r0),
                inputs: vec![
                    r0,
                    Varnode {
                        space: CONST,
                        offset: 1,
                        size: 8,
                    },
                ],
                target_space: None,
                user_op: None,
            }],
            // r0 = 0x42
            0x02 => vec![PcodeInst {
                op: PcodeOp::Copy,
                output: Some(r0),
                inputs: vec![Varnode {
                    space: CONST,
                    offset: 0x42,
                    size: 8,
                }],
                target_space: None,
                user_op: None,
            }],
            // r0 = 0x99
            0x03 => vec![PcodeInst {
                op: PcodeOp::Copy,
                output: Some(r0),
                inputs: vec![Varnode {
                    space: CONST,
                    offset: 0x99,
                    size: 8,
                }],
                target_space: None,
                user_op: None,
            }],
            0x10 => callother(0, None),     // halt
            0x11 => callother(1, Some(r0)), // custom_op
            0x12 => callother(2, None),     // wrmsr
            0x13 => callother(3, Some(r0)), // rdmsr
            0x14 => callother(4, None),     // sysret
            0x15 => callother(5, None),     // __gndli_arm_sys
            0x16 => callother(6, None),     // coproc_moveto_Control
            0x17 => callother(7, None),     // coprocessor_movetoRt
            0x18 => callother(8, None),     // mret (requires RISC-V priv 3)
            0x19 => callother(9, None),     // TLBI_ALLE2 (requires AArch64 EL2)
            other => {
                return Err(SleighError::Decode {
                    addr,
                    detail: format!("bad op {other:#x}"),
                });
            }
        };
        Ok(DecodedInst {
            addr,
            len: 1,
            mnemonic: "op".into(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

#[test]
fn fast_core_snapshot_detects_drained_smc_and_new_rwx_code_page() {
    let mut chip = Chip::new(
        ChipConfig::new(ChipId(0), "jit0"),
        W5Dec::new(ArchId::X86_64),
    )
    .expect("chip");
    chip.map_ram(0x1000, 0x3000, PagePerm::RWX | PagePerm::INIT)
        .expect("ram");
    // Page 0x1000: existing code; Page 0x2000: pure data; Page 0x3000: uncompiled RWX scratch.
    chip.load_phys(0x1000, &[0x02, 0x10]).expect("code");
    let _marked = chip
        .emu_mut()
        .mmu_mut()
        .mark_code_range(Address::new(RAM, 0x1000), 2);
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    let snap = chip.capture_fast_core_snapshot(false).expect("snap");

    // 1. Pure data write -> touched_code_page == false (sub-us fast path preserved).
    chip.load_bytes(0x2010, &[0xaa, 0xbb]).expect("data");
    let rep_data = chip.restore_fast_core_snapshot_report(&snap).expect("rd");
    assert_eq!(rep_data.pages_restored, 1);
    assert!(!rep_data.touched_code_page);

    // 2. Mid-run SMC whose `smc_events` were already drained by JIT -> touched_code_page == true!
    chip.load_bytes(0x1000, &[0x03]).expect("smc");
    let drained = chip.emu_mut().mmu_mut().drain_smc_events();
    assert!(!drained.is_empty());
    assert!(!chip.emu().mmu().has_smc_events());
    let rep_smc = chip.restore_fast_core_snapshot_report(&snap).expect("rsmc");
    assert_eq!(rep_smc.pages_restored, 1);
    assert!(rep_smc.touched_code_page);
    let mut restored_byte = [0u8; 1];
    chip.read_phys(0x1000, &mut restored_byte).expect("rb");
    assert_eq!(restored_byte[0], 0x02);

    // 3. Newly-written and executed RWX page (not marked IN_CODE_CACHE at snapshot time).
    chip.load_bytes(0x3000, &[0x03, 0x10]).expect("shellcode");
    let _marked2 = chip
        .emu_mut()
        .mmu_mut()
        .mark_code_range(Address::new(RAM, 0x3000), 2);
    assert!(!chip.emu().mmu().has_smc_events());
    let rep_rwx = chip.restore_fast_core_snapshot_report(&snap).expect("rrwx");
    assert!(rep_rwx.pages_restored >= 1);
    assert!(rep_rwx.touched_code_page);

    // 4. With JIT enabled, pure-data restore keeps JIT flush count unchanged, while drained SMC
    //    and newly-written/executed RWX pages increment `jit.stats().flushes`.
    let mut cfg = ChipConfig::new(ChipId(9), "jit-live");
    cfg.use_jit = true;
    let mut jchip = Chip::new(cfg, W5Dec::new(ArchId::X86_64)).expect("jchip");
    jchip
        .map_ram(0x1000, 0x3000, PagePerm::RWX | PagePerm::INIT)
        .expect("jram");
    jchip.load_phys(0x1000, &[0x02, 0x10]).expect("jcode");
    let _jm1 = jchip
        .emu_mut()
        .mmu_mut()
        .mark_code_range(Address::new(RAM, 0x1000), 2);
    jchip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    let jsnap = jchip.capture_fast_core_snapshot(false).expect("jsnap");
    let flushes0 = jchip.jit().expect("jit").stats().flushes;
    jchip.load_bytes(0x2000, &[0x55]).expect("jdata");
    let jd = jchip
        .restore_fast_core_snapshot_report(&jsnap)
        .expect("jrd");
    assert!(!jd.touched_code_page);
    assert_eq!(jchip.jit().expect("jit").stats().flushes, flushes0);
    jchip.load_bytes(0x1000, &[0x03]).expect("jsmc");
    let _drained = jchip.emu_mut().mmu_mut().drain_smc_events();
    let js = jchip
        .restore_fast_core_snapshot_report(&jsnap)
        .expect("jrs");
    assert!(js.touched_code_page);
    assert!(jchip.jit().expect("jit").stats().flushes > flushes0);
    let flushes1 = jchip.jit().expect("jit").stats().flushes;
    jchip.load_bytes(0x3000, &[0x03, 0x10]).expect("jrwx");
    let _jm2 = jchip
        .emu_mut()
        .mmu_mut()
        .mark_code_range(Address::new(RAM, 0x3000), 2);
    let jr = jchip
        .restore_fast_core_snapshot_report(&jsnap)
        .expect("jrr");
    assert!(jr.touched_code_page);
    assert!(jchip.jit().expect("jit").stats().flushes > flushes1);
}

struct SpyOverlay {
    hits: Arc<Mutex<Vec<String>>>,
    fallback: Box<dyn UserOpHandler>,
}

impl UserOpHandler for SpyOverlay {
    fn handle(
        &mut self,
        user_op: UserOpId,
        name: &str,
        args: &[Value],
        out_size: Option<u8>,
        ctx: &mut UserOpContext<'_>,
    ) -> Result<UserOpOutcome, EmuExit> {
        self.hits.lock().expect("lock").push(name.to_string());
        if name == "custom_op" {
            return Ok(UserOpOutcome::Continue(Some(Value::from_u64(
                0xbeef,
                out_size.unwrap_or(8),
            ))));
        }
        self.fallback.handle(user_op, name, args, out_size, ctx)
    }
}

#[test]
fn user_op_overlay_preserves_sys_handler_and_priv_guards() {
    let mut chip = Chip::new(
        ChipConfig::new(ChipId(0), "x64"),
        W5Dec::new(ArchId::X86_64),
    )
    .expect("chip");
    chip.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .expect("ram");
    // 0x1000: custom_op, 0x1001: halt, 0x1002: wrmsr, 0x1003: sysret, 0x1004: __gndli_arm_sys
    chip.load_phys(0x1000, &[0x11, 0x10, 0x12, 0x14, 0x15])
        .expect("code");

    let hits = Arc::new(Mutex::new(Vec::new()));
    let hits_clone = Arc::clone(&hits);
    chip.install_user_op_overlay(move |fallback| {
        Box::new(SpyOverlay {
            hits: hits_clone,
            fallback,
        })
    });
    assert!(chip.has_user_op_overlay());

    // Mutating chip config after installing overlay must keep overlay active and update fallback.
    chip.set_auto_sync_paging(true);
    chip.set_io_ports(Some(Arc::new(Mutex::new(IoPortRouter::new()))));
    assert!(chip.has_user_op_overlay());

    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    assert_eq!(chip.run_instructions(5).expect("run"), SysExit::Halted);
    assert_eq!(chip.emu().get_reg("r0").expect("r0"), 0xbeef);
    assert_eq!(
        *hits.lock().expect("lock"),
        vec!["custom_op".to_string(), "halt".to_string()]
    );

    // At CPL3 (priv 0) with PrivGuard enabled, `wrmsr` traps BEFORE overlay runs.
    hits.lock().expect("lock").clear();
    chip.set_halted(false);
    chip.set_priv_level(Some(0));
    chip.emu_mut().set_pc(Address::new(RAM, 0x1002));
    assert!(matches!(
        chip.run_instructions(1).expect("wrmsr"),
        SysExit::TrustViolation { .. }
    ));
    assert!(hits.lock().expect("lock").is_empty());

    // Even with PrivGuard disabled (`fast_priv`), CPL3 `sysret` bypasses overlay and hits
    // `523b9be`'s CPL3 sysret guard!
    chip.set_priv_guard(PrivGuard::disabled());
    chip.emu_mut().set_pc(Address::new(RAM, 0x1003));
    let ex_sysret = chip.run_instructions(1).expect("sysret");
    assert!(
        matches!(
            ex_sysret,
            SysExit::UnmodeledAccess { ref component, .. }
                if component == "sysretPrivilegeViolation"
        ),
        "expected sysretPrivilegeViolation, got {ex_sysret:?}"
    );
    assert!(hits.lock().expect("lock").is_empty());

    // Internal `__gndli_*` synthetic op never invokes the overlay even at priv 1.
    chip.set_priv_level(Some(1));
    chip.emu_mut().set_pc(Address::new(RAM, 0x1004));
    let _ex_int = chip.run_instructions(1).expect("int");
    assert!(hits.lock().expect("lock").is_empty());

    // ARM PL0 `coproc_moveto_*` and `coprocessor_*` bypass overlay even with PrivGuard disabled.
    let mut arm =
        Chip::new(ChipConfig::new(ChipId(1), "arm"), W5Dec::new(ArchId::Arm)).expect("arm");
    arm.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .expect("ram");
    arm.load_phys(0x1000, &[0x16, 0x17]).expect("arm code");
    let arm_hits = Arc::new(Mutex::new(Vec::new()));
    let arm_hits_c = Arc::clone(&arm_hits);
    arm.install_user_op_overlay(move |fallback| {
        Box::new(SpyOverlay {
            hits: arm_hits_c,
            fallback,
        })
    });
    arm.set_priv_guard(PrivGuard::disabled());
    arm.set_priv_level(Some(0));
    arm.emu_mut().set_pc(Address::new(RAM, 0x1000));
    let ex_cp1 = arm.run_instructions(1).expect("cp1");
    assert!(
        matches!(ex_cp1, SysExit::TrustViolation { .. }),
        "{ex_cp1:?}"
    );
    assert!(arm_hits.lock().expect("lock").is_empty());
    arm.emu_mut().set_pc(Address::new(RAM, 0x1001));
    let _ex_cp2 = arm.run_instructions(1).expect("cp2");
    assert!(arm_hits.lock().expect("lock").is_empty());

    // `Chip::restore` toggling `auto_sync_paging` preserves the installed overlay.
    let snap_auto = chip.snapshot().expect("snap_auto");
    chip.set_auto_sync_paging(false);
    chip.restore(&snap_auto).expect("restore_auto");
    assert!(chip.has_user_op_overlay());
    assert!(chip.auto_sync_paging());
    hits.lock().expect("lock").clear();
    chip.set_halted(false);
    chip.set_priv_level(Some(1));
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    assert_eq!(chip.run_instructions(5).expect("run2"), SysExit::Halted);
    assert_eq!(
        *hits.lock().expect("lock"),
        vec!["custom_op".to_string(), "halt".to_string()]
    );

    // `clear_user_op_overlay` restores bare `SysUserOpHandler`.
    chip.clear_user_op_overlay();
    assert!(!chip.has_user_op_overlay());

    // MAJOR-3: Even at `priv_lvl == 1` with `PrivGuard::disabled()`, ops requiring higher
    // privilege (RISC-V S-mode `mret` -> priv 3, AArch64 EL1 `TLBI_ALLE2` -> EL2) bypass the
    // custom overlay and route straight to `SysUserOpHandler`.
    for (arch, opcode, id) in [
        (ArchId::Riscv64, 0x18u8, 2u16),
        (ArchId::Aarch64, 0x19u8, 3u16),
    ] {
        let mut c = Chip::new(ChipConfig::new(ChipId(id), "hi"), W5Dec::new(arch)).expect("c");
        c.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
            .expect("ram");
        c.load_phys(0x1000, &[opcode]).expect("code");
        let h = Arc::new(Mutex::new(Vec::new()));
        let hc = Arc::clone(&h);
        c.install_user_op_overlay(move |fallback| Box::new(SpyOverlay { hits: hc, fallback }));
        c.set_priv_guard(PrivGuard::disabled());
        c.set_priv_level(Some(1));
        c.emu_mut().set_pc(Address::new(RAM, 0x1000));
        let _ex = c.run_instructions(1).expect("run");
        assert!(h.lock().expect("lock").is_empty(), "{arch:?} overlay ran");
    }
}

#[test]
fn g19_all_ten_transient_channels_and_barriers() {
    assert_eq!(TransientKind::all().len(), 10);
    let sim = SpeculationSim::new(3);
    assert_eq!(sim.window(), 3);
    let trace = vec![
        SpecTraceOp::CondBranch { pc: 0x10 },
        SpecTraceOp::Load {
            pc: 0x14,
            secret_dependent_addr: true,
        },
        SpecTraceOp::Barrier,
        SpecTraceOp::IndirectOrRet { pc: 0x20 },
        SpecTraceOp::Load {
            pc: 0x24,
            secret_dependent_addr: true,
        },
        SpecTraceOp::Barrier,
        SpecTraceOp::Store {
            pc: 0x30,
            addr: 0x8000,
        },
        SpecTraceOp::BypassableLoad {
            pc: 0x34,
            addr: 0x8000,
            stale_secret: true,
        },
        SpecTraceOp::Barrier,
        // Barrier blocks stale store bypass:
        SpecTraceOp::BypassableLoad {
            pc: 0x38,
            addr: 0x8000,
            stale_secret: true,
        },
        SpecTraceOp::IndirectBranchBhi {
            pc: 0x40,
            attacker_history: true,
        },
        SpecTraceOp::Load {
            pc: 0x44,
            secret_dependent_addr: true,
        },
        SpecTraceOp::Barrier,
        SpecTraceOp::SpecLockAcquire {
            pc: 0x50,
            lock_id: 1,
        },
        SpecTraceOp::Load {
            pc: 0x54,
            secret_dependent_addr: true,
        },
        SpecTraceOp::Barrier,
        SpecTraceOp::FaultingLoad {
            pc: 0x60,
            mds_secret: false,
            lvi_injected: true,
        },
        SpecTraceOp::Load {
            pc: 0x64,
            secret_dependent_addr: true,
        },
        SpecTraceOp::Barrier,
        SpecTraceOp::FaultingLoad {
            pc: 0x70,
            mds_secret: true,
            lvi_injected: false,
        },
        SpecTraceOp::Load {
            pc: 0x74,
            secret_dependent_addr: true,
        },
        SpecTraceOp::Barrier,
        SpecTraceOp::UncondRetSls { pc: 0x80 },
        SpecTraceOp::Load {
            pc: 0x84,
            secret_dependent_addr: true,
        },
        SpecTraceOp::Barrier,
        SpecTraceOp::PointerLikeLoad {
            pc: 0x90,
            secret_ptr: true,
        },
        SpecTraceOp::CondBranch { pc: 0xa0 },
        SpecTraceOp::TaggedLoad {
            pc: 0xa4,
            tag_match: true,
            probe_secret_tag: true,
        },
    ];
    let findings = sim.scan(&trace);
    let kinds: Vec<TransientKind> = findings.iter().map(|f| f.kind).collect();
    assert_eq!(kinds, TransientKind::all());
    for &k in TransientKind::all() {
        assert!(!k.as_str().is_empty());
    }
    assert!(SpeculationSim::new(0).scan(&trace).is_empty());

    // MINOR-3: trigger ops age pending stores, and non-triggering BHI/FaultingLoad ops decrement
    // an already-active speculation window.
    let sim1 = SpeculationSim::new(1);
    let aged_store = sim1.scan(&[
        SpecTraceOp::Store {
            pc: 0x10,
            addr: 0x40,
        },
        SpecTraceOp::CondBranch { pc: 0x14 },
        SpecTraceOp::BypassableLoad {
            pc: 0x18,
            addr: 0x40,
            stale_secret: true,
        },
    ]);
    assert!(aged_store.is_empty(), "{aged_store:?}");
    let aged_win = sim1.scan(&[
        SpecTraceOp::CondBranch { pc: 0x20 },
        SpecTraceOp::IndirectBranchBhi {
            pc: 0x24,
            attacker_history: false,
        },
        SpecTraceOp::Load {
            pc: 0x28,
            secret_dependent_addr: true,
        },
    ]);
    assert!(aged_win.is_empty(), "{aged_win:?}");
}

#[test]
fn four_vcpu_cluster_determinism_and_mttcg_stress() {
    let make_chip = |arch: ArchId, id: u16, code: &[u8]| {
        let mut ch = Chip::new(
            ChipConfig::new(ChipId(id), format!("cpu{id}")),
            W5Dec::new(arch),
        )
        .expect("chip");
        ch.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
            .expect("ram");
        ch.load_phys(0x1000, code).expect("code");
        ch.emu_mut().set_pc(Address::new(RAM, 0x1000));
        ch
    };
    let prog = [0x01, 0x01, 0x01, 0x01, 0x01, 0x10]; // r0 += 5; halt

    // 4-vCPU PSCI bring-up, reset_vcpu, introspect_vcpu, snapshot/restore determinism.
    let mut c1 = VcpuCluster::new(2);
    let mut c2 = VcpuCluster::new(2);
    for c in [&mut c1, &mut c2] {
        for i in 0..4u32 {
            let st = if i == 0 {
                VcpuState::Running
            } else {
                VcpuState::Off
            };
            c.add_vcpu(
                i,
                u64::from(i),
                make_chip(ArchId::Aarch64, i as u16, &prog),
                st,
            )
            .expect("add");
        }
        assert_eq!(
            c.psci_call(0, PSCI_VERSION, 0, 0, 0),
            i64::from(PSCI_VERSION_1_1)
        );
        for i in 1..4u32 {
            assert_eq!(
                c.psci_call(0, PSCI_CPU_ON, u64::from(i), 0x1000, 0x100 + u64::from(i)),
                PSCI_SUCCESS
            );
            assert_eq!(
                c.psci_call(0, PSCI_CPU_ON, u64::from(i), 0x1000, 0),
                PSCI_ALREADY_ON
            );
        }
    }
    let snap = c1.snapshot().expect("snap");
    let _r1 = c1.run_rounds(10).expect("r1");
    let _r2 = c2.run_rounds(10).expect("r2");
    for i in 0..4u32 {
        let i1 = c1.introspect_vcpu(i, &["r0", "x0"]).expect("i1");
        let i2 = c2.introspect_vcpu(i, &["r0", "x0"]).expect("i2");
        assert_eq!(i1.registers, i2.registers);
        assert_eq!(i1.registers["r0"], 5);
        assert_eq!(c1.vcpu_state(i), Some(VcpuState::Halted));
    }
    // Reset only vCPU 2 and re-run; peers stay at r0 == 5.
    c1.reset_vcpu(
        2,
        &CoreResetOptions {
            entry_pc: Some(0x1000),
            init_regs: vec![RegInit {
                name: "r0".into(),
                value: 10,
            }],
            ..CoreResetOptions::default()
        },
        VcpuState::Running,
    )
    .expect("reset2");
    let _r3 = c1.run_rounds(10).expect("r3");
    assert_eq!(
        c1.introspect_vcpu(2, &["r0"]).expect("i2").registers["r0"],
        15
    );
    assert_eq!(
        c1.introspect_vcpu(1, &["r0"]).expect("i1").registers["r0"],
        5
    );
    assert_eq!(c1.psci_call(2, PSCI_CPU_OFF, 0, 0, 0), PSCI_SUCCESS);
    assert_eq!(c1.vcpu_state(2), Some(VcpuState::Off));
    c1.restore(&snap).expect("restore");
    assert_eq!(c1.running_count(), 4);

    // 4-vCPU RISC-V SBI HSM.
    let mut rv = VcpuCluster::new(4);
    for i in 0..4u32 {
        let st = if i == 0 {
            VcpuState::Running
        } else {
            VcpuState::Off
        };
        rv.add_vcpu(
            i,
            u64::from(i),
            make_chip(ArchId::Riscv64, i as u16, &prog),
            st,
        )
        .expect("add rv");
    }
    for i in 1..4u32 {
        let ret = rv.sbi_hsm_call(
            0,
            SBI_HSM_HART_START,
            u64::from(i),
            0x1000,
            0x200 + u64::from(i),
        );
        assert_eq!(ret.error, SBI_SUCCESS);
        let dup = rv.sbi_hsm_call(0, SBI_HSM_HART_START, u64::from(i), 0x1000, 0);
        assert_eq!(dup.error, SBI_ERR_ALREADY_AVAILABLE);
        assert_eq!(
            rv.sbi_hsm_call(0, SBI_HSM_HART_GET_STATUS, u64::from(i), 0, 0)
                .value,
            0
        );
    }
    assert_eq!(
        rv.sbi_hsm_call(3, SBI_HSM_HART_STOP, 0, 0, 0).error,
        SBI_SUCCESS
    );
    assert_eq!(rv.vcpu_state(3), Some(VcpuState::Off));

    // 4-vCPU x86_64 LAPIC INIT/SIPI.
    let mut x86 = VcpuCluster::new(4);
    for i in 0..4u32 {
        let st = if i == 0 {
            VcpuState::Running
        } else {
            VcpuState::Off
        };
        x86.add_vcpu(
            i,
            u64::from(i),
            make_chip(ArchId::X86_64, i as u16, &prog),
            st,
        )
        .expect("add x86");
    }
    let sipi = LapicIpi {
        vector: 0x01, // 0x1000
        delivery_mode: IpiDeliveryMode::StartUp,
        shorthand: IpiShorthand::AllExcludingSelf,
        dest_apic_id: 0,
        level_assert: true,
        trigger_level: false,
    };
    assert_eq!(x86.deliver_lapic_ipi(0, sipi), 3);
    assert_eq!(x86.running_count(), 4);

    // 4-thread ParallelMttcg + AtomicExclusiveMonitor contention stress.
    let mut mttcg = ParallelMttcg::new();
    for i in 0..4u32 {
        let st = if i == 0 {
            VcpuState::Running
        } else {
            VcpuState::Off
        };
        mttcg
            .add_vcpu(i, make_chip(ArchId::Aarch64, i as u16, &prog), st)
            .expect("add m");
    }
    for i in 1..4u32 {
        mttcg.power_on_vcpu(i, 0x1000).expect("on");
    }
    let rep = mttcg.run_rounds(10, 2).expect("mttcg run");
    assert_eq!(rep.rounds_executed, 10);
    for i in 0..4u32 {
        assert_eq!(rep.per_vcpu_state[&i], VcpuState::Halted);
        assert_eq!(
            mttcg.vcpu(i).expect("v").emu().get_reg("r0").expect("r0"),
            5
        );
    }

    let monitor = Arc::new(AtomicExclusiveMonitor::new(
        DEFAULT_MONITOR_STRIPES,
        EXCLUSIVE_GRANULE_BYTES,
    ));
    let total_wins = Arc::new(AtomicU64::new(0));
    std::thread::scope(|scope| {
        for tid in 0..4u16 {
            let mon = Arc::clone(&monitor);
            let wins = Arc::clone(&total_wins);
            let _h = scope.spawn(move || {
                let mut local_wins = 0u64;
                for iter in 0..500u64 {
                    let addr = if iter % 3 == 0 {
                        0x4000 // heavily contended shared granule
                    } else {
                        0x8000 + u64::from(tid) * 64 // disjoint per-vCPU granule
                    };
                    let width = match iter % 4 {
                        0 => 1u8,
                        1 => 2,
                        2 => 4,
                        _ => 8,
                    };
                    let tok = mon.reserve(tid, addr, width).expect("res");
                    if mon.store_exclusive(tok).expect("sc") {
                        local_wins += 1;
                    }
                    // Duplicate consume of same token must always fail.
                    assert!(!mon.store_exclusive(tok).expect("sc2"));
                    if iter % 17 == 0 {
                        mon.invalidate_addr(0x4000);
                    }
                }
                let _prev = wins.fetch_add(local_wins, Ordering::Relaxed);
            });
        }
    });
    assert!(total_wins.load(Ordering::Relaxed) >= 4 * 300);
}
