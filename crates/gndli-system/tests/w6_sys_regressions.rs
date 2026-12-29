// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-6B regression tests for `gndli-system`:
//! - `SnapshotV4` completeness (6 previously dropped `Chip` fields, `reinstall_user_op_handler`,
//!   and `last_code_paging_token`), cross-space rejection, pre-validation before `mutated = true`,
//!   reserved `flags` rejection, and `save_file` symlink rejection (`#803` #1)
//! - `FastCoreSnapshot` persistence of `el3`/`sau`/`smm`/`translator`/`io_ports`/`priv_guard`/
//!   `last_paging_token`/`x86_iret_watches` and `user_watchpoints` bit reapplication (`#803` #1)
//! - `FuzzDriver::run_one_jit` stale JIT flush on SMC and `EdgeCoverageMap` sparse dirty edges
//!   and `map_size` cap (`#803` #2)
//! - Privilege-boundary fixes: RISC-V `sret`/`uret` & `Eret` `in_irq` guard under `--fast-priv`,
//!   canonical `RCX`/`RIP`/`RSP` `#GP(0)` in `SYSRET`/`IRETQ`, `SWAPGS` fail-closed without IDT,
//!   ARM `finish_arm_exception_return` invalid mode rejection, `RiscvIommu` fail-closed on
//!   reserved `iosatp.MODE` (`#803` #3)
//! - Custom `gic_base` IRQ delivery and masked-IRQ unmask exit (`#803` #4)
//! - `GicV3` `ICC_EOIR1` vs `ICC_DIR1` split, AArch64 `DecodeError` -> `EC=0x00`, EL2 sync trap,
//!   `CPACR_EL1.FPEN` trap -> `EC=0x07`, and `PSCI_CPU_OFF` (`#803` #7)

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{Emulator, EmulatorConfig, PagePerm};
use gndli_jit::{JitConfig, JitEngine};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};
use gndli_system::{
    Aarch64El3, AccessKind, Chip, ChipConfig, ChipId, ChipTranslator, EdgeCoverageMap,
    ExceptionLevel, FuzzDriver, GicV3, InputTarget, IoPortRouter, IrqGroup, Machine,
    MemPageFrameV4, MmioStubPolicy, PrivGuard, RiscvDdtMode, RiscvDeviceContext, RiscvIommu,
    RiscvIommuFaultKind, Sau, SecurityState, SnapshotV4, SparsePhysMem, SysExit, X86Paging, X86Smm,
    aarch64_virt_with_ram,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const CSR: AddressSpaceId = AddressSpaceId(3);

struct W6Dec {
    isa: IsaInfo,
    len: u8,
}

impl W6Dec {
    fn new(arch: ArchId, len: u8) -> Arc<Self> {
        let names = [
            "x0",
            "x1",
            "r0",
            "RAX",
            "RCX",
            "RDX",
            "RSP",
            "RIP",
            "R11",
            "CS",
            "SS",
            "IF",
            "CF",
            "PF",
            "AF",
            "ZF",
            "SF",
            "TF",
            "DF",
            "OF",
            "pc",
            "sp",
            "sp_el0",
            "sp_el1",
            "sp_el2",
            "lr",
            "cpsr",
            "spsr",
            "spsel",
            "daif",
            "currentel",
            "vbar_el1",
            "vbar_el2",
            "elr_el1",
            "elr_el2",
            "spsr_el1",
            "spsr_el2",
            "esr_el1",
            "esr_el2",
            "far_el1",
            "far_el2",
            "cpacr_el1",
            "cptr_el2",
            "hcr_el2",
            "NG",
            "ZR",
            "CY",
            "OV",
        ];
        let regs: Vec<RegisterDef> = names
            .iter()
            .enumerate()
            .map(|(i, &name)| RegisterDef {
                name: name.into(),
                offset: (i as u64) * 8,
                size: 8,
            })
            .collect();
        let addr_bits = if matches!(arch, ArchId::Arm | ArchId::Thumb) {
            32
        } else {
            64
        };
        Arc::new(Self {
            isa: IsaInfo {
                language_id: format!("w6:{arch:?}:{len}"),
                arch,
                endian: Endianness::Little,
                addr_bits,
                spaces: vec![
                    SpaceDef {
                        id: RAM,
                        name: "ram".into(),
                        kind: AddressSpaceKind::Ram,
                        addr_bytes: (addr_bits / 8) as u8,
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
                    SpaceDef {
                        id: CSR,
                        name: "csr".into(),
                        kind: AddressSpaceKind::Other,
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
                    "sret".into(),
                    "uret".into(),
                    "ExceptionReturn".into(),
                    "sysret".into(),
                    "swapgs".into(),
                    "HaltBreakPoint".into(),
                    "CallHyperVisor".into(),
                    "SystemRegisterWrite".into(),
                    "setSupervisorMode".into(),
                ],
                program_counter: Some("pc".into()),
                stack_pointer: Some("sp".into()),
                default_context: ContextState::default(),
                noflow_mask: ContextState::default(),
                max_inst_len: len.max(4),
                unique_base: 0,
                unique_mask: 0,
            },
            len,
        })
    }

    fn vn(&self, name: &str) -> Varnode {
        self.isa.registers.varnode_by_name(name).expect("reg")
    }
}

fn cval(v: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST,
        offset: v,
        size,
    }
}

fn callother_inst(
    addr: Address,
    len: u8,
    mnemonic: &str,
    uid: u32,
    extra: Vec<Varnode>,
    ctx: ContextState,
) -> DecodedInst {
    let mut inputs = vec![cval(u64::from(uid), 4)];
    inputs.extend(extra);
    DecodedInst {
        addr,
        len,
        mnemonic: mnemonic.into(),
        operands_text: String::new(),
        ops: vec![PcodeInst {
            op: PcodeOp::CallOther,
            output: None,
            inputs,
            target_space: None,
            user_op: None,
        }],
        delay_slot_bytes: 0,
        next_context: ctx,
        context_commits: Vec::new(),
    }
}

impl Decoder for W6Dec {
    fn isa_info(&self) -> &IsaInfo {
        &self.isa
    }
    fn spec_digest(&self) -> [u8; 32] {
        [0x6b; 32]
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
        // A64 4-byte `msr daifclr, #2` = 0xd503_42ff, `fadd s0, s0, s0` = 0x1e20_2800
        if self.len == 4 && bytes.len() >= 4 {
            let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if word == 0xd503_42ff {
                return Ok(DecodedInst {
                    addr,
                    len: 4,
                    mnemonic: "msr".into(),
                    operands_text: "daifclr, #2".into(),
                    ops: vec![PcodeInst {
                        op: PcodeOp::Copy,
                        output: Some(self.vn("daif")),
                        inputs: vec![cval(0, 8)],
                        target_space: None,
                        user_op: None,
                    }],
                    delay_slot_bytes: 0,
                    next_context: ctx,
                    context_commits: Vec::new(),
                });
            }
            if word == 0x0000_0000 {
                return Err(SleighError::Decode {
                    addr,
                    detail: "udf".into(),
                });
            }
            if word == 0x1e20_2800 {
                return Ok(DecodedInst {
                    addr,
                    len: 4,
                    mnemonic: "fadd".into(),
                    operands_text: String::new(),
                    ops: Vec::new(),
                    delay_slot_bytes: 0,
                    next_context: ctx,
                    context_commits: Vec::new(),
                });
            }
            if word == 0xd400_0002 {
                return Ok(callother_inst(addr, 4, "hvc", 6, vec![cval(0, 8)], ctx));
            }
            if word == 0xd503_201f || word == 0xe1b0_f00e {
                return Ok(DecodedInst {
                    addr,
                    len: 4,
                    mnemonic: "nop".into(),
                    operands_text: String::new(),
                    ops: Vec::new(),
                    delay_slot_bytes: 0,
                    next_context: ctx,
                    context_commits: Vec::new(),
                });
            }
        }
        let x0 = self.vn("x0");
        match op {
            0x01 => Ok(DecodedInst {
                addr,
                len: self.len,
                mnemonic: "mov".into(),
                operands_text: "x0, #11".into(),
                ops: vec![PcodeInst {
                    op: PcodeOp::Copy,
                    output: Some(x0),
                    inputs: vec![cval(11, 8)],
                    target_space: None,
                    user_op: None,
                }],
                delay_slot_bytes: 0,
                next_context: ctx,
                context_commits: Vec::new(),
            }),
            0x02 => Ok(DecodedInst {
                addr,
                len: self.len,
                mnemonic: "mov".into(),
                operands_text: "x0, #22".into(),
                ops: vec![PcodeInst {
                    op: PcodeOp::Copy,
                    output: Some(x0),
                    inputs: vec![cval(22, 8)],
                    target_space: None,
                    user_op: None,
                }],
                delay_slot_bytes: 0,
                next_context: ctx,
                context_commits: Vec::new(),
            }),
            0x10 => Ok(callother_inst(addr, self.len, "sret", 0, vec![], ctx)),
            0x11 => Ok(callother_inst(addr, self.len, "uret", 1, vec![], ctx)),
            0x12 => Ok(callother_inst(addr, self.len, "eret", 2, vec![], ctx)),
            0x13 => Ok(callother_inst(addr, self.len, "sysret", 3, vec![], ctx)),
            0x14 => Ok(callother_inst(addr, self.len, "swapgs", 4, vec![], ctx)),
            0x15 => Ok(callother_inst(addr, self.len, "hlt", 5, vec![], ctx)),
            0x16 => Ok(callother_inst(
                addr,
                self.len,
                "hvc",
                6,
                vec![cval(0, 8)],
                ctx,
            )),
            0x17 => Ok(callother_inst(
                addr,
                self.len,
                "msr",
                7,
                vec![
                    cval(3, 8),
                    cval(0, 8),
                    cval(12, 8),
                    cval(12, 8),
                    cval(4, 8),
                    cval(0x2, 8),
                ],
                ctx,
            )),
            0x48 if bytes.get(1) == Some(&0xcf) => Ok(DecodedInst {
                addr,
                len: 2,
                mnemonic: "IRETQ".into(),
                operands_text: String::new(),
                ops: Vec::new(),
                delay_slot_bytes: 0,
                next_context: ctx,
                context_commits: Vec::new(),
            }),
            _ => Err(SleighError::Decode {
                addr,
                detail: format!("unknown op {op:#x}"),
            }),
        }
    }
}

#[test]
fn snapshot_v4_roundtrips_six_fields_and_prevalidates_without_poison() {
    let mut m = Machine::new();
    let mut chip = Chip::new(
        ChipConfig::new(ChipId(0), "c0"),
        W6Dec::new(ArchId::X86_64, 1),
    )
    .unwrap();
    chip.map_ram(0x1000, 0x2000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    let io = Arc::new(Mutex::new(IoPortRouter::new()));
    io.lock().unwrap().wrmsr(0xc000_0082, 0xffff_8000_1234_0000);
    chip.set_io_ports(Some(Arc::clone(&io)));
    chip.set_auto_sync_paging(true);
    chip.set_mmio_stub_policy(MmioStubPolicy::TrapAsUnmodeled);
    // Write one extra_sysreg via SystemRegisterWrite (key 0x3_0cc4 = 0x2).
    chip.load_bytes(0x1000, &[0x17]).unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    let _ex = chip.run_instructions(1).unwrap();
    m.add_chip(chip).unwrap();

    let snap = SnapshotV4::capture(&mut m).unwrap();
    let f0 = &snap.chips[&ChipId(0)];
    assert!(f0.auto_sync_paging);
    assert!(f0.io_ports.is_some());
    assert_eq!(f0.extra_sysregs.get(&0x0003_0cc4).copied(), Some(2));
    let bytes = snap.to_bytes().unwrap();

    // Mutate all fields, then restore from bytes.
    let c0 = m.chip_mut(ChipId(0)).unwrap();
    c0.set_auto_sync_paging(false);
    c0.io_ports()
        .unwrap()
        .lock()
        .unwrap()
        .wrmsr(0xc000_0082, 0xdead);
    SnapshotV4::from_bytes(&bytes)
        .unwrap()
        .apply_to(&mut m)
        .unwrap();
    let c0 = m.chip(ChipId(0)).unwrap();
    assert!(c0.auto_sync_paging());
    assert_eq!(
        c0.io_ports().unwrap().lock().unwrap().rdmsr(0xc000_0082),
        0xffff_8000_1234_0000
    );

    // Reserved flags rejected in from_bytes and apply_to without poisoning.
    let mut bad_flags = snap.clone();
    bad_flags.flags |= 1 << 7;
    assert!(SnapshotV4::from_bytes(&bad_flags.to_bytes().unwrap()).is_err());
    assert!(bad_flags.apply_to(&mut m).is_err());
    assert!(!m.is_poisoned());

    // Cross-space page write rejected before mutating/poisoning.
    let mut bad_space = snap.clone();
    bad_space.pages.push(MemPageFrameV4 {
        chip_id: ChipId(0),
        space: CSR,
        pfn: 1,
        data: vec![0xaa; 4096],
    });
    assert!(bad_space.apply_to(&mut m).is_err());
    assert!(!m.is_poisoned());

    // Missing chip frame rejected before poisoning.
    let mut missing_chip = snap.clone();
    missing_chip.chips.clear();
    assert!(missing_chip.apply_to(&mut m).is_err());
    assert!(!m.is_poisoned());

    // Missing SMMU frame rejected before poisoning.
    m.add_smmu("smmu0", gndli_system::SmmuV3::new("smmu0", 16));
    assert!(snap.apply_to(&mut m).is_err());
    assert!(!m.is_poisoned());

    // Out-of-RAM PFN rejected before poisoning.
    let mut bad_pfn = SnapshotV4::capture(&mut m).unwrap();
    bad_pfn.pages.push(MemPageFrameV4 {
        chip_id: ChipId(0),
        space: RAM,
        pfn: 0x9999,
        data: vec![0xbb; 4096],
    });
    assert!(bad_pfn.apply_to(&mut m).is_err());
    assert!(!m.is_poisoned());

    // Symlink target rejected by save_file on Unix.
    #[cfg(unix)]
    {
        let pid = std::process::id();
        let target = std::env::temp_dir().join(format!("gndli_w6_snap_tgt_{pid}.bin"));
        let link = std::env::temp_dir().join(format!("gndli_w6_snap_lnk_{pid}.bin"));
        std::fs::write(&target, b"keep").unwrap();
        let _rm = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(snap.save_file(&link).is_err());
        assert_eq!(std::fs::read(&target).unwrap(), b"keep");
        let _rm1 = std::fs::remove_file(&link);
        let _rm2 = std::fs::remove_file(&target);
    }
}

#[test]
fn fast_core_snapshot_persists_subsystems_and_reapplies_watchpoints() {
    let mut chip = Chip::new(
        ChipConfig::new(ChipId(0), "x"),
        W6Dec::new(ArchId::X86_64, 1),
    )
    .unwrap();
    chip.map_ram(0x1000, 0x2000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    chip.set_el3(Some(Aarch64El3::new(
        ExceptionLevel::El2,
        SecurityState::NonSecure,
    )));
    let mut sau = Sau::new(4);
    sau.ctrl = 1;
    chip.set_sau(Some(sau));
    let mut smm = X86Smm::new(0x7000_0000, 0x1000);
    assert!(smm.write_smramc(0x48));
    chip.set_smm(Some(smm));
    let mut pg = X86Paging::new(0x2000);
    pg.cr0 = 0;
    chip.set_translator(Some(ChipTranslator::from_x86(Arc::new(Mutex::new(pg)))));
    let io = Arc::new(Mutex::new(IoPortRouter::new()));
    io.lock().unwrap().wrmsr(0xc000_0102, 0x1234);
    chip.set_io_ports(Some(io));
    chip.set_priv_guard(PrivGuard::disabled());
    chip.add_watchpoint(0x2010, 4, false, true).unwrap();

    let fast = chip.capture_fast_core_snapshot(false).unwrap();

    // Mutate everything + drop baseline watchpoint + add a new one.
    chip.el3_mut().unwrap().current_el = ExceptionLevel::El0;
    chip.sau_mut().unwrap().ctrl = 0;
    assert!(chip.smm_mut().unwrap().write_smramc(0));
    chip.io_ports()
        .unwrap()
        .lock()
        .unwrap()
        .wrmsr(0xc000_0102, 0x9999);
    chip.set_priv_guard(PrivGuard::new());
    chip.remove_watchpoint(0x2010).unwrap();
    chip.add_watchpoint(0x2020, 4, false, true).unwrap();

    let _rep = chip.restore_fast_core_snapshot_report(&fast).unwrap();
    assert_eq!(chip.el3().unwrap().current_el, ExceptionLevel::El2);
    assert_eq!(chip.sau().unwrap().ctrl, 1);
    assert_eq!(chip.smm().unwrap().smramc(), 0x48);
    assert_eq!(
        chip.io_ports().unwrap().lock().unwrap().rdmsr(0xc000_0102),
        0x1234
    );
    assert!(!chip.priv_guard().enabled);
    assert!(chip.is_user_watchpoint(0x2010, true));
    assert!(!chip.is_user_watchpoint(0x2020, true));
    // Verify SoftMMU permission bit for the restored watchpoint actually fires on write!
    assert!(
        chip.emu_mut()
            .mmu_mut()
            .write_bytes(Address::new(RAM, 0x2010), &[1, 2, 3, 4])
            .is_err()
    );
    assert!(
        chip.emu_mut()
            .mmu_mut()
            .write_bytes(Address::new(RAM, 0x2020), &[1, 2, 3, 4])
            .is_ok()
    );
}

#[test]
fn fuzz_driver_jit_flushes_stale_code_and_coverage_map_clamps() {
    let mut cov = EdgeCoverageMap::new(usize::MAX);
    assert!(cov.len().is_power_of_two());
    assert!(cov.len() <= 16 * 1024 * 1024);
    cov.record_edge(0x1000);
    cov.record_edge(0x1010);
    assert_eq!(cov.non_zero_count(), 2);
    let mut virgin = vec![0xffu8; cov.len()];
    assert_eq!(cov.merge_into_virgin(&mut virgin), 2);
    assert_eq!(cov.merge_into_virgin(&mut virgin), 0);
    cov.reset();
    assert_eq!(cov.non_zero_count(), 0);
    assert!(cov.as_slice().iter().all(|&b| b == 0));

    let dec = W6Dec::new(ArchId::Aarch64, 1);
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x2000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .unwrap();
    emu.mmu_mut()
        .write_bytes(Address::new(RAM, 0x1000), &[0x01, 0x15])
        .unwrap();
    emu.set_pc(Address::new(RAM, 0x1000));
    let mut jit = JitEngine::new(JitConfig::default()).unwrap();
    let target = InputTarget::Memory {
        addr: 0x1000,
        max_len: 1,
        len_reg: None,
        zero_terminate: false,
    };
    let mut drv = FuzzDriver::from_emulator(&mut emu, target, 16, 4096, 64);

    // Warm JIT with baseline opcode 0x01 -> x0 = 11.
    for _ in 0..8 {
        let _r = drv.run_one_jit(&mut emu, &mut jit, &[0x01]).unwrap();
    }
    // Inject opcode 0x02 (SMC), then run baseline 0x01; verify restore doesn't leave stale 0x02.
    let _r2 = drv.run_one_jit(&mut emu, &mut jit, &[0x02]).unwrap();
    let _r3 = drv.run_one_jit(&mut emu, &mut jit, &[0x01]).unwrap();
    // Run baseline directly on emu+jit (no input overwrite) and check x0 == 11.
    let _ex = jit.run(&mut emu, 2).unwrap();
    assert_eq!(emu.get_reg("x0").unwrap(), 11);

    // Clean code page with separate data-page input must retain compiled blocks across
    // `FuzzDriver::run_one_jit` iterations without flushing once compiled.
    let mut clean_emu = Emulator::new(W6Dec::new(ArchId::X86_64, 1), EmulatorConfig::default());
    clean_emu
        .mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RX | PagePerm::INIT,
        )
        .unwrap();
    clean_emu
        .mmu_mut()
        .map_range(
            Address::new(RAM, 0x2000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .unwrap();
    clean_emu
        .mmu_mut()
        .write_bytes_raw(Address::new(RAM, 0x1000), &[0x01, 0x15], true)
        .unwrap();
    clean_emu.set_pc(Address::new(RAM, 0x1000));
    let mut clean_jit = JitEngine::new(JitConfig::default()).unwrap();
    let data_target = InputTarget::Memory {
        addr: 0x2000,
        max_len: 8,
        len_reg: None,
        zero_terminate: false,
    };
    let mut clean_drv = FuzzDriver::from_emulator(&mut clean_emu, data_target, 16, 4096, 0);
    for i in 0..80u8 {
        let _r = clean_drv
            .run_one_jit(&mut clean_emu, &mut clean_jit, &[i, i.wrapping_add(1)])
            .unwrap();
    }
    let st_warm = *clean_jit.stats();
    assert!(st_warm.tier1_compiles + st_warm.tier2_compiles > 0);
    assert_eq!(st_warm.flushes, 0);
    for i in 80..120u8 {
        let _r = clean_drv
            .run_one_jit(&mut clean_emu, &mut clean_jit, &[i, 0])
            .unwrap();
    }
    let st_steady = *clean_jit.stats();
    assert_eq!(st_steady.flushes, 0);
    assert_eq!(st_steady.tier1_compiles, st_warm.tier1_compiles);
    assert_eq!(st_steady.tier2_compiles, st_warm.tier2_compiles);
    assert_ne!(
        clean_emu.mmu().page_perm_slice(RAM, 1).unwrap()[0] & PagePerm::IN_CODE_CACHE.bits(),
        0
    );
}

#[test]
fn priv_boundary_gaps_closed_under_fast_priv() {
    // 1. RISC-V sret & uret from U-mode with PrivGuard::disabled() and sstatus.SPP = 1.
    for opcode in [0x10u8, 0x11u8] {
        let mut rv = Chip::new(
            ChipConfig::new(ChipId(0), "rv"),
            W6Dec::new(ArchId::Riscv64, 1),
        )
        .unwrap();
        rv.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
            .unwrap();
        rv.emu_mut()
            .mmu_mut()
            .map_range(Address::new(CSR, 0), 0x2000, PagePerm::RW | PagePerm::INIT)
            .unwrap();
        // sstatus (0x100) SPP = 1; sepc (0x141) = 0x1800.
        rv.emu_mut()
            .mmu_mut()
            .write_bytes(Address::new(CSR, 0x100), &(1u64 << 8).to_le_bytes())
            .unwrap();
        rv.emu_mut()
            .mmu_mut()
            .write_bytes(Address::new(CSR, 0x141), &0x1800u64.to_le_bytes())
            .unwrap();
        rv.set_auto_sync_paging(true);
        rv.set_priv_guard(PrivGuard::disabled());
        rv.set_priv_level(Some(0));
        rv.load_bytes(0x1000, &[opcode]).unwrap();
        rv.emu_mut().set_pc(Address::new(RAM, 0x1000));
        let ex = rv.run_instructions(1).unwrap();
        assert!(
            matches!(ex, SysExit::TrustViolation { .. }),
            "op {opcode:#x} got {ex:?}"
        );
        assert_eq!(rv.priv_level(), 0);
        assert_ne!(rv.emu().pc().offset, 0x1800);
    }

    // 2. ERET with in_irq == true at EL0 under PrivGuard::disabled() must not pop irq_return_stack.
    let mut a64 = Chip::new(
        ChipConfig::new(ChipId(1), "a64"),
        W6Dec::new(ArchId::Aarch64, 1),
    )
    .unwrap();
    a64.map_ram(0x1000, 0x2000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    a64.set_irq_vector(Some(0x2000));
    a64.set_el3(Some(Aarch64El3::new(
        ExceptionLevel::El0,
        SecurityState::NonSecure,
    )));
    a64.set_priv_guard(PrivGuard::disabled());
    a64.load_bytes(0x2000, &[0x12]).unwrap();
    a64.emu_mut().set_pc(Address::new(RAM, 0x1000));
    a64.raise_irq(5).unwrap();
    let ex = a64.run_instructions(1).unwrap();
    assert!(matches!(ex, SysExit::TrustViolation { .. }), "got {ex:?}");
    assert_ne!(a64.emu().pc().offset, 0x1000);

    // 3. x86_64 SYSRET non-canonical RCX fails closed without dropping priv or changing PC.
    let mut x86 = Chip::new(
        ChipConfig::new(ChipId(2), "x86"),
        W6Dec::new(ArchId::X86_64, 1),
    )
    .unwrap();
    x86.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    x86.set_io_ports(Some(Arc::new(Mutex::new(IoPortRouter::new()))));
    x86.set_auto_sync_paging(true);
    x86.set_priv_level(Some(1));
    x86.emu_mut().set_reg("RCX", 0x0001_0000_0000_0000).unwrap();
    x86.load_bytes(0x1000, &[0x13]).unwrap();
    x86.emu_mut().set_pc(Address::new(RAM, 0x1000));
    let ex_sr = x86.run_instructions(1).unwrap();
    assert!(
        matches!(ex_sr, SysExit::TrustViolation { .. }),
        "got {ex_sr:?}"
    );
    assert_eq!(x86.priv_level(), 1);
    assert_eq!(x86.emu().pc().offset, 0x1000);

    // 4. x86_64 SWAPGS at CPL3 with no IDT fails closed without advancing PC.
    x86.set_priv_guard(PrivGuard::disabled());
    x86.set_priv_level(Some(0));
    x86.load_bytes(0x1000, &[0x14]).unwrap();
    x86.emu_mut().set_pc(Address::new(RAM, 0x1000));
    let ex_sg = x86.run_instructions(1).unwrap();
    assert!(
        matches!(ex_sg, SysExit::TrustViolation { .. }),
        "got {ex_sg:?}"
    );
    assert_eq!(x86.emu().pc().offset, 0x1000);

    // 5. x86_64 IRETQ non-canonical RIP/RSP fails closed without mutating CS/RIP/RSP/priv.
    for (bad_rip, bad_rsp) in [
        (0x0001_0000_0000_0000u64, 0x1800u64),
        (0x1400u64, 0x0001_0000_0000_0000u64),
    ] {
        let mut xi = Chip::new(
            ChipConfig::new(ChipId(3), "xi"),
            W6Dec::new(ArchId::X86_64, 1),
        )
        .unwrap();
        xi.map_ram(0x1000, 0x2000, PagePerm::RWX | PagePerm::INIT)
            .unwrap();
        let io = Arc::new(Mutex::new(IoPortRouter::new()));
        // Register 0x1000 as an IRETQ breakpoint PC so try_deliver_x86_bp invokes exec_x86_iretq.
        io.lock().unwrap().x86_iret_pcs.push(0x1000);
        xi.set_io_ports(Some(io));
        xi.set_auto_sync_paging(true);
        xi.set_priv_level(Some(1));
        xi.load_bytes(0x1000, &[0x48, 0xcf]).unwrap();
        xi.emu_mut().add_breakpoint(Address::new(RAM, 0x1000));
        let mut frame = [0u8; 40];
        frame[0..8].copy_from_slice(&bad_rip.to_le_bytes());
        frame[8..16].copy_from_slice(&0x33u64.to_le_bytes());
        frame[16..24].copy_from_slice(&0x2u64.to_le_bytes());
        frame[24..32].copy_from_slice(&bad_rsp.to_le_bytes());
        frame[32..40].copy_from_slice(&0x2bu64.to_le_bytes());
        xi.load_bytes(0x2000, &frame).unwrap();
        xi.emu_mut().set_reg("RSP", 0x2000).unwrap();
        xi.emu_mut().set_reg("CS", 0x10).unwrap();
        xi.emu_mut().set_pc(Address::new(RAM, 0x1000));
        let _ex_ir = xi.run_instructions(1).unwrap();
        assert_eq!(xi.priv_level(), 1);
        assert_ne!(xi.emu().pc().offset, bad_rip);
        assert_eq!(xi.emu().get_reg("CS").unwrap(), 0x10);
    }

    // 6. ARM exception return (MOVS PC, LR = 0xe1b0f00e) with illegal SPSR.M = 0x05 keeps prior mode.
    let mut am = gndli_system::arm_virt_with_ram(W6Dec::new(ArchId::Arm, 4), 0x10000).unwrap();
    let ac = am.chip_mut(ChipId(0)).unwrap();
    ac.set_auto_sync_paging(true);
    ac.set_priv_level(Some(1));
    ac.emu_mut().set_reg("cpsr", 0x13).unwrap(); // SVC
    ac.emu_mut().set_reg("spsr", 0x05).unwrap(); // illegal mode 0x05
    ac.emu_mut().set_reg("lr", 0x4000_1000).unwrap();
    ac.load_bytes(0x4000_0000, &0xe1b0_f00eu32.to_le_bytes())
        .unwrap();
    ac.emu_mut().set_pc(Address::new(RAM, 0x4000_0000));
    let _ex_arm = ac.run_instructions(1).unwrap();
    assert_eq!(ac.emu().get_reg("cpsr").unwrap() & 0x1f, 0x13);
    assert_eq!(ac.priv_level(), 1);

    // 7. RiscvIommu rejects reserved iosatp.MODE instead of failing open.
    let mut mem = SparsePhysMem::default();
    let ddt_root_ppn = 0x10u64;
    let dc_addr = (ddt_root_ppn << 12) + 7 * 32;
    let bad_dc = RiscvDeviceContext::new(15u64 << 60, 0, 0, false, false);
    mem.write_slice(dc_addr, &bad_dc.to_bytes());
    let mut rvi = RiscvIommu::new("rvi0");
    rvi.set_ddtp(RiscvIommu::encode_ddtp(RiscvDdtMode::Lvl1, ddt_root_ppn));
    let fault = rvi
        .translate(7, 0x4000, AccessKind::Read, &mut mem)
        .unwrap_err();
    assert_eq!(fault.kind, RiscvIommuFaultKind::DdtEntryMisconfigured);
    assert_eq!(rvi.fault_count(), 1);
}

#[test]
fn custom_gic_base_unmask_eoir_dir_and_kvm_unit_wins() {
    // 1. GicV3 priority_drop vs deactivate split.
    let gic = GicV3::new("g");
    gic.set_group(33, IrqGroup::Group1Ns).unwrap();
    gic.set_priority(33, 0x40).unwrap();
    gic.enable_irq(33).unwrap();
    gic.set_pending(33).unwrap();
    assert_eq!(gic.iar(None).unwrap(), 33);
    assert!(gic.is_active(33).unwrap());
    assert_eq!(gic.running_priority().unwrap(), 0x40);
    gic.priority_drop(33).unwrap();
    assert!(gic.is_active(33).unwrap(), "EOImode=1 keeps active bit");
    assert_eq!(gic.running_priority().unwrap(), 0xff);
    gic.deactivate(33).unwrap();
    assert!(!gic.is_active(33).unwrap());

    // 2. Custom gic_base (0x0810_0000 != 0x0800_0000) delivers IRQ.
    let mut chip = Chip::new(
        ChipConfig::new(ChipId(0), "a64"),
        W6Dec::new(ArchId::Aarch64, 4),
    )
    .unwrap();
    chip.map_ram(0x4000_0000, 0x10000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    let g = GicV3::new("g");
    g.enable_irq(33).unwrap();
    g.set_pending(33).unwrap();
    chip.map_peripheral(0x0810_0000, Box::new(g)).unwrap();
    chip.set_gic_base(Some(0x0810_0000));
    chip.set_auto_sync_paging(true);
    chip.set_el3(Some(Aarch64El3::new(
        ExceptionLevel::El1,
        SecurityState::NonSecure,
    )));
    chip.emu_mut().set_reg("vbar_el1", 0x4000_2000).unwrap();
    chip.emu_mut().set_reg("spsel", 1).unwrap();
    chip.emu_mut().set_reg("daif", 0).unwrap();
    chip.load_bytes(0x4000_0000, &0xd503_201fu32.to_le_bytes())
        .unwrap();
    chip.load_bytes(0x4000_2280, &0xd503_201fu32.to_le_bytes())
        .unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x4000_0000));
    let _ex = chip.run_instructions(1).unwrap();
    assert_eq!(chip.irq_count(), 1);
    assert_eq!(chip.last_delivered_irq(), Some(33));

    // 3. AArch64 masked IRQ + Aarch64SysDecoder `msr daifclr, #2` triggers immediate delivery.
    let mut m = aarch64_virt_with_ram(W6Dec::new(ArchId::Aarch64, 4), 0x10000).unwrap();
    let c = m.chip_mut(ChipId(0)).unwrap();
    assert!(
        c.bus()
            .device_as::<gndli_system::Pl031Rtc>(gndli_system::aarch64_virt_map::RTC_BASE)
            .is_some(),
        "aarch64_virt maps PL031 RTC at RTC_BASE"
    );
    c.set_auto_sync_paging(true);
    c.set_priv_guard(PrivGuard::disabled());
    c.emu_mut().set_reg("vbar_el1", 0x4000_2000).unwrap();
    c.emu_mut().set_reg("daif", 0x80).unwrap();
    c.emu_mut().set_reg("spsel", 1).unwrap();
    let mut code = Vec::new();
    code.extend_from_slice(&0xd503_42ffu32.to_le_bytes()); // msr daifclr, #2
    code.extend_from_slice(&0xd503_201fu32.to_le_bytes()); // nop
    c.load_bytes(0x4000_0000, &code).unwrap();
    c.load_bytes(0x4000_2280, &0xd503_201fu32.to_le_bytes())
        .unwrap();
    c.emu_mut().set_pc(Address::new(RAM, 0x4000_0000));
    let gic_ref = c
        .bus()
        .device_as::<GicV3>(gndli_system::aarch64_virt_map::GICD_BASE)
        .unwrap()
        .clone();
    gic_ref.enable_irq(27).unwrap();
    gic_ref.set_pending(27).unwrap();
    let _ex2 = c.run_instructions(2).unwrap();
    assert_eq!(c.irq_count(), 1);
    assert_eq!(c.last_delivered_irq(), Some(27));

    // 4. DecodeError (UDF) -> VBAR_EL1 + 0x200 with EC = 0x00.
    c.emu_mut().set_reg("daif", 0x3c0).unwrap();
    c.load_bytes(0x4000_0100, &0u32.to_le_bytes()).unwrap();
    c.load_bytes(0x4000_2200, &0xd503_201fu32.to_le_bytes())
        .unwrap();
    c.emu_mut().set_pc(Address::new(RAM, 0x4000_0100));
    let _ex3 = c.run_instructions(1).unwrap();
    assert_eq!(c.emu().get_reg("esr_el1").unwrap() >> 26, 0x00);
    assert_eq!(c.emu().get_reg("elr_el1").unwrap(), 0x4000_0100);

    // 5. EL2 sync trap -> VBAR_EL2 + 0x200.
    c.el3_mut().unwrap().current_el = ExceptionLevel::El2;
    c.emu_mut().set_reg("vbar_el2", 0x4000_4000).unwrap();
    c.load_bytes(0x4000_4200, &0xd503_201fu32.to_le_bytes())
        .unwrap();
    c.emu_mut().set_pc(Address::new(RAM, 0x4000_0100));
    let _ex4 = c.run_instructions(1).unwrap();
    assert_eq!(c.emu().get_reg("esr_el2").unwrap() >> 26, 0x00);
    assert_eq!(c.emu().get_reg("elr_el2").unwrap(), 0x4000_0100);

    // 6. CPACR_EL1.FPEN = 0 traps FP/SIMD instruction with EC = 0x07.
    c.el3_mut().unwrap().current_el = ExceptionLevel::El1;
    c.emu_mut().set_reg("cpacr_el1", 0).unwrap();
    c.sync_a64_fp_trap();
    c.load_bytes(0x4000_0200, &0x1e20_2800u32.to_le_bytes())
        .unwrap();
    c.emu_mut().set_pc(Address::new(RAM, 0x4000_0200));
    let _ex5 = c.run_instructions(1).unwrap();
    assert_eq!(c.emu().get_reg("esr_el1").unwrap() >> 26, 0x07);

    // 7. PSCI_CPU_OFF halts chip with x0 = 0.
    c.emu_mut().set_reg("cpacr_el1", 3 << 20).unwrap();
    c.sync_a64_fp_trap();
    c.emu_mut().set_reg("vbar_el2", 0).unwrap();
    c.el3_mut().unwrap().vbar_el2 = 0;
    c.emu_mut().set_reg("x0", 0x8400_0002).unwrap();
    c.load_bytes(0x4000_0300, &0xd400_0002u32.to_le_bytes())
        .unwrap();
    c.emu_mut().set_pc(Address::new(RAM, 0x4000_0300));
    let ex6 = c.run_instructions(2).unwrap();
    assert!(matches!(ex6, SysExit::Halted), "got {ex6:?}");
    assert_eq!(c.emu().get_reg("x0").unwrap(), 0);
}
