//! Integration tests for Wave 4 `gndli-system` deliverables:
//! - Generic clean-room SoC peripherals (`ResetController`, `ClockGate`, `Nvram`, `IrqRouter`)
//! - Atomic `DartIommu::dma_read` / `dma_write`
//! - Per-core reset, introspection, page-table walk, and `VcpuCluster` helpers
//! - Single-core snapshot fuzzing (`CoreFuzzDriver`) inside a heterogeneous multi-chip `Machine`
//!   with dirty-page CoW restore (`FreezePeers` and `StepPeers`)
//! - ARMv7 `CPSID`/`CPSIE`, `MRS`/`MSR` banking, `RFE`/`SRS`, and CP15 privilege guards

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::env;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::PagePerm;
use gndli_sleigh::{
    CompiledIsa, ContextFieldDef, ContextState, DecodedInst, Decoder, IsaInfo, LanguageRegistry,
    PcodeInst, PcodeOp, RegisterDef, RegisterMap, SleighError, SpaceDef, UserOpId,
};
use gndli_system::bus::{BusError, Peripheral};
use gndli_system::error::SysExit;
use gndli_system::fuzz::{FuzzOutcome, InputTarget};
use gndli_system::iommu::{ContextDescriptor, SmmuV3, StreamTableEntry};
use gndli_system::iommu_ext::DartIommu;
use gndli_system::mmu::{
    ARM_SCTLR_M, Aarch64Vmsa, Armv7Mmu, ChipTranslator, Granule, SparsePhysMem,
};
use gndli_system::periph::{
    CLK_REG_DIV_BASE, CLK_REG_ENABLE_LO, ClockGate, IrqRouter, IrqSource, IrqTarget, Nvram,
    RST_REG_ASSERT_LO, RST_REG_CAUSE, RST_REG_PULSE_LO, ResetController, SharedSram,
    ipc_mailbox_pair,
};
use gndli_system::priv_guard::PrivGuard;
use gndli_system::smp::{VcpuCluster, VcpuState};
use gndli_system::soc::{
    CoreFuzzConfig, CoreFuzzDriver, CoreResetOptions, PeerStepPolicy, RegInit,
};
use gndli_system::time::ChipId;
use gndli_system::trust::{AccessKind, BusTxn, SecurityState};
use gndli_system::{
    Chip, ChipConfig, Machine, aarch64_virt_map, arm_virt_with_ram, riscv64_virt_map,
};

static COMPILE_GUARD: Mutex<()> = Mutex::new(());
static REGISTRY: OnceLock<Option<LanguageRegistry>> = OnceLock::new();
static A64_ISA: OnceLock<Option<Arc<CompiledIsa>>> = OnceLock::new();
static RV64_ISA: OnceLock<Option<Arc<CompiledIsa>>> = OnceLock::new();
static ARM_ISA: OnceLock<Option<Arc<CompiledIsa>>> = OnceLock::new();

fn load_isa(lang_id: &str, compiler_id: Option<&str>) -> Option<Arc<CompiledIsa>> {
    let reg = REGISTRY
        .get_or_init(|| {
            let dir = env::var_os("GONDELI_GHIDRA_SLA_DIR")
                .or_else(|| env::var_os("GONDELI_SLEIGH_DIR"))?;
            let path = PathBuf::from(dir);
            if !path.is_dir() {
                panic!("SLEIGH dir {} does not exist", path.display());
            }
            let mut r = LanguageRegistry::new();
            let count = r.scan_processors_dir(&path).expect("scan SLEIGH dir");
            assert!(count > 0);
            Some(r)
        })
        .as_ref()?;
    let _guard = COMPILE_GUARD.lock().expect("mutex");
    let isa = reg
        .load_language(lang_id, compiler_id)
        .unwrap_or_else(|e| panic!("failed to load {lang_id}: {e}"));
    Some(Arc::new(isa))
}

fn a64_isa() -> Option<Arc<CompiledIsa>> {
    A64_ISA
        .get_or_init(|| load_isa("AARCH64:LE:64:v8A", Some("default")))
        .clone()
}

fn rv64_isa() -> Option<Arc<CompiledIsa>> {
    RV64_ISA
        .get_or_init(|| load_isa("RISCV:LE:64:default", Some("gcc")))
        .clone()
}

fn arm_isa() -> Option<Arc<CompiledIsa>> {
    ARM_ISA
        .get_or_init(|| load_isa("ARM:LE:32:v7", Some("default")))
        .clone()
}

fn unhex(s: &str) -> Vec<u8> {
    let bytes: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u8::from_str_radix(core::str::from_utf8(c).expect("utf8"), 16).expect("hex"))
        .collect()
}

fn cpu_txn(addr: u64, size: u32, kind: AccessKind) -> BusTxn {
    BusTxn::cpu(ChipId(0), addr, size, kind, SecurityState::NonSecure, 1)
}

#[test]
fn soc_peripherals_roundtrip_and_locks() {
    // ResetController
    let mut rst = ResetController::new("rst0", 8);
    assert_eq!(rst.cause(), 1);
    rst.write(
        RST_REG_ASSERT_LO,
        &cpu_txn(RST_REG_ASSERT_LO, 4, AccessKind::Write),
        &0x0000_0105u32.to_le_bytes(),
    )
    .expect("assert");
    // Clamped to 8 domains -> bits 0 and 2 only.
    assert_eq!(rst.asserted_mask(), 0x5);
    assert!(rst.is_asserted(0) && !rst.is_asserted(1) && rst.is_asserted(2) && !rst.is_asserted(8));
    rst.write(
        RST_REG_PULSE_LO,
        &cpu_txn(RST_REG_PULSE_LO, 4, AccessKind::Write),
        &0x0000_000au32.to_le_bytes(),
    )
    .expect("pulse");
    assert_eq!(rst.take_pending_pulses(), vec![1, 3]);
    assert!(rst.take_pending_pulses().is_empty());
    rst.write(
        RST_REG_CAUSE,
        &cpu_txn(RST_REG_CAUSE, 4, AccessKind::Write),
        &1u32.to_le_bytes(),
    )
    .expect("w1c cause");
    assert_eq!(rst.cause(), 0);
    let snap = rst.snapshot().expect("snap");
    rst.reset().expect("reset");
    assert_eq!(rst.asserted_mask(), 0);
    assert_eq!(rst.cause(), 1);
    rst.restore(&snap).expect("restore");
    assert_eq!(rst.asserted_mask(), 0x5);
    assert_eq!(rst.reset_count(), 4);

    // ClockGate
    let mut clk = ClockGate::new("clk0", 4, 0b0011);
    assert!(clk.is_enabled(0) && clk.is_enabled(1) && !clk.is_enabled(2));
    clk.write(
        CLK_REG_ENABLE_LO,
        &cpu_txn(CLK_REG_ENABLE_LO, 4, AccessKind::Write),
        &0b1111_0100u32.to_le_bytes(),
    )
    .expect("clk enable");
    assert_eq!(clk.enabled_mask(), 0b0100);
    clk.write(
        CLK_REG_DIV_BASE + 8,
        &cpu_txn(CLK_REG_DIV_BASE + 8, 4, AccessKind::Write),
        &4u32.to_le_bytes(),
    )
    .expect("clk div");
    assert_eq!(clk.divider(2), 4);
    let csnap = clk.snapshot().expect("csnap");
    clk.reset().expect("creset");
    assert_eq!(clk.enabled_mask(), 0b0011);
    assert_eq!(clk.divider(2), 1);
    clk.restore(&csnap).expect("crestore");
    assert_eq!(clk.divider(2), 4);

    // Nvram (persists across reset, enforces write lock)
    let mut nv = Nvram::from_bytes("nv0", b"BOOTCFG!");
    nv.write(0, &cpu_txn(0, 4, AccessKind::Write), b"LIVE")
        .expect("nv write");
    nv.reset().expect("nv reset");
    assert_eq!(nv.as_bytes(), b"LIVECFG!");
    nv.set_write_locked(true);
    let err = nv.write(0, &cpu_txn(0, 4, AccessKind::Write), b"NOPE");
    assert!(matches!(err, Err(BusError::TrustViolation { .. })));
    nv.write_host(0, b"HOST").expect("host bypass");
    assert_eq!(nv.as_bytes(), b"HOSTCFG!");
    let nsnap = nv.snapshot().expect("nsnap");
    nv.write_host(0, b"XXXX").expect("host overwrite");
    nv.restore(&nsnap).expect("nrestore");
    assert_eq!(nv.as_bytes(), b"HOSTCFG!");

    // IrqRouter (multi-domain fan-out + mask + MMIO trigger)
    let mut ir = IrqRouter::new("irqr0");
    let src0 = IrqSource { domain: 1, irq: 7 };
    let src1 = IrqSource { domain: 2, irq: 3 };
    ir.add_route(
        src0,
        IrqTarget {
            chip: ChipId(0),
            irq: 40,
        },
    )
    .expect("r1");
    ir.add_route(
        src0,
        IrqTarget {
            chip: ChipId(1),
            irq: 12,
        },
    )
    .expect("r2");
    ir.add_route(
        src1,
        IrqTarget {
            chip: ChipId(1),
            irq: 13,
        },
    )
    .expect("r3");
    ir.set_masked(src1, true);
    ir.write(
        0x10,
        &cpu_txn(0x10, 4, AccessKind::Write),
        &((1u32 << 16) | 7).to_le_bytes(),
    )
    .expect("mmio trigger");
    ir.assert_irq(src1);
    let drained = ir.drain_targets();
    assert_eq!(
        drained,
        vec![
            IrqTarget {
                chip: ChipId(0),
                irq: 40
            },
            IrqTarget {
                chip: ChipId(1),
                irq: 12
            },
        ]
    );
    ir.set_masked(src1, false);
    assert_eq!(
        ir.drain_targets(),
        vec![IrqTarget {
            chip: ChipId(1),
            irq: 13
        }]
    );
    assert_eq!(ir.delivered_count(), 3);
}

#[test]
fn dart_iommu_atomic_dma_isolation() {
    let mut mem = SparsePhysMem::new();
    mem.write_slice(0x2_0ffe, &[0xaa, 0xaa]);
    mem.write_slice(0x2_1000, &[0xbb, 0xbb]);
    let mut dart = DartIommu::new("dart0", 12);
    dart.configure_stream(3, true, false, 0x1_0000);
    dart.map_page(3, 0x1_0000, 0x2_0000, true);
    dart.map_page(3, 0x1_1000, 0x2_1000, false); // read-only second page

    // Cross-page write touching read-only second page must fail atomically (no partial write).
    assert!(
        dart.dma_write(3, 0x1_0ffe, &mut mem, &[1, 2, 3, 4])
            .is_err()
    );
    assert_eq!(mem.get_u8(0x2_0ffe), 0xaa);
    assert_eq!(mem.get_u8(0x2_1000), 0xbb);

    // Unconfigured stream fails closed.
    let mut out = [0u8; 4];
    assert!(dart.dma_read(9, 0x1_0000, &mut mem, &mut out).is_err());

    // Valid write on writable page + cross-page read succeeds.
    dart.dma_write(3, 0x1_0ffe, &mut mem, &[0x11, 0x22])
        .expect("dma write");
    dart.dma_read(3, 0x1_0ffe, &mut mem, &mut out)
        .expect("dma read");
    assert_eq!(out, [0x11, 0x22, 0xbb, 0xbb]);

    // Overflow rejected.
    assert!(dart.dma_read(3, u64::MAX - 1, &mut mem, &mut out).is_err());
}

struct MockArmDecoder {
    isa: IsaInfo,
}

impl MockArmDecoder {
    fn new() -> Arc<Self> {
        let ram = AddressSpaceId(0);
        let cst = AddressSpaceId(1);
        let reg = AddressSpaceId(2);
        let names = [
            "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "sp",
            "lr", "pc", "cpsr", "spsr", "NG", "ZR", "CY", "OV", "Q", "TB", "cr0", "cr1", "cr2",
            "cr3", "r13_svc", "r14_svc", "spsr_svc",
        ];
        let regs: Vec<RegisterDef> = names
            .iter()
            .enumerate()
            .map(|(i, &name)| RegisterDef {
                name: name.into(),
                offset: (i as u64) * 4,
                size: 4,
            })
            .collect();
        let user_ops = vec![
            "disableIRQinterrupts".to_string(),
            "enableIRQinterrupts".to_string(),
            "disableFIQinterrupts".to_string(),
            "enableFIQinterrupts".to_string(),
            "coprocessor_moveto".to_string(),
            "coprocessor_movefromRt".to_string(),
        ];
        Arc::new(Self {
            isa: IsaInfo {
                language_id: "test:armv7".into(),
                arch: ArchId::Arm,
                endian: Endianness::Little,
                addr_bits: 32,
                spaces: vec![
                    SpaceDef {
                        id: ram,
                        name: "ram".into(),
                        kind: AddressSpaceKind::Ram,
                        addr_bytes: 4,
                        wordsize: 1,
                        big_endian: false,
                        is_default: true,
                    },
                    SpaceDef {
                        id: cst,
                        name: "const".into(),
                        kind: AddressSpaceKind::Constant,
                        addr_bytes: 4,
                        wordsize: 1,
                        big_endian: false,
                        is_default: false,
                    },
                    SpaceDef {
                        id: reg,
                        name: "register".into(),
                        kind: AddressSpaceKind::Register,
                        addr_bytes: 4,
                        wordsize: 1,
                        big_endian: false,
                        is_default: false,
                    },
                ],
                default_space: ram,
                const_space: cst,
                register_space: reg,
                unique_space: reg,
                registers: RegisterMap::new(reg, regs),
                context_fields: vec![ContextFieldDef {
                    name: "TMode".into(),
                    low_bit: 0,
                    high_bit: 0,
                    noflow: false,
                    default_value: 0,
                }],
                user_ops,
                program_counter: Some("pc".into()),
                stack_pointer: Some("sp".into()),
                default_context: ContextState::default(),
                noflow_mask: ContextState::default(),
                max_inst_len: 4,
                unique_base: 0,
                unique_mask: 0,
            },
        })
    }
}

impl Decoder for MockArmDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.isa
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0xa7; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let c = |v: u64| Varnode {
            space: self.isa.const_space,
            offset: v,
            size: 4,
        };
        let (mnem, ops) = match word {
            // Synthetic opcodes for CPSID/CPSIE userop verification.
            0x0000_0001 => (
                "cpsid",
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![c(0)],
                    target_space: None,
                    user_op: Some(UserOpId(0)),
                }],
            ),
            0x0000_0002 => (
                "cpsie",
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![c(1)],
                    target_space: None,
                    user_op: Some(UserOpId(1)),
                }],
            ),
            0x0000_0003 => (
                "cpsid",
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![c(2)],
                    target_space: None,
                    user_op: Some(UserOpId(2)),
                }],
            ),
            0x0000_0004 => (
                "cpsie",
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![c(3)],
                    target_space: None,
                    user_op: Some(UserOpId(3)),
                }],
            ),
            // MCR p15, 0, r0, c1, c0, 0 (SCTLR write)
            0x0000_0005 => {
                let r0 = self.isa.registers.varnode_by_name("r0").expect("r0");
                let cr1 = self.isa.registers.varnode_by_name("cr1").expect("cr1");
                let cr0 = self.isa.registers.varnode_by_name("cr0").expect("cr0");
                (
                    "mcr",
                    vec![PcodeInst {
                        op: PcodeOp::CallOther,
                        output: None,
                        inputs: vec![c(4), c(15), c(0), c(0), r0, cr1, cr0],
                        target_space: None,
                        user_op: Some(UserOpId(4)),
                    }],
                )
            }
            _ => ("nop", Vec::new()),
        };
        Ok(DecodedInst {
            addr,
            len: 4,
            mnemonic: mnem.into(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

#[test]
fn armv7_cps_and_cp15_privilege_guards_offline() {
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "arm0"), MockArmDecoder::new()).expect("c");
    chip.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .expect("ram");
    let mut prog = Vec::new();
    for op in [1u32, 3, 2, 4] {
        prog.extend_from_slice(&op.to_le_bytes());
    }
    chip.load_bytes(0x1000, &prog).expect("load");
    let sp = chip.default_space();
    chip.emu_mut().set_reg("cpsr", 0x13).expect("cpsr");
    chip.emu_mut().set_pc(Address::new(sp, 0x1000));
    chip.set_priv_level(Some(1));
    assert_eq!(chip.priv_level(), 1);

    // SVC mode: CPSID i -> sets bit 7; CPSID f -> sets bit 6; CPSIE i/f -> clears them.
    let _ex = chip.run_instructions(1).expect("step");
    assert_eq!(chip.emu().get_reg("cpsr").expect("cpsr"), 0x13 | (1 << 7));
    let _ex = chip.run_instructions(1).expect("step");
    assert_eq!(
        chip.emu().get_reg("cpsr").expect("cpsr"),
        0x13 | (1 << 7) | (1 << 6)
    );
    let _ex = chip.run_instructions(2).expect("step");
    assert_eq!(chip.emu().get_reg("cpsr").expect("cpsr"), 0x13);

    // USR mode with PrivGuard enabled -> TrustViolation on CPSID i.
    chip.set_priv_level(Some(0));
    chip.emu_mut().set_reg("cpsr", 0x10).expect("cpsr");
    chip.emu_mut().set_pc(Address::new(sp, 0x1000));
    let ex = chip.run_instructions(1).expect("step");
    assert!(matches!(ex, SysExit::TrustViolation { .. }), "{ex:?}");
    assert_eq!(chip.emu().get_reg("cpsr").expect("cpsr"), 0x10);

    // USR mode with PrivGuard disabled (defense-in-depth): CPSID i must NOT mutate CPSR.I!
    chip.set_priv_guard(PrivGuard::disabled());
    chip.emu_mut().set_pc(Address::new(sp, 0x1000));
    let _ex = chip.run_instructions(1).expect("step");
    assert_eq!(chip.emu().get_reg("cpsr").expect("cpsr"), 0x10);

    // USR mode with PrivGuard disabled: MCR p15 SCTLR write denied with TrustViolation.
    chip.load_bytes(0x1020, &5u32.to_le_bytes()).expect("load");
    chip.emu_mut().set_reg("r0", 1).expect("r0");
    chip.emu_mut().set_pc(Address::new(sp, 0x1020));
    let ex = chip.run_instructions(1).expect("step");
    assert!(matches!(ex, SysExit::TrustViolation { .. }), "{ex:?}");
}

#[test]
fn armv7_sys_decoder_mode_banking_and_rfe_srs() {
    let Some(isa) = arm_isa() else {
        return;
    };
    let mut m = arm_virt_with_ram(isa as _, 0x10_0000).expect("arm_virt");
    let base = 0x4000_0000u64;
    let chip = m.chip_mut(ChipId(0)).expect("chip");
    let sp = chip.default_space();
    chip.set_priv_guard(PrivGuard::disabled());
    chip.set_priv_level(Some(1));
    chip.emu_mut().set_reg("cpsr", 0x13).expect("cpsr");
    chip.emu_mut().set_reg("sp", 0x4002_0000).expect("sp");
    chip.emu_mut().set_reg("r1", 0xd2).expect("r1 irq");
    chip.emu_mut().set_reg("r2", 0x4003_0000).expect("r2");
    chip.emu_mut().set_reg("r3", 0xd3).expect("r3 svc");
    // ARM32:
    //   e121f001: msr cpsr_c, r1  (switch to IRQ)
    //   e1a0d002: mov sp, r2      (set sp_irq)
    //   e121f003: msr cpsr_c, r3  (switch back to SVC)
    //   e10f4000: mrs r4, cpsr    (read CPSR, T bit masked to 0)
    //   e121f001: msr cpsr_c, r1  (switch to IRQ -> verify sp_irq retained)
    //   e1a0500d: mov r5, sp
    //   e121f003: msr cpsr_c, r3
    let code = unhex("01f021e1 02d0a0e1 03f021e1 00400fe1 01f021e1 0d50a0e1 03f021e1");
    chip.load_bytes(base, &code).expect("load");
    chip.emu_mut().set_pc(Address::new(sp, base));
    let _ex = chip.run_instructions(7).expect("run");
    assert_eq!(chip.emu().get_reg("sp").expect("sp_svc"), 0x4002_0000);
    assert_eq!(chip.emu().get_reg("r5").expect("sp_irq"), 0x4003_0000);
    assert_eq!(chip.emu().get_reg("r4").expect("mrs cpsr") & 0xff, 0xd3);

    // USR mode: MSR CPSR_c with PrivGuard disabled must NOT escalate to SVC!
    chip.set_priv_level(Some(0));
    chip.emu_mut().set_reg("cpsr", 0x10).expect("cpsr");
    chip.load_bytes(base + 0x40, &unhex("03f021e1"))
        .expect("load");
    chip.emu_mut().set_pc(Address::new(sp, base + 0x40));
    let _ex = chip.run_instructions(1).expect("run");
    assert_eq!(chip.priv_level(), 0);
    assert_eq!(chip.emu().get_reg("cpsr").expect("cpsr") & 0x1f, 0x10);

    // Thumb-2 `ands.w r6, r6, r3, asr #32` (ea16 0623) must update CY = bit 31 of r3
    // (regression for Ghidra 12.2 `ARMTHUMBinstructions.sinc` omitting `CY = shift_carry`).
    chip.set_priv_level(Some(1));
    chip.emu_mut().set_reg("r3", 0).expect("r3");
    chip.emu_mut().set_reg("r4", 0xdead_beef).expect("r4");
    chip.emu_mut().set_reg("r6", 0x1234_5678).expect("r6");
    chip.emu_mut().set_reg("CY", 1).expect("CY");
    // ea16 0623 = ands.w r6, r6, r3, asr #32; bf38 = it cc; 4626 = movcc r6, r4
    chip.load_bytes(base + 0x80, &unhex("16ea2306 38bf 2646"))
        .expect("load thumb");
    let tmode = chip
        .emu()
        .isa_info()
        .context_field("TMode")
        .expect("TMode")
        .clone();
    let tctx = chip
        .emu()
        .context()
        .with_field(&tmode, 1)
        .expect("set TMode");
    chip.emu_mut().set_context(tctx);
    chip.emu_mut().set_pc(Address::new(sp, base + 0x80));
    let _ex = chip.run_instructions(3).expect("run thumb");
    assert_eq!(chip.emu().get_reg("CY").expect("CY"), 0);
    assert_eq!(chip.emu().get_reg("r6").expect("r6"), 0xdead_beef);

    // Thumb-2 `csdb` (`f3af 8014` -> `aff3 1480`) decodes cleanly as a 4-byte architectural NOP.
    chip.load_bytes(base + 0x90, &unhex("aff31480"))
        .expect("load csdb");
    chip.emu_mut().set_pc(Address::new(sp, base + 0x90));
    let _ex = chip.run_instructions(1).expect("run csdb");
    assert_eq!(chip.emu().pc().offset, base + 0x94);

    // MINOR-1: ARM32 `stmia r0, {r8}^` (e8400100) from FIQ mode stores banked USR r8, not FIQ r8.
    let actx = chip
        .emu()
        .context()
        .with_field(&tmode, 0)
        .expect("clear TMode");
    chip.emu_mut().set_context(actx);
    chip.set_priv_level(Some(1));
    chip.emu_mut().set_reg("cpsr", 0x13).expect("svc");
    chip.emu_mut().set_reg("r8", 0x1122_3344).expect("usr r8");
    chip.emu_mut().set_reg("r1", 0xd1).expect("fiq");
    chip.emu_mut()
        .set_reg("r0", u128::from(base + 0x200))
        .expect("dst");
    chip.emu_mut().set_reg("r3", 0xd3).expect("svc");
    chip.load_bytes(base + 0xa0, &unhex("01f021e1 000140e8 03f021e1"))
        .expect("load fiq stm");
    chip.emu_mut().set_pc(Address::new(sp, base + 0xa0));
    let _ex = chip.run_instructions(3).expect("run fiq stm");
    let mut stored = [0u8; 4];
    chip.read_ram(base + 0x200, &mut stored).expect("rd");
    assert_eq!(u32::from_le_bytes(stored), 0x1122_3344);
}

#[test]
fn heterogeneous_soc_reset_introspect_iommu_and_core_fuzz() {
    let (Some(a64), Some(rv64)) = (a64_isa(), rv64_isa()) else {
        return;
    };
    let mut machine = Machine::new();
    let sram = SharedSram::new("soc-sram", 0x1000);
    sram.write_at(0, b"SHARED_OK").expect("seed sram");
    let (mbox_a, mbox_b) = ipc_mailbox_pair("ap-coproc", 8, Some(40), Some(10));

    // Chip 0: AArch64 AP core with paging table, SharedSram, ResetController, ClockGate, Nvram, IrqRouter.
    let mut ap = Chip::new(ChipConfig::new(ChipId(0), "ap0"), a64 as _).expect("ap");
    ap.map_ram(
        aarch64_virt_map::RAM_BASE,
        0x40_0000,
        PagePerm::RWX | PagePerm::INIT,
    )
    .expect("ap ram");
    ap.map_peripheral(0x5000_0000, Box::new(sram.share()))
        .expect("sram a");
    ap.map_peripheral(0x5001_0000, Box::new(mbox_a))
        .expect("mbox a");
    ap.map_peripheral(0x5002_0000, Box::new(ResetController::new("rst", 16)))
        .expect("rst");
    ap.map_peripheral(0x5003_0000, Box::new(ClockGate::new("clk", 16, 0x3)))
        .expect("clk");
    ap.map_peripheral(0x5004_0000, Box::new(Nvram::from_bytes("nv", b"PERSIST!")))
        .expect("nv");
    let mut router = IrqRouter::new("soc-irqr");
    router
        .add_route(
            IrqSource { domain: 0, irq: 1 },
            IrqTarget {
                chip: ChipId(1),
                irq: 11,
            },
        )
        .expect("route");
    ap.map_peripheral(0x5005_0000, Box::new(router))
        .expect("irqr");
    ap.map_peripheral(0x5006_0000, Box::new(DartIommu::new("ap-dart", 12)))
        .expect("dart");

    // Simple AArch64 crackme at RAM_BASE + 0x1000:
    //   0: movz x1, #0x4000, lsl #16   ; buf = 0x4000_0000 (actually RAM_BASE = 0x4000_0000)
    //   4: ldrb w0, [x1]
    //   8: cmp w0, #0x47 ('G')
    //   c: b.ne #0x1c
    //  10: ldrb w2, [x1, #1]
    //  14: cmp w2, #0x4f ('O')
    //  18: b.ne #0x10
    //  1c: movz x3, #0xdead
    //  20: str w3, [xzr]               ; crash on "GO"
    //  24: str w0, [x1, #0x100]        ; dirty a page for CoW restore check
    //  28: brk #0
    let crackme = unhex(
        "0100a8d2 20004039 1f1c0171 c1000054 22044039 5f3c0171 61000054 a3d59bd2 e30300b9 20000139 000020d4",
    );
    let code_pc = aarch64_virt_map::RAM_BASE + 0x1000;
    let sp0 = ap.default_space();
    ap.load_bytes(code_pc, &crackme).expect("load crackme");
    ap.emu_mut().set_pc(Address::new(sp0, code_pc));
    ap.emu_mut().set_reg("x19", 0x1234).expect("x19");
    ap.set_priv_level(Some(1));

    // Chip 1: RISC-V coprocessor (distinct ISA, own RAM + shared peripherals).
    let mut cp = Chip::new(ChipConfig::new(ChipId(1), "coproc0"), rv64 as _).expect("cp");
    cp.map_ram(
        riscv64_virt_map::RAM_BASE,
        0x10_0000,
        PagePerm::RWX | PagePerm::INIT,
    )
    .expect("cp ram");
    cp.map_peripheral(0x5000_0000, Box::new(sram.share()))
        .expect("sram b");
    cp.map_peripheral(0x5001_0000, Box::new(mbox_b))
        .expect("mbox b");
    let sp1 = cp.default_space();
    // RISC-V: addi a0, a0, 1; j -4 (00150513 fdfff06f? use ebreak after 1 addi: 00150513 00100073)
    cp.load_bytes(riscv64_virt_map::RAM_BASE, &unhex("13051500 73001000"))
        .expect("cp code");
    cp.emu_mut()
        .set_pc(Address::new(sp1, riscv64_virt_map::RAM_BASE));
    cp.emu_mut().set_reg("a0", 41).expect("a0");

    machine.add_chip(ap).expect("add ap");
    machine.add_chip(cp).expect("add cp");

    // SMMU isolation on AP RAM.
    let mut smmu = SmmuV3::new("soc-smmu", 15);
    let mut vmsa = Aarch64Vmsa::new();
    let l0 = aarch64_virt_map::RAM_BASE + 0x10_0000;
    vmsa.configure_stage1(l0, 16, Granule::Kb4);
    {
        let ap_ref = machine.chip_mut(ChipId(0)).expect("ap");
        ap_ref
            .load_phys(l0, &((l0 + 0x1000) | 0b11).to_le_bytes())
            .expect("l0");
        ap_ref
            .load_phys(l0 + 0x1000, &((l0 + 0x2000) | 0b11).to_le_bytes())
            .expect("l1");
        ap_ref
            .load_phys(l0 + 0x2000, &((l0 + 0x3000) | 0b11).to_le_bytes())
            .expect("l2");
        let target_pa = aarch64_virt_map::RAM_BASE + 0x20_0000;
        ap_ref
            .load_phys(
                l0 + 0x3000,
                &(target_pa | 0b11 | (1 << 10) | (0b01 << 6)).to_le_bytes(),
            )
            .expect("l3");
    }
    smmu.configure_stream(
        1,
        StreamTableEntry::from_cd(ContextDescriptor {
            asid: 1,
            ttbr0: l0,
            t0sz: 16,
            granule: Granule::Kb4,
            valid: true,
        }),
    )
    .expect("ste");
    machine.add_smmu("soc-smmu", smmu);
    assert!(
        machine
            .send_dma_write(
                "soc-smmu",
                ChipId(0),
                1,
                0x0,
                SecurityState::NonSecure,
                b"DMA!",
            )
            .is_ok()
    );
    // Unmapped stream rejected.
    assert!(
        machine
            .send_dma_write(
                "soc-smmu",
                ChipId(0),
                2,
                0x0,
                SecurityState::NonSecure,
                b"BAD!",
            )
            .is_err()
    );

    // Multi-domain IRQ routing from AP's IrqRouter to coproc0.
    machine
        .chip_mut(ChipId(0))
        .expect("ap")
        .bus_mut()
        .device_as_mut::<IrqRouter>(0x5005_0000)
        .expect("irqr")
        .assert_irq(IrqSource { domain: 0, irq: 1 });
    assert_eq!(
        machine
            .drain_irq_router(ChipId(0), 0x5005_0000)
            .expect("dr"),
        1
    );

    // Introspect & step coproc0; verify AP reset leaves coproc0, SharedSram, and Nvram intact.
    let _cp_ex = machine.step_chip(ChipId(1), 10).expect("step cp");
    let cp_info = machine
        .introspect_chip(ChipId(1), &["a0"])
        .expect("introspect cp");
    assert_eq!(cp_info.registers.get("a0").copied(), Some(42));

    let ap_snap = machine
        .chip_mut(ChipId(0))
        .expect("ap")
        .snapshot()
        .expect("s");
    machine
        .reset_chip(
            ChipId(0),
            &CoreResetOptions {
                entry_pc: Some(code_pc),
                clear_registers: true,
                reset_peripherals: false,
                flush_jit: true,
                reset_security: None,
                reset_priv_level: Some(Some(1)),
                init_regs: vec![RegInit {
                    name: "x20".to_string(),
                    value: 0xbeef,
                }],
            },
        )
        .expect("reset ap");
    let ap_info = machine
        .introspect_chip(ChipId(0), &["x19", "x20"])
        .expect("introspect ap");
    assert_eq!(ap_info.registers.get("x19").copied(), Some(0));
    assert_eq!(ap_info.registers.get("x20").copied(), Some(0xbeef));
    assert_eq!(ap_info.pc, code_pc);
    assert_eq!(ap_info.icount, 0);
    assert_eq!(sram.read_all().expect("sram")[..9], *b"SHARED_OK");
    // Peer coproc0 untouched by AP reset.
    assert_eq!(
        machine
            .chip(ChipId(1))
            .expect("cp")
            .emu()
            .get_reg("a0")
            .expect("a0"),
        42
    );

    // Single-core page-table walk helper (identity when disabled, translated when enabled).
    let walk = machine
        .chip_mut(ChipId(0))
        .expect("ap")
        .walk_page_table(code_pc, AccessKind::Exec)
        .expect("walk");
    assert_eq!(walk.paddr, code_pc);
    let mut pt_chip =
        Chip::new(ChipConfig::new(ChipId(11), "arm-pt"), MockArmDecoder::new()).expect("arm-pt");
    pt_chip
        .map_ram(0x1_0000, 0x20_0000, PagePerm::RWX | PagePerm::INIT)
        .expect("pt ram");
    // 1 MiB ARMv7 section: VA 0xc000_0000 -> PA 0x4000_0000, domain 0, AP=01 (priv RW), section (0b10).
    let l1_base = 0x1_0000u64;
    let l1_entry: u32 = 0x4000_0000 | (0b01 << 10) | 0b10;
    pt_chip
        .load_phys(l1_base + (0xc00 * 4), &l1_entry.to_le_bytes())
        .expect("l1");
    let mut mmu_raw = Armv7Mmu::new();
    mmu_raw.sctlr = ARM_SCTLR_M;
    mmu_raw.ttbr0 = l1_base as u32;
    mmu_raw.dacr = 0b01; // domain 0 = client
    let arm_mmu = Arc::new(Mutex::new(mmu_raw));
    pt_chip.set_translator(Some(ChipTranslator::from_armv7(arm_mmu)));
    pt_chip.sync_translator().expect("sync");
    let walked = pt_chip
        .walk_page_table(0xc000_1234, AccessKind::Read)
        .expect("arm walk");
    assert_eq!(walked.paddr, 0x4000_1234);

    // Single-chip snapshot restore.
    machine
        .reset_chip_from_snapshot(ChipId(0), &ap_snap)
        .expect("restore ap");
    assert_eq!(
        machine
            .chip(ChipId(0))
            .expect("ap")
            .emu()
            .get_reg("x19")
            .expect("x19"),
        0x1234
    );

    // Single-core snapshot fuzzing (FreezePeers) with SharedSram tracking.
    let cfg = CoreFuzzConfig {
        chip_id: ChipId(0),
        target: InputTarget::Memory {
            addr: aarch64_virt_map::RAM_BASE,
            max_len: 16,
            len_reg: None,
            zero_terminate: false,
        },
        max_insns: 100,
        peer_policy: PeerStepPolicy::FreezePeers,
        restore_peripherals: false,
        restore_peer_chips: false,
        map_size: 4096,
        cmplog_capacity: 64,
        collect_coverage: true,
    };
    let mut fuzzer = CoreFuzzDriver::from_machine(&mut machine, cfg).expect("fuzzer");
    fuzzer.track_shared_sram(sram.share()).expect("track sram");

    let r1 = fuzzer.run_one(&mut machine, b"XX").expect("r1");
    let r2 = fuzzer.run_one(&mut machine, b"GX").expect("r2");
    let r3 = fuzzer.run_one(&mut machine, b"GO").expect("r3");
    assert!(matches!(r1.outcome, FuzzOutcome::Halted));
    assert!(matches!(r2.outcome, FuzzOutcome::Halted));
    assert!(matches!(r3.outcome, FuzzOutcome::Crash { .. }));
    assert!(r2.new_edges > 0 || r3.new_edges > 0);
    assert_eq!(fuzzer.stats().executions, 3);
    assert_eq!(fuzzer.stats().crashes, 1);

    // Measure median CoW restore latency (must be < 100 us in release, and functional in debug).
    let mut times = Vec::with_capacity(200);
    let t_fuzz = std::time::Instant::now();
    for i in 0..200u8 {
        let res = fuzzer.run_one(&mut machine, &[i, b'A']).expect("iter");
        times.push(res.restore_ns);
    }
    let elapsed_s = t_fuzz.elapsed().as_secs_f64();
    times.sort_unstable();
    let median_ns = times[times.len() / 2];
    let execs_per_sec = if elapsed_s > 0.0 {
        200.0 / elapsed_s
    } else {
        0.0
    };
    println!("soc_core_fuzz: median_restore_ns={median_ns} execs_per_sec={execs_per_sec:.1}");
    #[cfg(not(debug_assertions))]
    assert!(
        median_ns < 100_000,
        "expected sub-100us CoW restore, got {median_ns} ns"
    );
    #[cfg(debug_assertions)]
    assert!(
        median_ns < 5_000_000,
        "unexpectedly slow debug restore: {median_ns} ns"
    );
    // Peer coproc0 remained frozen during FreezePeers fuzzing.
    assert_eq!(
        machine.chip(ChipId(1)).expect("cp").emu().icount(),
        cp_info.icount
    );

    // Also verify StepPeers policy advances and restores peer chip cleanly.
    let step_cfg = CoreFuzzConfig {
        chip_id: ChipId(0),
        target: InputTarget::Memory {
            addr: aarch64_virt_map::RAM_BASE,
            max_len: 16,
            len_reg: None,
            zero_terminate: false,
        },
        max_insns: 50,
        peer_policy: PeerStepPolicy::StepPeers { quantum_insns: 10 },
        restore_peripherals: false,
        restore_peer_chips: true,
        map_size: 4096,
        cmplog_capacity: 0,
        collect_coverage: false,
    };
    let mut step_fuzzer = CoreFuzzDriver::from_machine(&mut machine, step_cfg).expect("sf");
    let _sr = step_fuzzer.run_one(&mut machine, b"ZZ").expect("sr");
    assert_eq!(
        machine.chip(ChipId(1)).expect("cp").emu().icount(),
        cp_info.icount
    );

    // Corrupt snapshot rejection on SoC peripherals preserves existing state atomically.
    let mut rst_chk = ResetController::new("rst-chk", 4);
    rst_chk.pulse_domain(1);
    assert!(rst_chk.restore(&[0xffu8; 3]).is_err());
    assert_eq!(rst_chk.reset_count(), 1);
    let mut nv_chk = Nvram::from_bytes("nv-chk", b"ABCD");
    let wrong_sz = Nvram::from_bytes("nv-chk", b"AB").snapshot().expect("ws");
    assert!(nv_chk.restore(&wrong_sz).is_err());
    assert_eq!(nv_chk.as_bytes(), b"ABCD");
    let mut clk_chk = ClockGate::new("clk-chk", 2, 0x3);
    assert!(clk_chk.restore(&[0u8; 2]).is_err());
    assert_eq!(clk_chk.enabled_mask(), 0x3);
    let mut ir_chk = IrqRouter::new("ir-chk");
    ir_chk.assert_irq(IrqSource { domain: 1, irq: 2 });
    assert!(ir_chk.restore(&[0xaa; 5]).is_err());
    assert_eq!(ir_chk.drain_targets().len(), 0);

    // VcpuCluster reset/introspect helper sanity.
    let mut cluster = VcpuCluster::new(16);
    let mut c0 = Chip::new(ChipConfig::new(ChipId(10), "v0"), MockArmDecoder::new()).expect("c0");
    c0.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .expect("r");
    c0.emu_mut().set_reg("r0", 77).expect("r0");
    cluster
        .add_vcpu(0, 0, c0, VcpuState::Running)
        .expect("add v0");
    cluster
        .reset_vcpu(
            0,
            &CoreResetOptions {
                entry_pc: Some(0x1004),
                ..CoreResetOptions::default()
            },
            VcpuState::Running,
        )
        .expect("reset v0");
    let vi = cluster.introspect_vcpu(0, &["r0"]).expect("vi");
    assert_eq!(vi.pc, 0x1004);
    assert_eq!(vi.registers.get("r0").copied(), Some(0));
}
