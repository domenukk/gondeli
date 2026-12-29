//! Regression tests for Wave 4 adversarial audit findings (`#643`):
//! - `CoreFuzzDriver::run_one` under `PeerStepPolicy::StepPeers` terminates when target is in `WFI`
//! - `Chip::restore_fast_core_snapshot` dirty-log epoch fallback, cross-chip rejection,
//!   SMC flush, and `ignore_bp_once` clearing
//! - `Chip::reset_core` disables active translator & `paging_enabled`
//! - `IrqRouter` bounded empty-key rejection, `Nvram` 32-bit offset overflow check, and
//!   SoC peripheral `restore()` identity preservation
//! - ARMv7 `setUserMode` / `setSupervisorMode` fallback `priv_level` updates

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::PagePerm;
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};
use gndli_system::bus::{BusError, Peripheral};
use gndli_system::error::SysExit;
use gndli_system::fuzz::{FuzzOutcome, InputTarget};
use gndli_system::mmu::{ARM_SCTLR_M, Armv7Mmu, ChipTranslator};
use gndli_system::periph::{ClockGate, IrqRouter, IrqSource, IrqTarget, Nvram, ResetController};
use gndli_system::priv_guard::PrivGuard;
use gndli_system::soc::{CoreFuzzConfig, CoreFuzzDriver, CoreResetOptions, PeerStepPolicy};
use gndli_system::time::ChipId;
use gndli_system::trust::{AccessKind, BusTxn, SecurityState};
use gndli_system::{Chip, ChipConfig, Machine};

struct TinyArmDec(IsaInfo);

impl TinyArmDec {
    fn new() -> Arc<Self> {
        let ram = AddressSpaceId(0);
        let cst = AddressSpaceId(1);
        let reg = AddressSpaceId(2);
        let names = [
            "r0", "sp", "lr", "pc", "cpsr", "spsr", "NG", "ZR", "CY", "OV", "Q", "TB",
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
        Arc::new(Self(IsaInfo {
            language_id: "test:tiny-arm".into(),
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
            context_fields: Vec::new(),
            user_ops: vec![
                "WaitForInterrupt".to_string(),
                "setUserMode".to_string(),
                "setSupervisorMode".to_string(),
            ],
            program_counter: Some("pc".into()),
            stack_pointer: Some("sp".into()),
            default_context: ContextState::default(),
            noflow_mask: ContextState::default(),
            max_inst_len: 4,
            unique_base: 0,
            unique_mask: 0,
        }))
    }
}

impl Decoder for TinyArmDec {
    fn isa_info(&self) -> &IsaInfo {
        &self.0
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x64; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let c = |v: u64| Varnode {
            space: self.0.const_space,
            offset: v,
            size: 4,
        };
        let r0 = self.0.registers.varnode_by_name("r0").expect("r0");
        let (mnem, ops) = match word {
            1 => (
                "wfi",
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![c(0)],
                    target_space: None,
                    user_op: Some(UserOpId(0)),
                }],
            ),
            2 => (
                "cps",
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![c(1)],
                    target_space: None,
                    user_op: Some(UserOpId(1)),
                }],
            ),
            3 => (
                "cps",
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![c(2)],
                    target_space: None,
                    user_op: Some(UserOpId(2)),
                }],
            ),
            // mov r0, #0x42 vs #0x99 for SMC decode-cache regression.
            4 => (
                "mov",
                vec![PcodeInst {
                    op: PcodeOp::Copy,
                    output: Some(r0),
                    inputs: vec![c(0x42)],
                    target_space: None,
                    user_op: None,
                }],
            ),
            5 => (
                "mov",
                vec![PcodeInst {
                    op: PcodeOp::Copy,
                    output: Some(r0),
                    inputs: vec![c(0x99)],
                    target_space: None,
                    user_op: None,
                }],
            ),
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
fn step_peers_wfi_terminates_and_fast_snap_epoch_and_smc() {
    let mut m = Machine::new();
    let mut c0 = Chip::new(ChipConfig::new(ChipId(0), "wfi0"), TinyArmDec::new()).expect("c0");
    let mut c1 = Chip::new(ChipConfig::new(ChipId(1), "peer"), TinyArmDec::new()).expect("c1");
    let sp0 = c0.default_space();
    let sp1 = c1.default_space();
    c0.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .expect("r0");
    c1.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .expect("r1");
    c0.load_bytes(0x1000, &1u32.to_le_bytes()).expect("wfi");
    c0.emu_mut().set_pc(Address::new(sp0, 0x1000));
    c1.emu_mut().set_pc(Address::new(sp1, 0x1000));
    m.add_chip(c0).expect("add0");
    m.add_chip(c1).expect("add1");

    // MAJOR-1: StepPeers terminates with Timeout when target sits in WFI.
    let mut drv = CoreFuzzDriver::from_machine(
        &mut m,
        CoreFuzzConfig {
            chip_id: ChipId(0),
            target: InputTarget::Memory {
                addr: 0x1100,
                max_len: 8,
                len_reg: None,
                zero_terminate: false,
            },
            max_insns: 20,
            peer_policy: PeerStepPolicy::StepPeers { quantum_insns: 5 },
            restore_peripherals: false,
            restore_peer_chips: true,
            map_size: 256,
            cmplog_capacity: 0,
            collect_coverage: false,
        },
    )
    .expect("drv");
    let res = drv.run_one(&mut m, b"hi").expect("run_one");
    assert!(matches!(res.outcome, FuzzOutcome::Timeout), "{res:?}");

    // MAJOR-2: epoch mismatch falls back cleanly (s1 vs s2 and full restore), rejects cross-chip,
    // invalidates decode cache/JIT after SMC, and clears ignore_bp_once.
    let chip0 = m.chip_mut(ChipId(0)).expect("c0");
    chip0.load_bytes(0x1200, b"AAA1").expect("w");
    let s1 = chip0.capture_fast_core_snapshot(false).expect("s1");
    chip0.load_bytes(0x1200, b"BBB2").expect("w");
    let s2 = chip0.capture_fast_core_snapshot(false).expect("s2");
    chip0.load_bytes(0x1200, b"CCC3").expect("w");
    let _p = chip0.restore_fast_core_snapshot(&s1).expect("rs1");
    let mut buf = [0u8; 4];
    chip0.read_ram(0x1200, &mut buf).expect("rd");
    assert_eq!(&buf, b"AAA1");
    let full = chip0.snapshot().expect("full");
    chip0.load_bytes(0x1200, b"DDD4").expect("w");
    let _p = chip0.restore_fast_core_snapshot(&s2).expect("rs2");
    chip0.read_ram(0x1200, &mut buf).expect("rd");
    assert_eq!(&buf, b"BBB2");
    chip0.restore(&full).expect("full restore");
    let _p = chip0
        .restore_fast_core_snapshot(&s2)
        .expect("rs2 after full");
    chip0.read_ram(0x1200, &mut buf).expect("rd");
    assert_eq!(&buf, b"BBB2");

    // SMC on cached code page followed by fast restore executes original instruction.
    chip0
        .load_bytes(0x1020, &4u32.to_le_bytes())
        .expect("mov42");
    let s_smc = chip0.capture_fast_core_snapshot(false).expect("ssmc");
    chip0.emu_mut().set_pc(Address::new(sp0, 0x1020));
    let _ex = chip0.run_instructions(1).expect("exec42");
    assert_eq!(chip0.emu().get_reg("r0").expect("r0"), 0x42);
    chip0
        .load_bytes(0x1020, &5u32.to_le_bytes())
        .expect("mov99");
    let _p = chip0.restore_fast_core_snapshot(&s_smc).expect("rsmc");
    chip0.emu_mut().set_pc(Address::new(sp0, 0x1020));
    let _ex = chip0.run_instructions(1).expect("exec42_again");
    assert_eq!(chip0.emu().get_reg("r0").expect("r0"), 0x42);

    // Breakpoint at entry fires again after fast restore (ignore_bp_once cleared).
    chip0.emu_mut().set_pc(Address::new(sp0, 0x1010));
    chip0.emu_mut().add_breakpoint(Address::new(sp0, 0x1010));
    let sbp = chip0.capture_fast_core_snapshot(false).expect("sbp");
    assert!(matches!(
        chip0.run_instructions(1).expect("bp1"),
        SysExit::Breakpoint { .. }
    ));
    let _p = chip0.restore_fast_core_snapshot(&sbp).expect("rsbp");
    assert!(matches!(
        chip0.run_instructions(1).expect("bp2"),
        SysExit::Breakpoint { .. }
    ));
    assert!(
        m.chip_mut(ChipId(1))
            .expect("c1")
            .restore_fast_core_snapshot(&s1)
            .is_err()
    );
}

#[test]
fn reset_core_paging_soc_bounds_and_arm_set_mode_fallback() {
    // MAJOR-3: reset_core disables active translator & paging_enabled.
    let mut chip = Chip::new(ChipConfig::new(ChipId(2), "pt"), TinyArmDec::new()).expect("pc");
    let sp = chip.default_space();
    chip.map_ram(0x1_0000, 0x1_0000, PagePerm::RWX | PagePerm::INIT)
        .expect("ram");
    let mut ammu = Armv7Mmu::new();
    ammu.sctlr = ARM_SCTLR_M;
    chip.set_translator(Some(ChipTranslator::from_armv7(Arc::new(Mutex::new(ammu)))));
    chip.sync_translator().expect("sync");
    assert!(chip.emu().mmu().paging_enabled());
    chip.reset_core(&CoreResetOptions {
        clear_registers: true,
        entry_pc: Some(0x1_0000),
        ..CoreResetOptions::default()
    })
    .expect("reset");
    assert!(!chip.emu().mmu().paging_enabled());
    assert!(!chip.translator().expect("tr").is_enabled());

    // MAJOR-4 & MINOR-4: IrqRouter no empty-key leak, Nvram high offset, identity preservation.
    let mut ir = IrqRouter::new("orig-ir");
    for i in 0..gndli_system::MAX_IRQ_ROUTES as u32 {
        ir.add_route(
            IrqSource { domain: 0, irq: i },
            IrqTarget {
                chip: ChipId(0),
                irq: i,
            },
        )
        .expect("add");
    }
    let before_len = ir.snapshot().expect("sn").len();
    for extra in 0..16u32 {
        assert!(
            ir.add_route(
                IrqSource {
                    domain: 9,
                    irq: extra,
                },
                IrqTarget {
                    chip: ChipId(0),
                    irq: 0,
                },
            )
            .is_err()
        );
    }
    assert_eq!(ir.snapshot().expect("sn2").len(), before_len);
    let mut nv = Nvram::from_bytes("orig-nv", b"1234");
    let hi_txn = BusTxn::cpu(
        ChipId(0),
        1u64 << 33,
        4,
        AccessKind::Read,
        SecurityState::NonSecure,
        1,
    );
    assert!(matches!(
        nv.read(1u64 << 33, &hi_txn, &mut [0u8; 4]),
        Err(BusError::Unmapped { .. })
    ));
    let other_nv = Nvram::from_bytes("other-name", b"5678")
        .snapshot()
        .expect("sn");
    nv.restore(&other_nv).expect("restore");
    assert_eq!(nv.name(), "orig-nv");
    assert_eq!(nv.as_bytes(), b"5678");
    let mut rst = ResetController::new("orig-rst", 4);
    assert!(
        rst.restore(&ResetController::new("x", 8).snapshot().expect("s"))
            .is_err()
    );
    rst.restore(&ResetController::new("x", 4).snapshot().expect("s"))
        .expect("ok");
    assert_eq!(rst.name(), "orig-rst");
    let mut clk = ClockGate::new("orig-clk", 4, 1);
    assert!(
        clk.restore(&ClockGate::new("x", 8, 1).snapshot().expect("s"))
            .is_err()
    );
    clk.restore(&ClockGate::new("x", 4, 2).snapshot().expect("s"))
        .expect("ok");
    assert_eq!(clk.name(), "orig-clk");
    ir.restore(&IrqRouter::new("x").snapshot().expect("s"))
        .expect("ok");
    assert_eq!(ir.name(), "orig-ir");

    // MINOR-2: setUserMode fallback drops priv_level to 0; subsequent setSupervisorMode denied.
    chip.set_priv_guard(PrivGuard::disabled());
    chip.set_priv_level(Some(1));
    chip.load_bytes(0x1_0000, &2u32.to_le_bytes())
        .expect("setusr");
    chip.load_bytes(0x1_0004, &3u32.to_le_bytes())
        .expect("setsvc");
    chip.emu_mut().set_pc(Address::new(sp, 0x1_0000));
    let _ex = chip.run_instructions(1).expect("r1");
    assert_eq!(chip.priv_level(), 0);
    assert!(matches!(
        chip.run_instructions(1).expect("r2"),
        SysExit::TrustViolation { .. }
    ));
}
