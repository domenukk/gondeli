// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline tests for external board SDK APIs: `Aarch64SysDecoder` `op1 == 6` IMPDEF passthrough,
//! configurable `CNTFRQ_EL0` / `extra_sysregs`, lazy `> 1 MiB` MMIO overlays, `SharedRamRegion`
//! peripheral overlap rejection, and `read_simplefb_rgba` over `SharedRamRegion`.

#![forbid(unsafe_code)]

use core::any::Any;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{PagePerm, SharedRamRegion};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, ExecutionFidelity, IsaInfo, PcodeInst, PcodeOp,
    RegisterDef, RegisterMap, SleighError, SpaceDef, UserOpId,
};
use gndli_system::{
    A64_KEY_CNTFRQ_EL0, Aarch64GuardedExt, Aarch64SysDecoder, Aarch64VaTranslator, Aarch64Vmsa,
    AccessPerms, Armv7SysDecoder, BusError, BusTxn, Chip, ChipConfig, ChipId, ChipTranslator,
    FirewallAction, FirewallPolicy, FirewallRule, GuardedLevel, LAZY_MMIO_OVERLAY_THRESHOLD,
    Machine, Peripheral, SecurityState, SharedFabricFirewall, SimpleFbConfig, SimpleFbFormat,
    SimpleFbLimits, SysError, SysExit, encode_a64_sysreg_key, read_simplefb_rgba,
    read_simplefb_rgba_with_limits,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);

const UID_HALT: u32 = 0;
const UID_SYSREG_RD: u32 = 1;

fn vn_reg(off: u64, size: u32) -> Varnode {
    Varnode {
        space: REG,
        offset: off,
        size,
    }
}

fn vn_const(val: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST,
        offset: val,
        size,
    }
}

fn minimal_a64_isa() -> IsaInfo {
    let regs = RegisterMap::new(
        REG,
        vec![
            RegisterDef {
                name: "x0".into(),
                offset: 0,
                size: 8,
            },
            RegisterDef {
                name: "x1".into(),
                offset: 8,
                size: 8,
            },
            RegisterDef {
                name: "sp".into(),
                offset: 16,
                size: 8,
            },
            RegisterDef {
                name: "pc".into(),
                offset: 24,
                size: 8,
            },
            RegisterDef {
                name: "nzcv".into(),
                offset: 32,
                size: 4,
            },
            RegisterDef {
                name: "NG".into(),
                offset: 36,
                size: 1,
            },
            RegisterDef {
                name: "ZR".into(),
                offset: 37,
                size: 1,
            },
            RegisterDef {
                name: "CY".into(),
                offset: 38,
                size: 1,
            },
            RegisterDef {
                name: "OV".into(),
                offset: 39,
                size: 1,
            },
            RegisterDef {
                name: "cntfrq_el0".into(),
                offset: 40,
                size: 8,
            },
        ],
    );
    IsaInfo {
        language_id: "test:aarch64-board".into(),
        arch: ArchId::Aarch64,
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
        registers: regs,
        context_fields: Vec::new(),
        user_ops: vec!["halt".into(), "SystemRegisterRead".into()],
        program_counter: Some("pc".into()),
        stack_pointer: Some("sp".into()),
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        max_inst_len: 4,
        unique_base: 0,
        unique_mask: 0,
    }
}

/// 4-byte fixed-width test decoder:
/// - `0x0000_0001`: `*(u64*)x1 = x0`
/// - `0x0000_0002`: `x0 = *(u64*)x1`
/// - `0x0000_0003`: `x0 = SystemRegisterRead(3, 3, 14, 0, 0)` (`CNTFRQ_EL0`)
/// - `0x0000_00ff`: `halt`
/// - any other 4-byte word: NOP (used to test `Aarch64SysDecoder` prefix insertion)
struct MiniA64Decoder {
    isa: IsaInfo,
}

impl MiniA64Decoder {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            isa: minimal_a64_isa(),
        })
    }
}

impl Decoder for MiniA64Decoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.isa
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x77; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        if bytes.len() < 4 {
            return Err(SleighError::Decode {
                addr,
                detail: "short".into(),
            });
        }
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let x0 = vn_reg(0, 8);
        let x1 = vn_reg(8, 8);
        let ops = match word {
            1 => vec![PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![vn_const(0, 4), x1, x0],
                target_space: Some(RAM),
                user_op: None,
            }],
            2 => vec![PcodeInst {
                op: PcodeOp::Load,
                output: Some(x0),
                inputs: vec![vn_const(0, 4), x1],
                target_space: Some(RAM),
                user_op: None,
            }],
            3 => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: Some(x0),
                inputs: vec![
                    vn_const(u64::from(UID_SYSREG_RD), 4),
                    vn_const(3, 8),
                    vn_const(3, 8),
                    vn_const(14, 8),
                    vn_const(0, 8),
                    vn_const(0, 8),
                ],
                target_space: None,
                user_op: Some(UserOpId(UID_SYSREG_RD)),
            }],
            0xff => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![vn_const(u64::from(UID_HALT), 4)],
                target_space: None,
                user_op: Some(UserOpId(UID_HALT)),
            }],
            _ => Vec::new(),
        };
        Ok(DecodedInst {
            addr,
            len: 4,
            mnemonic: format!("w_{word:08x}"),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

#[derive(Default)]
struct GiantMmioState {
    last_write_off: Option<u64>,
    last_write_val: u64,
    reads: u64,
    writes: u64,
}

struct GiantMmio {
    size: u64,
    state: Arc<Mutex<GiantMmioState>>,
}

impl Peripheral for GiantMmio {
    fn name(&self) -> &str {
        "giant-mmio"
    }
    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }
    fn size(&self) -> u64 {
        self.size
    }
    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let mut st = self.state.lock().unwrap();
        st.reads += 1;
        let val = if st.last_write_off == Some(offset) {
            st.last_write_val ^ 0x55
        } else {
            0
        };
        let raw = val.to_le_bytes();
        let n = buf.len().min(8);
        buf[..n].copy_from_slice(&raw[..n]);
        Ok(())
    }
    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let mut raw = [0u8; 8];
        let n = data.len().min(8);
        raw[..n].copy_from_slice(&data[..n]);
        let mut st = self.state.lock().unwrap();
        st.writes += 1;
        st.last_write_off = Some(offset);
        st.last_write_val = u64::from_le_bytes(raw);
        Ok(())
    }
    fn reset(&mut self) -> Result<(), BusError> {
        *self.state.lock().unwrap() = GiantMmioState::default();
        Ok(())
    }
    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        Ok(Vec::new())
    }
    fn restore(&mut self, _data: &[u8]) -> Result<(), BusError> {
        Ok(())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[test]
fn aarch64_sys_decoder_impdef_op1_6_passthrough() {
    let base: Arc<dyn Decoder> = MiniA64Decoder::new();
    let strict = Aarch64SysDecoder::wrap(Arc::clone(&base));
    let impdef = Aarch64SysDecoder::wrap_with_impdef_op1_6(base, true);
    assert_ne!(strict.spec_digest(), impdef.spec_digest());

    let pc = Address::new(RAM, 0x1000);
    // mrs x0, S3_6_C15_C1_0 (op0=3, op1=6, CRn=15, CRm=1, op2=0)
    let sprr = 0xd53e_f100u32.to_le_bytes();
    assert_eq!(
        strict
            .decode(pc, &sprr, ContextState::default())
            .unwrap()
            .ops
            .len(),
        1
    );
    assert!(
        impdef
            .decode(pc, &sprr, ContextState::default())
            .unwrap()
            .ops
            .is_empty()
    );

    // mrs x0, S3_6_C1_C0_0 (SCTLR_EL3, CRn=1) must still trap.
    let sctlr_el3 = 0xd53e_1000u32.to_le_bytes();
    assert_eq!(
        strict
            .decode(pc, &sctlr_el3, ContextState::default())
            .unwrap()
            .ops
            .len(),
        1
    );
    assert_eq!(
        impdef
            .decode(pc, &sctlr_el3, ContextState::default())
            .unwrap()
            .ops
            .len(),
        1
    );

    // mrs x0, S2_6_C15_C0_0 (op0=2, debug space) must still trap.
    let dbg_op0_2 = 0xd536_f000u32.to_le_bytes();
    assert_eq!(
        impdef
            .decode(pc, &dbg_op0_2, ContextState::default())
            .unwrap()
            .ops
            .len(),
        1
    );
}

#[test]
fn cntfrq_and_extra_sysreg_helpers_and_guest_read() {
    assert_eq!(encode_a64_sysreg_key(3, 3, 14, 0, 0), A64_KEY_CNTFRQ_EL0);
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "ap0"), MiniA64Decoder::new()).unwrap();
    chip.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    let code: [u8; 8] = [
        3, 0, 0, 0, // read CNTFRQ_EL0 -> x0
        3, 0, 0, 0, // read CNTFRQ_EL0 -> x0 again
    ];
    chip.load_phys(0x1000, &code).unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));

    let _exit1 = chip.run_instructions(1).unwrap();
    assert_eq!(chip.emu().get_reg("x0").unwrap(), 100_000_000);

    chip.set_a64_cntfrq_hz(24_000_000);
    assert_eq!(chip.a64_sysreg(A64_KEY_CNTFRQ_EL0), Some(24_000_000));
    assert_eq!(chip.emu().get_reg("cntfrq_el0").unwrap(), 24_000_000);
    let _exit2 = chip.run_instructions(1).unwrap();
    assert_eq!(chip.emu().get_reg("x0").unwrap(), 24_000_000);
}

#[test]
fn dma_only_firewall_rules_do_not_materialize_shared_ram_pages() {
    let dram = SharedRamRegion::new(0x0400_0000);
    let dram_base = 0x8_0000_0000u64;
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "ap0"), MiniA64Decoder::new()).unwrap();
    chip.attach_shared_ram(dram_base, dram.clone()).unwrap();
    assert_eq!(dram.materialized_page_count(), 0);

    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    let mut rule = FirewallRule::new(
        "dma-only-carveout",
        dram_base + 0x0100_0000,
        0x0200_0000,
        AccessPerms::RW,
        FirewallAction::Deny,
    );
    rule.dma_only = true;
    rule.locked = true;
    fw.add_rule(rule);
    assert_eq!(fw.protected_ranges().len(), 1);
    assert!(fw.cpu_protected_ranges().is_empty());

    let mut machine = Machine::new();
    machine.add_chip(chip).unwrap();
    machine.set_fabric_firewall(Some(fw.clone()));
    assert_eq!(dram.materialized_page_count(), 0);

    let dma = BusTxn::dma(
        ChipId(1),
        0,
        dram_base + 0x0100_0000,
        8,
        true,
        SecurityState::NonSecure,
    );
    assert!(fw.check(&dma).is_err());
}

#[test]
fn lazy_mmio_overlay_and_shared_ram_overlap_and_simplefb() {
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "ap0"), MiniA64Decoder::new()).unwrap();
    let dram = SharedRamRegion::new(0x0010_0000);
    let dram_base = 0x8_0000_0000u64;
    chip.attach_shared_ram(dram_base, dram.clone()).unwrap();

    // Peripheral overlapping SharedRamRegion must be rejected.
    let overlap_state = Arc::new(Mutex::new(GiantMmioState::default()));
    let overlap_err = chip.map_peripheral(
        dram_base + 0x1000,
        Box::new(GiantMmio {
            size: 0x1000,
            state: overlap_state,
        }),
    );
    assert!(matches!(
        overlap_err,
        Err(SysError::Bus(BusError::Overlap { .. }))
    ));

    // 2 GiB peripheral strictly above LAZY_MMIO_OVERLAY_THRESHOLD maps in O(1).
    let giant_size = 0x8000_0000u64;
    assert!(giant_size > LAZY_MMIO_OVERLAY_THRESHOLD);
    let mmio_base = 0x10_0000_0000u64;
    let state = Arc::new(Mutex::new(GiantMmioState::default()));
    let t0 = Instant::now();
    chip.map_peripheral(
        mmio_base,
        Box::new(GiantMmio {
            size: giant_size,
            state: Arc::clone(&state),
        }),
    )
    .unwrap();
    assert!(
        t0.elapsed().as_millis() < 200,
        "lazy MMIO map took {:?}",
        t0.elapsed()
    );

    // Store + load at offset 0x4000_0000 (1 GiB inside aperture) materializes only that page.
    let mut code = Vec::new();
    code.extend_from_slice(&1u32.to_le_bytes()); // store x0 -> *x1
    code.extend_from_slice(&2u32.to_le_bytes()); // load x0 <- *x1
    dram.write_bytes_raw(0, &code).unwrap();
    chip.emu_mut().set_reg("x0", 0x1234_5678).unwrap();
    chip.emu_mut()
        .set_reg("x1", u128::from(mmio_base + 0x4000_0000))
        .unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, dram_base));
    let _exit = chip.run_instructions(8).unwrap();
    assert_eq!(chip.emu().get_reg("x0").unwrap(), 0x1234_5678 ^ 0x55);
    let st = state.lock().unwrap();
    assert_eq!(st.writes, 1);
    assert_eq!(st.reads, 1);
    drop(st);

    // Paging-enabled unmapped VA must NOT trigger lazy materialization.
    let vmsa = Arc::new(Mutex::new(Aarch64Vmsa::new()));
    {
        let mut g = vmsa.lock().unwrap();
        g.configure_stage1(dram_base + 0x8000, 16, gndli_system::Granule::Kb4);
    }
    chip.set_translator(Some(ChipTranslator::Aarch64(Arc::new(
        Aarch64VaTranslator::new(vmsa),
    ))));
    let unmapped_va = 0xdead_0000u64;
    let mut probe = [0u8; 4];
    assert!(chip.read_ram(unmapped_va, &mut probe).is_err());

    // Unmapping a 2 GiB lazy MMIO aperture must stay O(present_pages), not O(size / 4 KiB).
    let t_unmap = Instant::now();
    assert!(chip.unmap_peripheral(mmio_base).unwrap().is_some());
    assert!(
        t_unmap.elapsed().as_millis() < 200,
        "lazy MMIO unmap took {:?}",
        t_unmap.elapsed()
    );

    // SimpleFb capture succeeds on SharedRamRegion-backed chips, including UHD_4K limits.
    dram.write_bytes_raw(0x2000, &[0x11, 0x22, 0x33, 0x00])
        .unwrap();
    let mut machine = Machine::new();
    machine.add_chip(chip).unwrap();
    let mut rgba = Vec::new();
    read_simplefb_rgba(
        &machine,
        ChipId(0),
        &SimpleFbConfig::new(dram_base + 0x2000, 1, 1),
        &mut rgba,
    )
    .unwrap();
    assert_eq!(rgba, vec![0x33, 0x22, 0x11, 0xff]);
    let tall_cfg = SimpleFbConfig::new(dram_base, 1, 2622);
    assert!(read_simplefb_rgba(&machine, ChipId(0), &tall_cfg, &mut rgba).is_err());
    read_simplefb_rgba_with_limits(
        &machine,
        ChipId(0),
        &tall_cfg,
        SimpleFbFormat::Xrgb8888,
        SimpleFbLimits::UHD_4K,
        &mut rgba,
    )
    .unwrap();
    assert_eq!(rgba.len(), 2622 * 4);
}

#[test]
fn guarded_ext_custom_opcodes_sp_swap_and_host_trap() {
    const CUSTOM_ENTER: u32 = 0x0020_1420;
    const CUSTOM_EXIT: u32 = 0x0020_1400;

    // Unknown words fail decode on this decoder so Chip's AArch64 decode-error path fires.
    struct StrictMiniA64 {
        isa: IsaInfo,
    }
    impl Decoder for StrictMiniA64 {
        fn isa_info(&self) -> &IsaInfo {
            &self.isa
        }
        fn spec_digest(&self) -> [u8; 32] {
            [0x88; 32]
        }
        fn decode(
            &self,
            addr: Address,
            bytes: &[u8],
            ctx: ContextState,
        ) -> Result<DecodedInst, SleighError> {
            let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if word == 0xd503_201f {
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
            Err(SleighError::Decode {
                addr,
                detail: format!("unallocated {word:#010x}"),
            })
        }
    }

    let dec: Arc<dyn Decoder> = Arc::new(StrictMiniA64 {
        isa: minimal_a64_isa(),
    });
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "ap0"), dec).unwrap();
    chip.map_ram(0x1000, 0x2000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();

    // Native GL2 entry + exit with SP swap.
    let mut ext = Aarch64GuardedExt::new();
    ext.set_enabled(true).unwrap();
    ext.vbar_gl2 = 0x2000;
    ext.sp_gl2 = 0x2800;
    ext.set_opcodes(CUSTOM_ENTER, 0xffff_ffe0, CUSTOM_EXIT, u32::MAX);
    chip.set_guarded_ext(Some(ext));

    let mut caller = Vec::new();
    caller.extend_from_slice(&CUSTOM_ENTER.to_le_bytes());
    caller.extend_from_slice(&0xd503_201fu32.to_le_bytes());
    chip.load_phys(0x1000, &caller).unwrap();
    let mut gl2_code = Vec::new();
    gl2_code.extend_from_slice(&0xd503_201fu32.to_le_bytes());
    gl2_code.extend_from_slice(&CUSTOM_EXIT.to_le_bytes());
    chip.load_phys(0x2000, &gl2_code).unwrap();

    chip.emu_mut().set_reg("sp", 0x1800).unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    let _e1 = chip.run_instructions(1).unwrap();
    assert_eq!(chip.active_guarded_level(), GuardedLevel::Gl2);
    assert_eq!(chip.emu().get_reg("sp").unwrap(), 0x2800);
    assert_eq!(chip.emu().pc().offset, 0x2004);

    let _e2 = chip.run_instructions(1).unwrap();
    assert_eq!(chip.active_guarded_level(), GuardedLevel::None);
    assert_eq!(chip.emu().get_reg("sp").unwrap(), 0x1800);
    assert_eq!(chip.emu().pc().offset, 0x1008);

    // Host-trap mode returns SysExit::HostTrap("a64_genter") without advancing PC.
    chip.guarded_ext_mut().unwrap().set_trap_enter_to_host(true);
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    let exit = chip.run_instructions(4).unwrap();
    assert!(matches!(
        exit,
        SysExit::HostTrap {
            chip: Some(ChipId(0)),
            ref reason,
        } if reason == "a64_genter"
    ));
    assert_eq!(chip.emu().pc().offset, 0x1000);
}

#[test]
fn armv7_sys_decoder_handles_banked_spsr_hyp() {
    struct FailArmDecoder {
        isa: IsaInfo,
    }
    impl Decoder for FailArmDecoder {
        fn isa_info(&self) -> &IsaInfo {
            &self.isa
        }
        fn spec_digest(&self) -> [u8; 32] {
            [0x99; 32]
        }
        fn decode(
            &self,
            addr: Address,
            _bytes: &[u8],
            _ctx: ContextState,
        ) -> Result<DecodedInst, SleighError> {
            Err(SleighError::Decode {
                addr,
                detail: "unmodeled".into(),
            })
        }
    }

    let regs = RegisterMap::new(
        REG,
        vec![
            RegisterDef {
                name: "r0".into(),
                offset: 0,
                size: 4,
            },
            RegisterDef {
                name: "r1".into(),
                offset: 4,
                size: 4,
            },
            RegisterDef {
                name: "sp".into(),
                offset: 52,
                size: 4,
            },
            RegisterDef {
                name: "pc".into(),
                offset: 60,
                size: 4,
            },
            RegisterDef {
                name: "cpsr".into(),
                offset: 64,
                size: 4,
            },
            RegisterDef {
                name: "NG".into(),
                offset: 68,
                size: 1,
            },
            RegisterDef {
                name: "ZR".into(),
                offset: 69,
                size: 1,
            },
            RegisterDef {
                name: "CY".into(),
                offset: 70,
                size: 1,
            },
            RegisterDef {
                name: "OV".into(),
                offset: 71,
                size: 1,
            },
        ],
    );
    let isa = IsaInfo {
        language_id: "test:arm32-banked".into(),
        arch: ArchId::Arm,
        endian: Endianness::Little,
        addr_bits: 32,
        spaces: vec![
            SpaceDef {
                id: RAM,
                name: "ram".into(),
                kind: AddressSpaceKind::Ram,
                addr_bytes: 4,
                wordsize: 1,
                big_endian: false,
                is_default: true,
            },
            SpaceDef {
                id: CONST,
                name: "const".into(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 4,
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
        registers: regs,
        context_fields: Vec::new(),
        user_ops: Vec::new(),
        program_counter: Some("pc".into()),
        stack_pointer: Some("sp".into()),
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        max_inst_len: 4,
        unique_base: 0,
        unique_mask: 0,
    };
    let dec = Armv7SysDecoder::wrap(Arc::new(FailArmDecoder { isa }));
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "hyp"), dec).unwrap();
    chip.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    // msr SPSR_hyp, r1 (0xe16e_f301); mrs r0, SPSR_hyp (0xe14e_0300)
    let mut code = Vec::new();
    code.extend_from_slice(&0xe16e_f301u32.to_le_bytes());
    code.extend_from_slice(&0xe14e_0300u32.to_le_bytes());
    chip.load_phys(0x1000, &code).unwrap();
    chip.emu_mut().set_reg("r1", 0x6000_01da).unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    let _exit = chip.run_instructions(2).unwrap();
    assert_eq!(chip.emu().get_reg("r0").unwrap(), 0x6000_01da);
}

#[test]
fn a64_sys_dec_priv_hook_enables_jit_at_el1_and_traps_violations() {
    let defs = [
        "x0",
        "x1",
        "pc",
        "sp",
        "sctlr_el1",
        "vbar_el2",
        "daif",
        "cpacr_el1",
    ]
    .iter()
    .enumerate()
    .map(|(idx, name)| gndli_sleigh::RegisterDef {
        name: (*name).into(),
        offset: (idx as u64) * 8,
        size: 8,
    })
    .collect();
    let regs = gndli_sleigh::RegisterMap::new(REG, defs);
    let isa = IsaInfo {
        language_id: "test:a64-priv-jit".into(),
        arch: ArchId::Aarch64,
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
        registers: regs,
        context_fields: Vec::new(),
        user_ops: Vec::new(),
        program_counter: Some("pc".into()),
        stack_pointer: Some("sp".into()),
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        max_inst_len: 4,
        unique_base: 0,
        unique_mask: 0,
    };

    struct MiniA64Dec {
        isa: IsaInfo,
    }
    impl Decoder for MiniA64Dec {
        fn isa_info(&self) -> &IsaInfo {
            &self.isa
        }
        fn spec_digest(&self) -> [u8; 32] {
            [0x42; 32]
        }
        fn decode(
            &self,
            addr: Address,
            bytes: &[u8],
            ctx: ContextState,
        ) -> Result<DecodedInst, SleighError> {
            let w = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let x0 = self.isa.registers.varnode_by_name("x0").unwrap();
            let sctlr = self.isa.registers.varnode_by_name("sctlr_el1").unwrap();
            let vbar2 = self.isa.registers.varnode_by_name("vbar_el2").unwrap();
            let (mnemonic, operands_text, ops) = match w {
                // add x0, x0, #1
                0x9100_0400 => (
                    "add".to_owned(),
                    "x0, x0, #0x1".to_owned(),
                    vec![PcodeInst {
                        op: PcodeOp::IntAdd,
                        output: Some(x0),
                        inputs: vec![
                            x0,
                            Varnode {
                                space: CONST,
                                offset: 1,
                                size: 8,
                            },
                        ],
                        target_space: None,
                        user_op: None,
                    }],
                ),
                // msr sctlr_el1, x0
                0xd518_1000 => (
                    "msr".to_owned(),
                    "sctlr_el1, x0".to_owned(),
                    vec![PcodeInst {
                        op: PcodeOp::Copy,
                        output: Some(sctlr),
                        inputs: vec![x0],
                        target_space: None,
                        user_op: None,
                    }],
                ),
                // msr vbar_el2, x0
                0xd51c_c000 => (
                    "msr".to_owned(),
                    "vbar_el2, x0".to_owned(),
                    vec![PcodeInst {
                        op: PcodeOp::Copy,
                        output: Some(vbar2),
                        inputs: vec![x0],
                        target_space: None,
                        user_op: None,
                    }],
                ),
                // b -4 (tight loop over add)
                0x17ff_ffff => (
                    "b".to_owned(),
                    "-0x4".to_owned(),
                    vec![PcodeInst {
                        op: PcodeOp::Branch,
                        output: None,
                        inputs: vec![Varnode {
                            space: RAM,
                            offset: addr.offset.wrapping_sub(4),
                            size: 8,
                        }],
                        target_space: None,
                        user_op: None,
                    }],
                ),
                _ => return Err(SleighError::NoMatch { addr, available: 4 }),
            };
            Ok(DecodedInst {
                addr,
                len: 4,
                delay_slot_bytes: 0,
                ops,
                next_context: ctx,
                context_commits: Vec::new(),
                mnemonic,
                operands_text,
            })
        }
    }

    let dec = Aarch64SysDecoder::wrap(Arc::new(MiniA64Dec { isa }));
    let mut cfg = ChipConfig::new(ChipId(0), "a64-jit-el1");
    cfg.use_jit = true;
    let mut chip = Chip::new(cfg, dec).unwrap();
    chip.set_priv_level(Some(1));
    chip.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();

    // 1. Tight unprivileged loop at EL1 runs on JIT (NOT single-stepped!).
    let mut loop_code = Vec::new();
    for w in [0x9100_0400u32, 0x17ff_ffff] {
        loop_code.extend_from_slice(&w.to_le_bytes());
    }
    chip.load_phys(0x1000, &loop_code).unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    let ex = chip.run_instructions(500).unwrap();
    assert_eq!(ex, SysExit::QuantumLimit);
    assert_eq!(chip.emu().get_reg("x0").unwrap(), 250);
    #[cfg(feature = "jit")]
    assert!(
        chip.jit().unwrap().stats().jit_blocks_executed() > 0,
        "expected JIT blocks to execute at EL1 with Aarch64SysDecoder"
    );

    // 2. EL1 MSR sctlr_el1 succeeds, EL1 MSR vbar_el2 traps BEFORE mutating vbar_el2.
    let mut priv_code = Vec::new();
    for w in [0xd518_1000u32, 0xd51c_c000] {
        priv_code.extend_from_slice(&w.to_le_bytes());
    }
    chip.load_phys(0x1100, &priv_code).unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x1100));
    let ic_before = chip.emu().icount();
    let ex2 = chip.run_instructions(4).unwrap();
    assert!(
        matches!(ex2, SysExit::TrustViolation { addr: 0x1104, .. }),
        "expected EL1 MSR vbar_el2 TrustViolation at 0x1104, got {ex2:?}"
    );
    assert_eq!(chip.emu().get_reg("sctlr_el1").unwrap(), 250);
    assert_eq!(chip.emu().get_reg("vbar_el2").unwrap(), 0);
    assert_eq!(chip.emu().icount(), ic_before + 1);

    // 3. EL0 MSR sctlr_el1 traps BEFORE mutating sctlr_el1.
    chip.set_priv_level(Some(0));
    chip.emu_mut().set_reg("x0", 0x999).unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x1100));
    let ex3 = chip.run_instructions(2).unwrap();
    assert!(
        matches!(ex3, SysExit::TrustViolation { addr: 0x1100, .. }),
        "expected EL0 MSR sctlr_el1 TrustViolation at 0x1100, got {ex3:?}"
    );
    assert_eq!(chip.emu().get_reg("sctlr_el1").unwrap(), 250);
}

#[test]
fn aarch64_vmsa_tbi0_and_tbi1_tagged_pointers() {
    use gndli_emu::{MemFaultKind, VaAccess, VaTranslator};
    use gndli_system::Aarch64Vmsa;

    // 16 KiB granule: T0SZ=21 (43-bit), T1SZ=25 (39-bit), TG0=16K (0b10<<14), TG1=16K (0b01<<30).
    let base_tcr: u64 = 21 | (25 << 16) | (0b10 << 14) | (0b01 << 30);
    let tbi0: u64 = 1 << 37;
    let tbi1: u64 = 1 << 38;

    let ttbr0 = 0x1_0000u64;
    let ttbr1 = 0x2_0000u64;
    let l2_lo = 0x3_0000u64;
    let l2_hi = 0x4_0000u64;
    let l3_lo = 0x5_0000u64;
    let l3_hi = 0x6_0000u64;
    let target_lo_pa = 0x8_0000u64;
    let target_hi_pa = 0x9_0000u64;

    let mut mem = std::collections::BTreeMap::<u64, u64>::new();
    // Lower VA 0x0000_0000_0000_4000 -> L1[0] -> L2[0] -> L3[1] -> target_lo_pa
    mem.insert(ttbr0, l2_lo | 0b11);
    mem.insert(l2_lo, l3_lo | 0b11);
    mem.insert(l3_lo + 8, target_lo_pa | 0b11 | (1 << 10));
    // Upper VA 0xffff_fff0_0000_4000 -> L1[7] -> L2[0] -> L3[1] -> target_hi_pa
    mem.insert(ttbr1 + 7 * 8, l2_hi | 0b11);
    mem.insert(l2_hi, l3_hi | 0b11);
    mem.insert(l3_hi + 8, target_hi_pa | 0b11 | (1 << 10));

    let mut read_pt = |pa: u64, buf: &mut [u8]| -> Result<(), MemFaultKind> {
        let val = mem.get(&(pa & !7)).copied().unwrap_or(0);
        buf.copy_from_slice(&val.to_le_bytes()[..buf.len()]);
        Ok(())
    };
    let mut write_pt = |_pa: u64, _buf: &[u8]| -> Result<(), MemFaultKind> { Ok(()) };

    let mut vmsa = Aarch64Vmsa::new();
    vmsa.s1_enabled = true;
    vmsa.ttbr0_el1 = ttbr0;
    vmsa.ttbr1_el1 = ttbr1;
    vmsa.check_af = false;
    vmsa.tcr_el1 = base_tcr;

    let tagged_lo = 0xab00_0000_0000_4123u64;
    let tagged_hi = 0x5aff_fff0_0000_4456u64;

    // Without TBI0/TBI1, non-canonical top byte must fail translation.
    let tr_off = Aarch64VaTranslator::new(Arc::new(Mutex::new(vmsa.clone())));
    assert!(
        tr_off
            .translate(RAM, tagged_lo, VaAccess::Read, &mut read_pt, &mut write_pt)
            .is_err()
    );
    assert!(
        tr_off
            .translate(RAM, tagged_hi, VaAccess::Read, &mut read_pt, &mut write_pt)
            .is_err()
    );

    // With TBI0|TBI1, top byte [63:56] is ignored (zero-filled for bit55=0, sign-extended for bit55=1).
    vmsa.tcr_el1 = base_tcr | tbi0 | tbi1;
    let tr_on = Aarch64VaTranslator::new(Arc::new(Mutex::new(vmsa)));
    assert_eq!(
        tr_on
            .translate(RAM, tagged_lo, VaAccess::Read, &mut read_pt, &mut write_pt)
            .map(|t| t.paddr),
        Ok(target_lo_pa + 0x123)
    );
    assert_eq!(
        tr_on
            .translate(RAM, tagged_hi, VaAccess::Read, &mut read_pt, &mut write_pt)
            .map(|t| t.paddr),
        Ok(target_hi_pa + 0x456)
    );
}

#[test]
fn lo_acquire_and_lo_release_barriers_are_noops() {
    let mut isa = minimal_a64_isa();
    let uid_lo_acq = isa.user_ops.len() as u32;
    isa.user_ops.push("LOAcquire".into());
    let uid_lo_rel = isa.user_ops.len() as u32;
    isa.user_ops.push("LORelease".into());

    struct LoDec {
        isa: IsaInfo,
        uid_lo_acq: u32,
        uid_lo_rel: u32,
    }
    impl Decoder for LoDec {
        fn isa_info(&self) -> &IsaInfo {
            &self.isa
        }
        fn spec_digest(&self) -> [u8; 32] {
            [0x55; 32]
        }
        fn decode(
            &self,
            addr: Address,
            bytes: &[u8],
            ctx: ContextState,
        ) -> Result<DecodedInst, SleighError> {
            let uid = match bytes[0] {
                1 => self.uid_lo_acq,
                2 => self.uid_lo_rel,
                _ => return Err(SleighError::NoMatch { addr, available: 4 }),
            };
            Ok(DecodedInst {
                addr,
                len: 4,
                delay_slot_bytes: 0,
                ops: vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: Vec::new(),
                    target_space: None,
                    user_op: Some(UserOpId(uid)),
                }],
                next_context: ctx,
                context_commits: Vec::new(),
                mnemonic: if bytes[0] == 1 { "ldlar" } else { "stllr" }.into(),
                operands_text: String::new(),
            })
        }
    }

    let mut chip = Chip::new(
        ChipConfig::new(ChipId(0), "a64-lo"),
        Arc::new(LoDec {
            isa,
            uid_lo_acq,
            uid_lo_rel,
        }),
    )
    .unwrap();
    chip.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    chip.load_phys(0x1000, &[1, 0, 0, 0, 2, 0, 0, 0]).unwrap();
    chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
    let ex = chip.run_instructions(2).unwrap();
    assert_eq!(ex, SysExit::QuantumLimit);
    assert_eq!(chip.emu().icount(), 2);
}
