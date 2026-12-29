// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-13 regression tests for AArch64 EL2/hypervisor gaps, typed `WorldSpec`, SMP boot DTB,
//! `PSTATE.PAN`, and `KmemleakTracker` endianness/VA translation.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{PagePerm, SoftMmu};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};
use gndli_system::boot::load_aarch64_linux_smp;
use gndli_system::mmu::aarch64_vmsa::{encode_tcr_el1, encode_vtcr_el2};
use gndli_system::periph::gicv3::{VGIC_ICH_VTR_EL2, VGIC_MAINT_IRQ, VgicV3};
use gndli_system::world::spec::{DeviceConfigValue, WorldSpec};
use gndli_system::{
    Aarch64El3, Aarch64Vmsa, AccessKind, AddressTranslator, Chip, ChipConfig, ChipId,
    ChipTranslator, ExceptionLevel, GICV3_SPURIOUS_IRQ, GicV3, Granule, IrqGroup, KmemleakTracker,
    Machine, PhysMem, PhysRange, PrivGuard, SecurityState, SparsePhysMem, TranslateRequest,
    TranslationFaultKind, aarch64_virt_el2_with_ram, aarch64_virt_map,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const RAM_SIZE: u64 = 0x0020_0000;
const PAGE_SIZE: u64 = 0x1000;

const HCR_VM: u64 = 1 << 0;
const HCR_FMO: u64 = 1 << 3;
const HCR_IMO: u64 = 1 << 4;
const HCR_AMO: u64 = 1 << 5;
const HCR_TVM: u64 = 1 << 26;
const HCR_TGE: u64 = 1 << 27;
const HCR_TRVM: u64 = 1 << 30;
const DAIF_ALL: u64 = 0x3c0;
const DAIF_I: u64 = 1 << 7;
const TCR_EPD1: u64 = 1 << 23;
const T0SZ_48: u8 = 16;
const SL0_L0_4K: u8 = 2;

const DESC_TBL: u64 = 0b11;
const DESC_PAGE: u64 = 0b11 | (1 << 10);
const S1_AP_RW_EL1: u64 = 0b00 << 6;
const S1_AP_RW_ALL: u64 = 0b01 << 6;
const S1_AP_RO_ALL: u64 = 0b11 << 6;
const S1_SH_INNER: u64 = 0b11 << 8;
const S1_ATTR_IDX2: u64 = 2 << 2;
const S2_AP_RW: u64 = 0b11 << 6;

const LR_PENDING: u64 = 0b01 << 62;
const LR_ACTIVE: u64 = 0b10 << 62;
const LR_GROUP1: u64 = 1 << 60;
const LR_HW: u64 = 1 << 61;
const LR_EOI: u64 = 1 << 41;

const UOP_SYS_RD: u64 = 0;
const UOP_SYS_WR: u64 = 1;
const UOP_AT_S1E1R: u64 = 2;
const UOP_AT_S1E1W: u64 = 3;
const UOP_AT_S1E0R: u64 = 4;
const UOP_AT_S1E0W: u64 = 5;
const UOP_AT_S12E1R: u64 = 6;
const UOP_AT_S12E1W: u64 = 7;
const UOP_AT_S1E2R: u64 = 8;
const UOP_AT_S1E2W: u64 = 9;
const UOP_AT_S1E1RP: u64 = 10;
const UOP_ISB: u64 = 11;
const UOP_AT_S12E0R: u64 = 12;
const UOP_AT_S1E3R: u64 = 13;

const INSN_NOP: u32 = 0xd503_201f;
const INSN_ISB: u32 = 0xd503_3fdf;
const INSN_LDR_X0_X1: u32 = 0xf940_0020;
const INSN_AT_S1E1R_X0: u32 = 0xd508_7800;
const INSN_AT_S1E1W_X0: u32 = 0xd508_7820;
const INSN_AT_S1E0R_X0: u32 = 0xd508_7840;
const INSN_AT_S1E0W_X0: u32 = 0xd508_7860;
const INSN_AT_S12E1R_X0: u32 = 0xd50c_7880;
const INSN_AT_S12E1W_X0: u32 = 0xd50c_78a0;
const INSN_AT_S12E0R_X0: u32 = 0xd50c_78c0;
const INSN_AT_S1E2R_X0: u32 = 0xd50c_7800;
const INSN_AT_S1E2W_X0: u32 = 0xd50c_7820;
const INSN_AT_S1E3R_X0: u32 = 0xd50e_7800;
const INSN_AT_S1E1RP_X0: u32 = 0xd508_7900;
const INSN_MRS_MASK: u32 = 0xffe0_0000;
const INSN_MRS_VAL: u32 = 0xd520_0000;
const INSN_MSR_VAL: u32 = 0xd500_0000;

const fn encode_mrs(op0: u32, op1: u32, crn: u32, crm: u32, op2: u32, rt: u32) -> u32 {
    0xd520_0000 | ((op0 & 3) << 19) | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5) | rt
}

const fn encode_msr(op0: u32, op1: u32, crn: u32, crm: u32, op2: u32, rt: u32) -> u32 {
    0xd500_0000 | ((op0 & 3) << 19) | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5) | rt
}

const fn cval(v: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST,
        offset: v,
        size,
    }
}

struct HvDec {
    isa: IsaInfo,
}

impl HvDec {
    fn new(endian: Endianness) -> Arc<Self> {
        let names = [
            "pc",
            "sp",
            "sp_el0",
            "sp_el1",
            "sp_el2",
            "spsel",
            "daif",
            "pan",
            "currentel",
            "sctlr_el1",
            "sctlr_el2",
            "tcr_el1",
            "tcr_el2",
            "ttbr0_el1",
            "ttbr1_el1",
            "ttbr0_el2",
            "vttbr_el2",
            "vtcr_el2",
            "mair_el1",
            "mair_el2",
            "hcr_el2",
            "par_el1",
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
            "cntfrq_el0",
            "cntpct_el0",
            "cntvct_el0",
            "cntvoff_el2",
            "cntv_ctl_el0",
            "cntv_cval_el0",
            "cntv_tval_el0",
            "cntp_ctl_el0",
            "cntp_cval_el0",
            "cntp_tval_el0",
            "cnthp_ctl_el2",
            "cnthp_cval_el2",
            "cnthp_tval_el2",
            "x0",
            "x1",
            "x2",
            "x3",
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
        Arc::new(Self {
            isa: IsaInfo {
                language_id: "w13:a64:hv".into(),
                arch: ArchId::Aarch64,
                endian,
                addr_bits: 64,
                spaces: vec![
                    SpaceDef {
                        id: RAM,
                        name: "ram".into(),
                        kind: AddressSpaceKind::Ram,
                        addr_bytes: 8,
                        wordsize: 1,
                        big_endian: endian == Endianness::Big,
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
                    "SystemRegisterRead".into(),
                    "SystemRegisterWrite".into(),
                    "AT_S1E1R".into(),
                    "AT_S1E1W".into(),
                    "AT_S1E0R".into(),
                    "AT_S1E0W".into(),
                    "AT_S12E1R".into(),
                    "AT_S12E1W".into(),
                    "AT_S1E2R".into(),
                    "AT_S1E2W".into(),
                    "AT_S1E1RP".into(),
                    "InstructionSynchronizationBarrier".into(),
                    "AT_S12E0R".into(),
                    "AT_S1E3R".into(),
                ],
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

    fn vn(&self, name: &str) -> Varnode {
        self.isa.registers.varnode_by_name(name).expect(name)
    }

    fn xreg(&self, idx: u32) -> Varnode {
        match idx {
            0 => self.vn("x0"),
            1 => self.vn("x1"),
            2 => self.vn("x2"),
            _ => self.vn("x3"),
        }
    }
}

impl Decoder for HvDec {
    fn isa_info(&self) -> &IsaInfo {
        &self.isa
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x13; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let at_uop = match word {
            INSN_AT_S1E1R_X0 => Some(UOP_AT_S1E1R),
            INSN_AT_S1E1W_X0 => Some(UOP_AT_S1E1W),
            INSN_AT_S1E0R_X0 => Some(UOP_AT_S1E0R),
            INSN_AT_S1E0W_X0 => Some(UOP_AT_S1E0W),
            INSN_AT_S12E1R_X0 => Some(UOP_AT_S12E1R),
            INSN_AT_S12E1W_X0 => Some(UOP_AT_S12E1W),
            INSN_AT_S12E0R_X0 => Some(UOP_AT_S12E0R),
            INSN_AT_S1E2R_X0 => Some(UOP_AT_S1E2R),
            INSN_AT_S1E2W_X0 => Some(UOP_AT_S1E2W),
            INSN_AT_S1E3R_X0 => Some(UOP_AT_S1E3R),
            INSN_AT_S1E1RP_X0 => Some(UOP_AT_S1E1RP),
            _ => None,
        };
        let ops = if word == INSN_NOP {
            Vec::new()
        } else if word == INSN_ISB {
            vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![cval(UOP_ISB, 4)],
                target_space: None,
                user_op: None,
            }]
        } else if word == INSN_LDR_X0_X1 {
            vec![PcodeInst {
                op: PcodeOp::Load,
                output: Some(self.vn("x0")),
                inputs: vec![cval(u64::from(RAM.0), 4), self.vn("x1")],
                target_space: Some(RAM),
                user_op: None,
            }]
        } else if let Some(uop) = at_uop {
            vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: Some(self.vn("par_el1")),
                inputs: vec![cval(uop, 4), self.vn("x0")],
                target_space: None,
                user_op: None,
            }]
        } else if (word & INSN_MRS_MASK) == INSN_MRS_VAL {
            let op0 = (word >> 19) & 3;
            let op1 = (word >> 16) & 7;
            let crn = (word >> 12) & 0xf;
            let crm = (word >> 8) & 0xf;
            let op2 = (word >> 5) & 7;
            let rt = word & 0x1f;
            vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: Some(self.xreg(rt)),
                inputs: vec![
                    cval(UOP_SYS_RD, 4),
                    cval(u64::from(op0), 1),
                    cval(u64::from(op1), 1),
                    cval(u64::from(crn), 1),
                    cval(u64::from(crm), 1),
                    cval(u64::from(op2), 1),
                ],
                target_space: None,
                user_op: None,
            }]
        } else if (word & INSN_MRS_MASK) == INSN_MSR_VAL {
            let op0 = (word >> 19) & 3;
            let op1 = (word >> 16) & 7;
            let crn = (word >> 12) & 0xf;
            let crm = (word >> 8) & 0xf;
            let op2 = (word >> 5) & 7;
            let rt = word & 0x1f;
            vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![
                    cval(UOP_SYS_WR, 4),
                    cval(u64::from(op0), 1),
                    cval(u64::from(op1), 1),
                    cval(u64::from(crn), 1),
                    cval(u64::from(crm), 1),
                    cval(u64::from(op2), 1),
                    self.xreg(rt),
                ],
                target_space: None,
                user_op: None,
            }]
        } else {
            Vec::new()
        };
        Ok(DecodedInst {
            addr,
            len: 4,
            mnemonic: "hv".into(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

fn set_r(chip: &mut Chip, name: &str, val: u64) {
    chip.emu_mut().set_reg(name, u128::from(val)).expect(name);
}

fn get_r(chip: &Chip, name: &str) -> u64 {
    chip.emu().get_reg(name).expect(name) as u64
}

fn write_words(chip: &mut Chip, pa: u64, words: &[u32]) {
    let mut buf = Vec::with_capacity(words.len() * 4);
    for &w in words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    chip.load_phys(pa, &buf).expect("write words");
}

fn write_u64_le(chip: &mut Chip, pa: u64, val: u64) {
    chip.load_phys(pa, &val.to_le_bytes()).expect("write u64");
}

fn map_4k_page(chip: &mut Chip, tables: [u64; 4], va: u64, leaf_desc: u64) {
    let [l0, l1, l2, l3] = tables;
    let i0 = (va >> 39) & 0x1ff;
    let i1 = (va >> 30) & 0x1ff;
    let i2 = (va >> 21) & 0x1ff;
    let i3 = (va >> 12) & 0x1ff;
    write_u64_le(chip, l0 + i0 * 8, l1 | DESC_TBL);
    write_u64_le(chip, l1 + i1 * 8, l2 | DESC_TBL);
    write_u64_le(chip, l2 + i2 * 8, l3 | DESC_TBL);
    write_u64_le(chip, l3 + i3 * 8, leaf_desc);
}

fn new_hv_machine(el: ExceptionLevel) -> (Machine, Arc<Mutex<Aarch64Vmsa>>, GicV3) {
    let mut m = aarch64_virt_el2_with_ram(HvDec::new(Endianness::Little), RAM_SIZE).expect("virt");
    let vmsa = Arc::new(Mutex::new(Aarch64Vmsa::new()));
    let gic = m
        .chip(ChipId(0))
        .expect("chip")
        .bus()
        .device_as::<GicV3>(aarch64_virt_map::GICD_BASE)
        .expect("gic")
        .clone();
    let chip = m.chip_mut(ChipId(0)).expect("chip");
    chip.set_priv_guard(PrivGuard::disabled());
    chip.set_translator(Some(ChipTranslator::from_aarch64(Arc::clone(&vmsa))));
    chip.set_auto_sync_paging(true);
    chip.el3_mut().expect("el3").current_el = el;
    set_r(chip, "currentel", u64::from(el.as_u8()) << 2);
    set_r(chip, "spsel", u64::from(el != ExceptionLevel::El0));
    set_r(chip, "daif", DAIF_ALL);
    set_r(chip, "cpacr_el1", 3 << 20);
    chip.sync_a64_fp_trap();
    (m, vmsa, gic)
}

#[test]
fn stage2_sync_from_hcr_vttbr_vtcr_and_tvm_trvm() {
    let (mut m, vmsa, _gic) = new_hv_machine(ExceptionLevel::El1);
    let chip = m.chip_mut(ChipId(0)).expect("chip");
    let s2_tables = [0x4001_0000, 0x4001_1000, 0x4001_2000, 0x4001_3000];
    let code_ipa = 0x4002_0000;
    let code_pa = 0x4002_0000;
    let data_ipa = 0x4002_1000;
    let data_pa = 0x4002_5000;
    map_4k_page(chip, s2_tables, code_ipa, code_pa | DESC_PAGE | S2_AP_RW);
    map_4k_page(chip, s2_tables, data_ipa, data_pa | DESC_PAGE | S2_AP_RW);
    write_words(chip, code_pa, &[INSN_LDR_X0_X1, INSN_NOP, INSN_NOP]);
    write_u64_le(chip, data_pa, 0x1122_3344_5566_7788);

    let vtcr = encode_vtcr_el2(T0SZ_48, Granule::Kb4, SL0_L0_4K);
    let vttbr_v7 = s2_tables[0] | (7u64 << 48);
    set_r(chip, "vttbr_el2", vttbr_v7);
    set_r(chip, "vtcr_el2", vtcr);
    set_r(chip, "hcr_el2", HCR_VM | HCR_TVM | HCR_TRVM);
    set_r(chip, "x1", data_ipa);
    chip.emu_mut().set_pc(Address::new(RAM, code_ipa));

    let _ex = chip.run_instructions(1).expect("run s2 load");
    assert_eq!(get_r(chip, "x0"), 0x1122_3344_5566_7788);
    assert!(chip.priv_guard().trap_tvm);
    assert!(chip.priv_guard().trap_trvm);
    {
        let g = vmsa.lock().expect("vmsa");
        assert!(g.s2_enabled);
        assert_eq!(g.vttbr_el2, vttbr_v7);
        assert_eq!(g.vtcr_el2, vtcr);
        assert_eq!(g.vmid, 7);
        assert!(g.tlb_len() > 0);
    }

    // Re-running with unchanged paging registers does not flush VMSA TLB.
    let before_tlb = vmsa.lock().expect("vmsa").tlb_len();
    let _ex2 = chip.run_instructions(1).expect("run nop");
    assert_eq!(vmsa.lock().expect("vmsa").tlb_len(), before_tlb);

    // Changing VMID updates vmid and invalidates prior TLB entries.
    let vttbr_v9 = s2_tables[0] | (9u64 << 48);
    set_r(chip, "vttbr_el2", vttbr_v9);
    set_r(chip, "hcr_el2", HCR_VM);
    chip.emu_mut().set_pc(Address::new(RAM, code_ipa));
    let _ex3 = chip.run_instructions(0).expect("sync vmid");
    assert_eq!(vmsa.lock().expect("vmsa").vmid, 9);
    assert_eq!(vmsa.lock().expect("vmsa").tlb_len(), 0);
    assert!(!chip.priv_guard().trap_tvm);
    assert!(!chip.priv_guard().trap_trvm);

    // EL2 bypasses Stage-2.
    chip.el3_mut().expect("el3").current_el = ExceptionLevel::El2;
    let _ex4 = chip.run_instructions(0).expect("sync el2");
    assert!(!vmsa.lock().expect("vmsa").s2_enabled);

    // EL0 with HCR_EL2.TGE=1 suppresses Stage-2; TGE=0 enables it.
    chip.el3_mut().expect("el3").current_el = ExceptionLevel::El0;
    set_r(chip, "hcr_el2", HCR_VM | HCR_TGE);
    let _ex5 = chip.run_instructions(0).expect("sync el0 tge");
    assert!(!vmsa.lock().expect("vmsa").s2_enabled);

    set_r(chip, "hcr_el2", HCR_VM);
    let _ex6 = chip.run_instructions(0).expect("sync el0");
    assert!(vmsa.lock().expect("vmsa").s2_enabled);
}

#[test]
fn vgic_4lr_state_machine_and_live_imo_fmo_amo_routing() {
    // 1. Direct VgicV3 4-LR unit coverage.
    let mut vg = VgicV3::default();
    assert_eq!(vg.elrsr(), 0b1111);
    assert_eq!(vg.eisr(), 0);
    assert_eq!(vg.running_priority(), 0xff);
    vg.hcr = 1 | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 6) | (1 << 7);
    assert_ne!(vg.misr() & (1 << 7), 0); // VGrp1D
    assert_ne!(vg.misr() & (1 << 3), 0); // NP
    assert_ne!(vg.misr() & (1 << 1), 0); // U (0 <= 1)
    vg.set_veng1(true);
    vg.set_vpmr(0x80);
    vg.set_veoim(true);
    vg.set_vbpr1(3);
    assert_eq!(vg.vbpr1(), 3);
    assert_ne!(vg.misr() & (1 << 6), 0); // VGrp1E
    vg.lrs[0] = LR_PENDING | LR_GROUP1 | (0x40u64 << 48) | 40;
    vg.lrs[1] = LR_PENDING | LR_GROUP1 | LR_EOI | (0x20u64 << 48) | 41;
    assert_eq!(vg.highest_pending_virq(), Some(41));
    assert_eq!(vg.ack_virq(), 41);
    assert_eq!(vg.lrs[1] >> 62, 0b10); // Active
    assert_eq!(vg.running_priority(), 0x20);
    assert_eq!(vg.ack_virq(), GICV3_SPURIOUS_IRQ); // 0x40 >= running 0x20
    assert_eq!(vg.eoi_virq(41), None); // VEOIM=1: drop priority only
    assert_eq!(vg.running_priority(), 0xff);
    assert_eq!(vg.lrs[1] & LR_ACTIVE, LR_ACTIVE);
    assert_eq!(vg.dir_virq(41), None); // Deactivates LR1 -> EISR bit 1
    assert_eq!(vg.eisr(), 0b0010);
    assert_eq!(vg.elrsr(), 0b1100);
    assert_ne!(vg.misr() & 1, 0); // EOI
    assert!(vg.maintenance_irq_pending());
    // Unmatched DIR increments EOIcount -> MISR.LRENP.
    assert_eq!(vg.dir_virq(99), None);
    assert_eq!((vg.hcr >> 27) & 0x1f, 1);
    assert_ne!(vg.misr() & (1 << 2), 0);

    // Pending+Active (0b11) counts as pending for ICH_MISR_EL2.NP.
    vg.lrs[2] = (0b11 << 62) | LR_GROUP1 | (0x30u64 << 48) | 45;
    assert_eq!(vg.misr() & (1 << 3), 0);

    // 2. Live physical IRQ routed to EL2 under HCR_EL2.IMO=1 even with DAIF.I=1 at EL1.
    let (mut m, vmsa, gic) = new_hv_machine(ExceptionLevel::El2);
    let chip = m.chip_mut(ChipId(0)).expect("chip");
    let vbar_el1 = 0x4003_0000;
    let vbar_el2 = 0x4004_0000;
    let el2_code = 0x4005_0000;
    let el1_code = 0x4006_0000;
    set_r(chip, "vbar_el1", vbar_el1);
    set_r(chip, "vbar_el2", vbar_el2);
    set_r(chip, "sp_el1", 0x4007_0000);
    set_r(chip, "sp_el2", 0x4008_0000);

    let msr_ich_hcr_x0 = encode_msr(3, 4, 12, 11, 0, 0);
    let mrs_ich_vtr_x1 = encode_mrs(3, 4, 12, 11, 1, 1);
    let mrs_ich_misr_x1 = encode_mrs(3, 4, 12, 11, 2, 1);
    let mrs_ich_eisr_x2 = encode_mrs(3, 4, 12, 11, 3, 2);
    let mrs_ich_elrsr_x3 = encode_mrs(3, 4, 12, 11, 5, 3);
    let msr_ich_vmcr_x0 = encode_msr(3, 4, 12, 11, 7, 0);
    let msr_ich_lr0_x0 = encode_msr(3, 4, 12, 12, 0, 0);
    let msr_ich_lr1_x0 = encode_msr(3, 4, 12, 12, 1, 0);
    let mrs_icc_iar1_x0 = encode_mrs(3, 0, 12, 12, 0, 0);
    let msr_icc_eoir1_x0 = encode_msr(3, 0, 12, 12, 1, 0);
    let msr_icc_pmr_x1 = encode_msr(3, 0, 4, 6, 0, 1);
    let mrs_icc_pmr_x2 = encode_mrs(3, 0, 4, 6, 0, 2);
    let msr_icc_igrpen1_x1 = encode_msr(3, 0, 12, 12, 7, 1);
    let mrs_icc_igrpen1_x2 = encode_mrs(3, 0, 12, 12, 7, 2);

    write_words(
        chip,
        el2_code,
        &[
            mrs_ich_vtr_x1,
            mrs_ich_elrsr_x3,
            msr_ich_hcr_x0,
            msr_ich_vmcr_x0,
            msr_ich_lr0_x0,
            msr_ich_lr1_x0,
            mrs_ich_elrsr_x3,
        ],
    );
    chip.emu_mut().set_pc(Address::new(RAM, el2_code));
    let _ex = chip.run_instructions(2).expect("vtr/elrsr");
    assert_eq!(get_r(chip, "x1"), VGIC_ICH_VTR_EL2);
    assert_eq!(get_r(chip, "x3"), 0b1111);
    set_r(chip, "x0", 1); // ICH_HCR_EL2.En = 1
    let _ex = chip.run_instructions(1).expect("hcr");
    set_r(chip, "x0", (0xf0u64 << 24) | (1 << 1)); // VPMR=0xf0, VENG1=1
    let _ex = chip.run_instructions(1).expect("vmcr");
    set_r(
        chip,
        "x0",
        LR_PENDING | LR_GROUP1 | LR_EOI | (0x20u64 << 48) | 42,
    );
    let _ex = chip.run_instructions(1).expect("lr0");
    set_r(
        chip,
        "x0",
        LR_PENDING | LR_GROUP1 | LR_HW | (50u64 << 32) | (0x40u64 << 48) | 50,
    );
    let _ex = chip.run_instructions(2).expect("lr1/elrsr");
    assert_eq!(get_r(chip, "x3"), 0b1100);

    // Activate physical IRQ 50 and drop priority (EOImode=1 handoff) for HW=1 LR1 deactivation.
    gic.enable_irq(50).expect("en 50");
    gic.set_pending(50).expect("pend 50");
    assert_eq!(gic.iar(None).expect("iar 50"), 50);
    gic.priority_drop(50).expect("drop 50");
    assert!(gic.is_active(50).expect("act 50"));
    gic.enable_irq(VGIC_MAINT_IRQ).expect("en maint");
    gic.enable_irq(33).expect("en 33");

    // First verify physical IRQ 33 routes to EL2 + 0x480 when at EL1 with IMO=1, DAIF.I=1.
    write_words(
        chip,
        vbar_el2 + 0x480,
        &[mrs_icc_iar1_x0, msr_icc_eoir1_x0, INSN_ISB],
    );
    write_words(chip, el1_code, &[INSN_NOP, INSN_NOP]);
    chip.el3_mut().expect("el3").current_el = ExceptionLevel::El1;
    set_r(chip, "currentel", 0x4);
    set_r(chip, "daif", DAIF_ALL);
    set_r(chip, "hcr_el2", HCR_IMO);
    chip.emu_mut().set_pc(Address::new(RAM, el1_code));
    gic.set_pending(33).expect("pend 33");
    let _ex = chip.run_instructions(3).expect("phys irq to el2");
    assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El2);
    assert_eq!(get_r(chip, "x0"), 33);
    assert!(!vmsa.lock().expect("vmsa").s2_enabled);

    // Now test masked vIRQ stays masked at EL1 when DAIF.I=1, then delivers when DAIF.I=0.
    write_words(
        chip,
        vbar_el1 + 0x280,
        &[
            mrs_icc_iar1_x0,
            msr_icc_pmr_x1,
            mrs_icc_pmr_x2,
            msr_icc_igrpen1_x1,
            mrs_icc_igrpen1_x2,
            msr_icc_igrpen1_x1,
            msr_icc_eoir1_x0,
            INSN_ISB,
        ],
    );
    chip.el3_mut().expect("el3").current_el = ExceptionLevel::El1;
    set_r(chip, "currentel", 0x4);
    set_r(chip, "spsel", 1);
    set_r(chip, "daif", DAIF_I);
    chip.emu_mut().set_pc(Address::new(RAM, el1_code));
    let _ex = chip.run_instructions(1).expect("masked virq");
    assert_eq!(chip.emu().pc().offset, el1_code + 4);

    set_r(chip, "daif", 0);
    set_r(chip, "x1", 0x30); // lowers VPMR below LR1 prio 0x40
    let _ex = chip.run_instructions(3).expect("virq ack + pmr");
    assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El1);
    assert_eq!(get_r(chip, "x0"), 42);
    assert_eq!(get_r(chip, "x2"), 0x30);
    set_r(chip, "x1", 0);
    let _ex = chip.run_instructions(2).expect("igrpen1=0");
    assert_eq!(get_r(chip, "x2"), 0);
    set_r(chip, "x1", 1);
    let _ex = chip.run_instructions(3).expect("igrpen1=1 + eoir + isb");
    // EOI on LR0 (EOI=1) raised maintenance PPI 25 and trapped straight to EL2 + 0x480!
    assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El2);
    assert_eq!(chip.emu().pc().offset, vbar_el2 + 0x480);

    // At EL2, inspect ICC_IAR1=25, ICH_MISR=1, ICH_EISR=1, clear LR0, and raise VPMR=0xf0.
    write_words(
        chip,
        vbar_el2 + 0x480,
        &[
            mrs_icc_iar1_x0,
            mrs_ich_misr_x1,
            mrs_ich_eisr_x2,
            msr_icc_eoir1_x0,
            msr_ich_lr0_x0,
            msr_ich_vmcr_x0,
            INSN_ISB,
        ],
    );
    let _ex = chip.run_instructions(4).expect("read maint");
    assert_eq!(get_r(chip, "x0"), u64::from(VGIC_MAINT_IRQ));
    assert_eq!(get_r(chip, "x1"), 1);
    assert_eq!(get_r(chip, "x2"), 1);
    set_r(chip, "x0", 0);
    let _ex = chip.run_instructions(1).expect("clear lr0");
    set_r(chip, "x0", (0xf0u64 << 24) | (1 << 1));
    let _ex = chip.run_instructions(2).expect("restore vmcr");
    assert!(!gic.is_pending(VGIC_MAINT_IRQ).expect("maint cleared"));

    // Return to EL1 to receive HW=1 vIRQ 50 and verify physical IRQ 50 gets deactivated.
    write_words(
        chip,
        vbar_el1 + 0x280,
        &[mrs_icc_iar1_x0, msr_icc_eoir1_x0, INSN_ISB],
    );
    chip.el3_mut().expect("el3").current_el = ExceptionLevel::El1;
    set_r(chip, "currentel", 0x4);
    set_r(chip, "daif", 0);
    chip.emu_mut().set_pc(Address::new(RAM, el1_code));
    let _ex = chip.run_instructions(3).expect("hw virq 50");
    assert_eq!(get_r(chip, "x0"), 50);
    assert!(!gic.is_active(50).expect("phys 50 deactivated"));

    // 3. HCR_EL2.FMO routes Group 0 FIQ to EL2 + 0x500; second FIQ after EOIR0 works directly.
    let mrs_icc_iar0_x0 = encode_mrs(3, 0, 12, 8, 0, 0);
    let msr_icc_eoir0_x0 = encode_msr(3, 0, 12, 8, 1, 0);
    write_words(chip, vbar_el2 + 0x500, &[mrs_icc_iar0_x0, msr_icc_eoir0_x0]);
    write_words(chip, vbar_el2 + 0x580, &[INSN_NOP]);
    write_words(chip, vbar_el1 + 0x380, &[INSN_NOP]);
    gic.set_group(34, IrqGroup::Group0).expect("grp0");
    gic.enable_irq(34).expect("en 34");
    gic.set_pending(34).expect("pend 34");
    set_r(chip, "hcr_el2", HCR_FMO);
    set_r(chip, "daif", DAIF_ALL);
    chip.emu_mut().set_pc(Address::new(RAM, el1_code));
    assert!(chip.inject_a64_fiq());
    assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El2);
    assert_eq!(chip.emu().pc().offset, vbar_el2 + 0x500);
    let _ex = chip.run_instructions(2).expect("ack+eoi0");
    assert_eq!(get_r(chip, "x0"), 34);
    gic.set_pending(34).expect("pend 34 again");
    chip.el3_mut().expect("el3").current_el = ExceptionLevel::El1;
    chip.emu_mut().set_pc(Address::new(RAM, el1_code));
    assert!(chip.inject_a64_fiq(), "direct inject_a64_fiq drains EOIR0");
    assert_eq!(chip.emu().pc().offset, vbar_el2 + 0x500);

    chip.el3_mut().expect("el3").current_el = ExceptionLevel::El1;
    set_r(chip, "hcr_el2", HCR_AMO);
    set_r(chip, "daif", DAIF_ALL);
    chip.emu_mut().set_pc(Address::new(RAM, el1_code));
    assert!(chip.inject_a64_serror(0x12));
    assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El2);
    assert_eq!(chip.emu().pc().offset, vbar_el2 + 0x580);
    assert_eq!(get_r(chip, "esr_el2") >> 26, 0x2f);
}

#[test]
fn timers_cntvoff_el2_and_cnthp_el2_ppi26() {
    let (mut m, _vmsa, gic) = new_hv_machine(ExceptionLevel::El1);
    let chip = m.chip_mut(ChipId(0)).expect("chip");
    let code = 0x4005_0000;
    let mrs_cntpct_x0 = encode_mrs(3, 3, 14, 0, 1, 0);
    let mrs_cntvct_x1 = encode_mrs(3, 3, 14, 0, 2, 1);
    write_words(chip, code, &[mrs_cntpct_x0, mrs_cntvct_x1, mrs_cntvct_x1]);

    chip.emu_mut().cpu_mut().icount = 2000;
    set_r(chip, "cntvoff_el2", 1000);
    chip.emu_mut().set_pc(Address::new(RAM, code));
    let _ex = chip.run_instructions(2).expect("read counters");
    let phys_r = get_r(chip, "x0");
    assert_eq!(get_r(chip, "x1"), phys_r + 1 - 1000);

    // Per ARMv8-A, CNTVCT_EL0 subtracts CNTVOFF_EL2 uniformly at EL0, EL1, and EL2.
    chip.el3_mut().expect("el3").current_el = ExceptionLevel::El2;
    set_r(chip, "currentel", 0x8);
    let _ex = chip.run_instructions(1).expect("read cntvct el2");
    assert_eq!(get_r(chip, "x1"), phys_r + 2 - 1000);

    // Virtual timer uses phys - cntvoff; EL2 physical timer (PPI 26) uses phys directly.
    chip.el3_mut().expect("el3").current_el = ExceptionLevel::El1;
    set_r(chip, "currentel", 0x4);
    set_r(chip, "cntvoff_el2", 1000);
    set_r(chip, "cntv_cval_el0", 500);
    set_r(chip, "cntv_ctl_el0", 1);
    set_r(chip, "cnthp_cval_el2", 2500);
    set_r(chip, "cnthp_ctl_el2", 1);
    set_r(chip, "cntv_cval_el0", 2000);
    // At phys = 2500: virt = 1500 < 2000 (no PPI 27), phys = 2500 >= 2500 (PPI 26 fires).
    chip.emu_mut().cpu_mut().icount = 2500;
    chip.tick_platform(gndli_system::SimTime::from_ns(0));
    assert_eq!(get_r(chip, "cntpct_el0"), 2500);
    assert_eq!(get_r(chip, "cntvct_el0"), 1500);
    assert!(!gic.is_pending(aarch64_virt_map::TIMER_IRQ).expect("ppi27"));
    assert!(gic.is_pending(26).expect("ppi26"));
    assert_ne!(get_r(chip, "cnthp_ctl_el2") & (1 << 2), 0);

    // At phys = 3000: virt = 2000 >= 2000 (PPI 27 fires); masking cnthp clears PPI 26.
    set_r(chip, "cnthp_ctl_el2", 3);
    chip.emu_mut().cpu_mut().icount = 3000;
    chip.tick_platform(gndli_system::SimTime::from_ns(0));
    assert!(gic.is_pending(aarch64_virt_map::TIMER_IRQ).expect("ppi27"));
    assert!(!gic.is_pending(26).expect("ppi26 masked"));

    // Wrapped CNTVOFF_EL2 > phys_ticks must wrap cntvct_el0 without poisoning cnthp.
    set_r(chip, "cntvoff_el2", 5000);
    set_r(chip, "cntv_ctl_el0", 0);
    set_r(chip, "cnthp_cval_el2", 4000);
    set_r(chip, "cnthp_ctl_el2", 1);
    chip.emu_mut().cpu_mut().icount = 100;
    chip.tick_platform(gndli_system::SimTime::from_ns(0));
    assert_eq!(get_r(chip, "cntvct_el0"), 100u64.wrapping_sub(5000));
    assert!(!gic.is_pending(26).expect("ppi26 not poisoned"));
}

#[test]
fn at_instructions_populate_par_el1_success_and_faults() {
    let (mut m, _vmsa, _gic) = new_hv_machine(ExceptionLevel::El2);
    let chip = m.chip_mut(ChipId(0)).expect("chip");
    let s1 = [0x4001_0000, 0x4001_1000, 0x4001_2000, 0x4001_3000];
    let s2 = [0x4001_4000, 0x4001_5000, 0x4001_6000, 0x4001_7000];
    let s1_el2 = [0x4001_8000, 0x4001_9000, 0x4001_a000, 0x4001_b000];

    let va_rw = 0x0000_0000_0000_2000;
    let va_ro_user = 0x0000_0000_0000_3000;
    let va_unmap_s2 = 0x0000_0000_0000_4000;
    let va_unmap_s1 = 0x0000_0000_0000_5000;
    let ipa_rw = 0x0000_0000_4002_0000;
    let pa_rw = 0x0000_0000_4009_0000;
    let ipa_ro_user = 0x0000_0000_4002_1000;
    let ipa_unmap = 0x0000_0000_4002_2000;
    let pa_el2 = 0x0000_0000_400a_0000;

    map_4k_page(
        chip,
        s1,
        va_rw,
        ipa_rw | DESC_PAGE | S1_AP_RW_EL1 | S1_SH_INNER | S1_ATTR_IDX2,
    );
    map_4k_page(chip, s1, va_ro_user, ipa_ro_user | DESC_PAGE | S1_AP_RO_ALL);
    map_4k_page(chip, s1, va_unmap_s2, ipa_unmap | DESC_PAGE | S1_AP_RW_EL1);
    for tbl in s1 {
        map_4k_page(chip, s2, tbl, tbl | DESC_PAGE | S2_AP_RW);
    }
    map_4k_page(chip, s2, ipa_rw, pa_rw | DESC_PAGE | S2_AP_RW);
    map_4k_page(chip, s1_el2, va_rw, pa_el2 | DESC_PAGE | S1_AP_RW_EL1);

    let tcr = encode_tcr_el1(T0SZ_48, Granule::Kb4, T0SZ_48, Granule::Kb4) | TCR_EPD1;
    set_r(chip, "sctlr_el1", 1);
    set_r(chip, "tcr_el1", tcr);
    set_r(chip, "ttbr0_el1", s1[0]);
    set_r(chip, "mair_el1", 0xaa_u64 << 16); // AttrIndx 2 = 0xaa
    set_r(chip, "sctlr_el2", 1);
    set_r(chip, "tcr_el2", tcr);
    set_r(chip, "ttbr0_el2", s1_el2[0]);
    set_r(chip, "mair_el2", 0x44);
    set_r(chip, "hcr_el2", HCR_VM);
    set_r(chip, "vttbr_el2", s2[0]);
    set_r(
        chip,
        "vtcr_el2",
        encode_vtcr_el2(T0SZ_48, Granule::Kb4, SL0_L0_4K),
    );

    let code_va = 0x0000_0000_0000_6000;
    let code_pa = 0x4005_0000;
    map_4k_page(chip, s1_el2, code_va, code_pa | DESC_PAGE | S1_AP_RW_EL1);
    write_words(
        chip,
        code_pa,
        &[
            INSN_AT_S1E1R_X0,
            INSN_AT_S12E1R_X0,
            INSN_AT_S12E1W_X0,
            INSN_AT_S1E1W_X0,
            INSN_AT_S1E0R_X0,
            INSN_AT_S1E0W_X0,
            INSN_AT_S1E2R_X0,
            INSN_AT_S12E1R_X0,
            INSN_AT_S1E1R_X0,
            INSN_AT_S1E1R_X0,
            INSN_AT_S1E1RP_X0,
            INSN_AT_S12E0R_X0,
            INSN_AT_S1E3R_X0,
            INSN_AT_S12E1R_X0,
        ],
    );
    chip.emu_mut().set_pc(Address::new(RAM, code_va));

    set_r(chip, "x0", va_rw + 0x345);
    let _ex = chip.run_instructions(1).expect("s1e1r");
    let par = get_r(chip, "par_el1");
    assert_eq!(par & 1, 0);
    assert_eq!(par & 0x000f_ffff_ffff_f000, ipa_rw);
    assert_eq!((par >> 7) & 3, 0b11);
    assert_eq!(par >> 56, 0xaa);

    let _ex = chip.run_instructions(1).expect("s12e1r");
    assert_eq!(get_r(chip, "par_el1") & 0x000f_ffff_ffff_f000, pa_rw);

    let _ex = chip.run_instructions(1).expect("s12e1w");
    assert_eq!(get_r(chip, "par_el1") & 1, 0);

    set_r(chip, "x0", va_ro_user);
    let _ex = chip.run_instructions(1).expect("s1e1w perm fault");
    let p_ro = get_r(chip, "par_el1");
    assert_eq!(p_ro & 1, 1);
    assert_eq!((p_ro >> 1) & 0x3f, 0x0f);
    assert_eq!((p_ro >> 9) & 1, 0);

    let _ex = chip.run_instructions(1).expect("s1e0r ok");
    assert_eq!(get_r(chip, "par_el1") & 1, 0);

    let _ex = chip.run_instructions(1).expect("s1e0w fault");
    assert_eq!(get_r(chip, "par_el1") & 1, 1);

    set_r(chip, "x0", va_rw);
    let _ex = chip.run_instructions(1).expect("s1e2r");
    let p_el2 = get_r(chip, "par_el1");
    assert_eq!(p_el2 & 0x000f_ffff_ffff_f000, pa_el2);
    assert_eq!(p_el2 >> 56, 0x44);

    set_r(chip, "x0", va_unmap_s2);
    let _ex = chip.run_instructions(1).expect("s12e1r s2 fault");
    let p_s2 = get_r(chip, "par_el1");
    assert_eq!(p_s2 & 1, 1);
    assert_eq!((p_s2 >> 1) & 0x3f, 0x07);
    assert_eq!((p_s2 >> 8) & 1, 0);
    assert_eq!((p_s2 >> 9) & 1, 1);

    set_r(chip, "x0", va_unmap_s1);
    let _ex = chip.run_instructions(1).expect("s1e1r unmap");
    assert_eq!(get_r(chip, "par_el1") & 1, 1);

    set_r(chip, "pan", 1);
    set_r(chip, "x0", va_ro_user);
    let _ex = chip.run_instructions(1).expect("s1e1r ignores pan");
    assert_eq!(get_r(chip, "par_el1") & 1, 0);
    let _ex = chip.run_instructions(1).expect("s1e1rp enforces pan");
    assert_eq!((get_r(chip, "par_el1") >> 1) & 0x3f, 0x0f);

    // AT_S12E0R with HCR_EL2.TGE=1 suppresses Stage-2 (returns IPA, not S2 fault).
    set_r(chip, "hcr_el2", HCR_VM | HCR_TGE);
    set_r(chip, "x0", va_ro_user);
    let _ex = chip.run_instructions(1).expect("s12e0r tge");
    assert_eq!(get_r(chip, "par_el1") & 1, 0);
    assert_eq!(get_r(chip, "par_el1") & 0x000f_ffff_ffff_f000, ipa_ro_user);
    set_r(chip, "hcr_el2", HCR_VM);

    // Unsupported AT_S1E3R fails closed (PAR_EL1.F = 1), never fake PA 0.
    let _ex = chip.run_instructions(1).expect("s1e3r fault");
    assert_eq!(get_r(chip, "par_el1") & 1, 1);

    // Unmap S1 L3 table in Stage-2 to trigger S1PTW (PTW=1, S=1).
    let i3 = (s1[3] >> 12) & 0x1ff;
    write_u64_le(chip, s2[3] + i3 * 8, 0);
    set_r(chip, "x0", va_rw);
    let _ex = chip.run_instructions(1).expect("s12e1r s1ptw");
    let p_ptw = get_r(chip, "par_el1");
    assert_eq!(p_ptw & 1, 1);
    assert_eq!((p_ptw >> 8) & 1, 1);
    assert_eq!((p_ptw >> 9) & 1, 1);
}

#[test]
fn pstate_pan_blocks_el1_data_access_to_user_pages() {
    let mut mem = SparsePhysMem::default();
    let [l0, l1, l2, l3] = [0x1000, 0x2000, 0x3000, 0x4000];
    let map = |m: &mut SparsePhysMem, va: u64, desc: u64| {
        m.write_phys(
            l0 + ((va >> 39) & 0x1ff) * 8,
            &(l1 | DESC_TBL).to_le_bytes(),
        )
        .expect("l0");
        m.write_phys(
            l1 + ((va >> 30) & 0x1ff) * 8,
            &(l2 | DESC_TBL).to_le_bytes(),
        )
        .expect("l1");
        m.write_phys(
            l2 + ((va >> 21) & 0x1ff) * 8,
            &(l3 | DESC_TBL).to_le_bytes(),
        )
        .expect("l2");
        m.write_phys(l3 + ((va >> 12) & 0x1ff) * 8, &desc.to_le_bytes())
            .expect("l3");
    };
    map(&mut mem, 0x1000, 0x1_0000 | DESC_PAGE | S1_AP_RW_ALL);
    map(&mut mem, 0x2000, 0x2_0000 | DESC_PAGE | S1_AP_RO_ALL);
    map(&mut mem, 0x3000, 0x3_0000 | DESC_PAGE | S1_AP_RW_EL1);

    let mut vmsa = Aarch64Vmsa::new();
    vmsa.configure_stage1(l0, T0SZ_48, Granule::Kb4);
    let req = |va, kind, el| TranslateRequest {
        vaddr: va,
        kind,
        priv_level: el,
        security: SecurityState::NonSecure,
    };
    assert!(
        vmsa.translate(req(0x1000, AccessKind::Read, 1), &mut mem)
            .is_ok()
    );
    vmsa.pan = true;
    // Cached TLB hit on AP=RW_ALL must now fault at EL1 for Read and Write.
    let err = vmsa
        .translate(req(0x1000, AccessKind::Read, 1), &mut mem)
        .expect_err("pan read");
    assert_eq!(err.kind, TranslationFaultKind::PermissionDenied);
    assert!(
        vmsa.translate(req(0x1000, AccessKind::Write, 1), &mut mem)
            .is_err()
    );
    assert!(
        vmsa.translate(req(0x2000, AccessKind::Read, 1), &mut mem)
            .is_err()
    );
    // EL1 exec on EL0-RO, EL1 RW on EL1-only, and EL0 accesses stay permitted.
    assert!(
        vmsa.translate(req(0x2000, AccessKind::Exec, 1), &mut mem)
            .is_ok()
    );
    assert!(
        vmsa.translate(req(0x3000, AccessKind::Write, 1), &mut mem)
            .is_ok()
    );
    assert!(
        vmsa.translate(req(0x1000, AccessKind::Write, 0), &mut mem)
            .is_ok()
    );
}

#[test]
fn boot_smp_typed_world_spec_and_kmemleak_endian_va() {
    // 1. SMP DTB generation via load_aarch64_linux_smp.
    let mut m = aarch64_virt_el2_with_ram(HvDec::new(Endianness::Little), 0x0100_0000).expect("m");
    let info = load_aarch64_linux_smp(
        &mut m,
        &[0u8; 64],
        "console=ttyAMA0",
        None,
        PhysRange {
            base: aarch64_virt_map::RAM_BASE,
            size: 0x0100_0000,
        },
        true,
        4,
    )
    .expect("load smp");
    let dtb_addr = info.boot_param_addr.expect("dtb");
    let mut hdr = [0u8; 8];
    m.chip(ChipId(0))
        .expect("c")
        .read_phys(dtb_addr, &mut hdr)
        .expect("hdr");
    let dtb_len = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    let mut dtb = vec![0u8; dtb_len];
    m.chip(ChipId(0))
        .expect("c")
        .read_phys(dtb_addr, &mut dtb)
        .expect("dtb");
    for label in [b"cpu@0\0", b"cpu@1\0", b"cpu@2\0", b"cpu@3\0"] {
        assert!(dtb.windows(label.len()).any(|w| w == label));
    }
    assert!(!dtb.windows(6).any(|w| w == b"cpu@4\0"));

    // 2. Typed WorldSpec TOML/JSON + optional ChipSpec loader fields.
    let _cfg_val = DeviceConfigValue::Int(7);
    let toml_text = r#"
[[machines]]
name = "vm0"
[[machines.chips]]
id = 0
name = "cpu0"
isa = "AARCH64:LE:64:v8A"
kernel = "/boot/Image"
initrd = "/boot/initrd.cpio"
cmdline = "console=ttyAMA0"
dtb = "/boot/virt.dtb"
image = "/boot/fw.bin"
"#;
    let spec = WorldSpec::from_toml(toml_text).expect("toml");
    let cs = &spec.machines[0].chips[0];
    assert_eq!(cs.kernel.as_deref(), Some("/boot/Image"));
    assert_eq!(cs.initrd.as_deref(), Some("/boot/initrd.cpio"));
    assert_eq!(cs.cmdline.as_deref(), Some("console=ttyAMA0"));
    assert_eq!(cs.dtb.as_deref(), Some("/boot/virt.dtb"));
    assert_eq!(cs.image.as_deref(), Some("/boot/fw.bin"));
    let json = spec.to_json().expect("json");
    assert_eq!(WorldSpec::from_json(&json).expect("rt"), spec);
    for bad in [
        "quantum_ps = nan\n",
        "quantum_ps = inf\n",
        "quantum_ps = 2026-01-01\n",
    ] {
        assert!(WorldSpec::from_toml(bad).is_err());
    }
    // Deep nesting rejected during Deserialize before stack overflow.
    let deep_json = format!("{}0{}", "[".repeat(300), "]".repeat(300));
    assert!(serde_json::from_str::<DeviceConfigValue>(&deep_json).is_err());

    // 3. KmemleakTracker big-endian pointer scan + VA-to-PA translator.
    let mut mmu = SoftMmu::new();
    mmu.map_range(
        Address::new(RAM, 0x10_0000),
        PAGE_SIZE * 2,
        PagePerm::RW | PagePerm::INIT,
    )
    .expect("map");
    mmu.write_phys_raw(
        Address::new(RAM, 0x10_0000),
        &0xffff_0000_0000_1200u64.to_be_bytes(),
    )
    .expect("w");
    let mut km = KmemleakTracker::with_endian(8, Endianness::Big);
    assert_eq!(km.endian(), Endianness::Big);
    km.add_root(0xffff_0000_0000_0000, 16);
    assert!(km.alloc(0xffff_0000_0000_1200, 64, 0x100, 1));
    assert!(km.alloc(0xffff_0000_0000_2000, 64, 0x200, 1));
    let rep = km.scan_with_va_translator(&mmu, RAM, &[], |va| {
        if (va & !0xfff) == 0xffff_0000_0000_0000 {
            Some(0x10_0000 | (va & 0xfff))
        } else {
            None
        }
    });
    assert_eq!(rep.reachable_count, 1);
    assert_eq!(rep.leaks.len(), 1);
    assert_eq!(rep.leaks[0].addr, 0xffff_0000_0000_2000);

    // Little-endian tracker must not recognize the big-endian pointer.
    let mut km_le = KmemleakTracker::new(8);
    km_le.add_root(0xffff_0000_0000_0000, 16);
    assert!(km_le.alloc(0xffff_0000_0000_1200, 64, 0x100, 1));
    let rep_le = km_le.scan_with_va_translator(&mmu, RAM, &[], |va| Some(0x10_0000 | (va & 0xfff)));
    assert_eq!(rep_le.reachable_count, 0);

    // Big-endian Chip::scan_kmemleak respects ISA endianness (and 4-byte BE pointers).
    let mut be_chip = Chip::new(
        ChipConfig::new(ChipId(0), "be"),
        HvDec::new(Endianness::Big),
    )
    .expect("be");
    be_chip
        .map_ram(0x1000, PAGE_SIZE, PagePerm::RW | PagePerm::INIT)
        .expect("ram");
    be_chip
        .load_phys(0x1000, &0x1200u32.to_be_bytes())
        .expect("w32");
    let mut km4 = KmemleakTracker::new(4);
    km4.add_root(0x1000, 8);
    assert!(km4.alloc(0x1200, 16, 0x10, 1));
    assert_eq!(be_chip.scan_kmemleak(&km4, &[]).reachable_count, 1);

    // Silence unused-constant warning for Aarch64El3 import (also check direct virtual scan).
    let _el3 = Aarch64El3::new(ExceptionLevel::El1, SecurityState::NonSecure);
    assert_eq!(be_chip.scan_kmemleak_virtual(&km4, &[]).reachable_count, 1);
}
