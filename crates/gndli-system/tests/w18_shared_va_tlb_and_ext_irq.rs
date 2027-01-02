// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline tests for paged `SharedRamRegion` VA TLB + JIT inline `NativeTlb` fast paths and
//! custom-controller AArch64 external `IRQ`/`FIQ` + Generic Timer status APIs.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::SharedRamRegion;
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};
use gndli_system::{
    A64GenericTimerPending, A64PermIndexLayout, A64Stage1PermIndirection, Aarch64VaTranslator,
    Aarch64Vmsa, AccessKind, AddressTranslator, Chip, ChipConfig, ChipId, ChipTranslator, PhysMem,
    SecurityState, SparsePhysMem, Stage1PermEntry, SysExit, TranslateRequest,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);

const UID_HALT: u32 = 0;
const UID_WFI: u32 = 1;
const UID_UNK_SYSREG_READ: u32 = 2;
const UID_UNK_SYSREG_WRITE: u32 = 3;
const UID_WFE: u32 = 4;

const DRAM_BASE: u64 = 0x4000_0000;
const DRAM_SIZE: u64 = 0x0010_0000;
const L0_PA: u64 = DRAM_BASE;
const L1_PA: u64 = DRAM_BASE + 0x1000;
const L2_PA: u64 = DRAM_BASE + 0x2000;
const L3_PA: u64 = DRAM_BASE + 0x3000;
const CODE_PA: u64 = DRAM_BASE + 0x4000;
const DATA_A_PA: u64 = DRAM_BASE + 0x5000;
const DATA_B_PA: u64 = DRAM_BASE + 0x6000;
const CODE_VA: u64 = 0x0000_0000_0010_0000;
const DATA_VA: u64 = 0x0000_0000_0010_1000;
const VBAR_VA: u64 = 0x0000_0000_0020_0000;

/// TCR_EL1 for 4 KiB TTBR0 granule, 48-bit VA (`T0SZ = 16`, `TG0 = 0b00`).
const TCR_4K_48B: u64 = 16;
const DESC_TABLE: u64 = 0x3;
const DESC_PAGE_RWX: u64 = (1 << 10) | 0x3;

/// Custom 4-byte opcodes for `SharedVaTestDecoder`:
/// - `1`: `*(u64*)x1 = x0`
/// - `2`: `x0 = *(u64*)x1`
/// - `3`: `x0 = x0 + 1`
/// - `4`: `x2 = x2 - 1; if x2 != 0 goto pc - 12` (loops over 3 preceding insns)
/// - `5`: `x0 = 0xCAFE_BABE`
/// - `6`: `x0 = 0xDEAD_BEEF`
/// - `7`: `wfi`
/// - `0xff`: `halt`
const OP_STORE_X0_AT_X1: u32 = 1;
const OP_LOAD_X0_FROM_X1: u32 = 2;
const OP_INC_X0: u32 = 3;
const OP_DEC_X2_BNE_BACK3: u32 = 4;
const OP_MOV_X0_CAFE: u32 = 5;
const OP_MOV_X0_DEAD: u32 = 6;
const OP_WFI: u32 = 7;
const OP_MRS_PAN_X0: u32 = 8;
const OP_MSR_PAN_X0: u32 = 9;
const OP_WFE: u32 = 10;
const OP_HALT: u32 = 0xff;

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

fn test_a64_isa() -> IsaInfo {
    let reg_names = [
        ("x0", 8u32),
        ("x1", 8),
        ("x2", 8),
        ("sp", 8),
        ("sp_el0", 8),
        ("sp_el1", 8),
        ("pc", 8),
        ("currentel", 8),
        ("spsel", 8),
        ("daif", 8),
        ("pan", 8),
        ("NG", 1),
        ("ZR", 1),
        ("CY", 1),
        ("OV", 1),
        ("vbar_el1", 8),
        ("elr_el1", 8),
        ("spsr_el1", 8),
        ("esr_el1", 8),
        ("hcr_el2", 8),
        ("vbar_el2", 8),
        ("sctlr_el1", 8),
        ("tcr_el1", 8),
        ("ttbr0_el1", 8),
        ("ttbr1_el1", 8),
        ("cntpct_el0", 8),
        ("cntvct_el0", 8),
        ("cntp_ctl_el0", 8),
        ("cntp_cval_el0", 8),
        ("cntp_tval_el0", 8),
        ("cntv_ctl_el0", 8),
        ("cntv_cval_el0", 8),
        ("cntv_tval_el0", 8),
    ];
    let mut defs = Vec::with_capacity(reg_names.len());
    let mut off = 0u64;
    for (name, size) in reg_names {
        defs.push(RegisterDef {
            name: name.into(),
            offset: off,
            size,
        });
        off += 8;
    }
    IsaInfo {
        language_id: "test:aarch64-shared-va-ext-irq".into(),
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
        registers: RegisterMap::new(REG, defs),
        context_fields: Vec::new(),
        user_ops: vec![
            "halt".into(),
            "WaitForInterrupt".into(),
            "UnkSytemRegRead".into(),
            "UnkSytemRegWrite".into(),
            "WaitForEvent".into(),
        ],
        program_counter: Some("pc".into()),
        stack_pointer: Some("sp".into()),
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        max_inst_len: 4,
        unique_base: 0x1000,
        unique_mask: 0xffff,
    }
}

struct SharedVaTestDecoder {
    isa: IsaInfo,
}

impl SharedVaTestDecoder {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            isa: test_a64_isa(),
        })
    }
}

impl Decoder for SharedVaTestDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.isa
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
        if bytes.len() < 4 {
            return Err(SleighError::Decode {
                addr,
                detail: "short".into(),
            });
        }
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let x0 = vn_reg(0, 8);
        let x1 = vn_reg(8, 8);
        let x2 = vn_reg(16, 8);
        let tmp = vn_reg(0x1000, 1);
        let ops = match word {
            OP_STORE_X0_AT_X1 => vec![PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![vn_const(0, 4), x1, x0],
                target_space: Some(RAM),
                user_op: None,
            }],
            OP_LOAD_X0_FROM_X1 => vec![PcodeInst {
                op: PcodeOp::Load,
                output: Some(x0),
                inputs: vec![vn_const(0, 4), x1],
                target_space: Some(RAM),
                user_op: None,
            }],
            OP_INC_X0 => vec![PcodeInst {
                op: PcodeOp::IntAdd,
                output: Some(x0),
                inputs: vec![x0, vn_const(1, 8)],
                target_space: None,
                user_op: None,
            }],
            OP_DEC_X2_BNE_BACK3 => vec![
                PcodeInst {
                    op: PcodeOp::IntSub,
                    output: Some(x2),
                    inputs: vec![x2, vn_const(1, 8)],
                    target_space: None,
                    user_op: None,
                },
                PcodeInst {
                    op: PcodeOp::IntNotEqual,
                    output: Some(tmp),
                    inputs: vec![x2, vn_const(0, 8)],
                    target_space: None,
                    user_op: None,
                },
                PcodeInst {
                    op: PcodeOp::CBranch,
                    output: None,
                    inputs: vec![
                        Varnode {
                            space: RAM,
                            offset: addr.offset.wrapping_sub(12),
                            size: 8,
                        },
                        tmp,
                    ],
                    target_space: None,
                    user_op: None,
                },
            ],
            OP_MOV_X0_CAFE => vec![PcodeInst {
                op: PcodeOp::Copy,
                output: Some(x0),
                inputs: vec![vn_const(0xCAFE_BABE, 8)],
                target_space: None,
                user_op: None,
            }],
            OP_MOV_X0_DEAD => vec![PcodeInst {
                op: PcodeOp::Copy,
                output: Some(x0),
                inputs: vec![vn_const(0xDEAD_BEEF, 8)],
                target_space: None,
                user_op: None,
            }],
            OP_WFI => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![vn_const(u64::from(UID_WFI), 4)],
                target_space: None,
                user_op: None,
            }],
            OP_MRS_PAN_X0 => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: Some(x0),
                inputs: vec![
                    vn_const(u64::from(UID_UNK_SYSREG_READ), 4),
                    vn_const(3, 1),
                    vn_const(0, 1),
                    vn_const(4, 1),
                    vn_const(2, 1),
                    vn_const(3, 1),
                ],
                target_space: None,
                user_op: None,
            }],
            OP_MSR_PAN_X0 => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![
                    vn_const(u64::from(UID_UNK_SYSREG_WRITE), 4),
                    vn_const(3, 1),
                    vn_const(0, 1),
                    vn_const(4, 1),
                    vn_const(2, 1),
                    vn_const(3, 1),
                    x0,
                ],
                target_space: None,
                user_op: None,
            }],
            OP_WFE => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![vn_const(u64::from(UID_WFE), 4)],
                target_space: None,
                user_op: None,
            }],
            OP_HALT => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![vn_const(u64::from(UID_HALT), 4)],
                target_space: None,
                user_op: None,
            }],
            _ => Vec::new(),
        };
        Ok(DecodedInst {
            addr,
            len: 4,
            mnemonic: format!("op_{word:02x}"),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

fn write_dram_u64(dram: &SharedRamRegion, paddr: u64, val: u64) {
    let off = paddr - DRAM_BASE;
    dram.write_bytes_raw(off, &val.to_le_bytes())
        .expect("dram write u64");
}

fn write_dram_insns(dram: &SharedRamRegion, paddr: u64, words: &[u32]) {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    dram.write_bytes_raw(paddr - DRAM_BASE, &bytes)
        .expect("dram write insns");
}

fn build_paged_shared_ram_chip(use_jit: bool) -> (Chip, SharedRamRegion) {
    let dram = SharedRamRegion::new(DRAM_SIZE);
    // 4-level 4 KiB page tables inside SharedRamRegion:
    // CODE_VA (0x10_0000) -> CODE_PA, DATA_VA (0x10_1000) -> DATA_A_PA.
    let l0_idx = (CODE_VA >> 39) & 0x1ff;
    let l1_idx = (CODE_VA >> 30) & 0x1ff;
    let l2_idx = (CODE_VA >> 21) & 0x1ff;
    let code_l3_idx = (CODE_VA >> 12) & 0x1ff;
    let data_l3_idx = (DATA_VA >> 12) & 0x1ff;
    write_dram_u64(&dram, L0_PA + l0_idx * 8, L1_PA | DESC_TABLE);
    write_dram_u64(&dram, L1_PA + l1_idx * 8, L2_PA | DESC_TABLE);
    write_dram_u64(&dram, L2_PA + l2_idx * 8, L3_PA | DESC_TABLE);
    write_dram_u64(&dram, L3_PA + code_l3_idx * 8, CODE_PA | DESC_PAGE_RWX);
    write_dram_u64(&dram, L3_PA + data_l3_idx * 8, DATA_A_PA | DESC_PAGE_RWX);

    let mut cfg = ChipConfig::new(ChipId(0), "a64-shared-va");
    cfg.use_jit = use_jit;
    let mut chip = Chip::new(cfg, SharedVaTestDecoder::new()).expect("chip");
    chip.attach_shared_ram(DRAM_BASE, dram.clone())
        .expect("attach dram");

    let mut vmsa = Aarch64Vmsa::new();
    vmsa.s1_enabled = true;
    vmsa.ttbr0_el1 = L0_PA;
    vmsa.tcr_el1 = TCR_4K_48B;
    chip.set_translator(Some(ChipTranslator::Aarch64(Arc::new(
        Aarch64VaTranslator::new(Arc::new(Mutex::new(vmsa))),
    ))));
    chip.set_auto_sync_paging(true);
    chip.emu_mut().set_reg("sctlr_el1", 1).expect("sctlr");
    chip.emu_mut()
        .set_reg("tcr_el1", u128::from(TCR_4K_48B))
        .expect("tcr");
    chip.emu_mut()
        .set_reg("ttbr0_el1", u128::from(L0_PA))
        .expect("ttbr0");
    chip.emu_mut().set_reg("currentel", 0x4).expect("el1");
    chip.emu_mut().set_reg("spsel", 1).expect("spsel");
    chip.emu_mut().set_reg("daif", 0x3c0).expect("daif");
    chip.emu_mut()
        .set_reg("vbar_el1", u128::from(VBAR_VA))
        .expect("vbar");
    chip.emu_mut().set_pc(Address::new(RAM, CODE_VA));
    (chip, dram)
}

#[test]
fn paged_shared_ram_jit_tlb_hits_remap_and_smc_coherent() {
    let (mut chip, dram) = build_paged_shared_ram_chip(true);

    // Loop: load *(u64*)x1 -> x0; x0 += 1; *(u64*)x1 = x0; x2 -= 1; bne loop; halt
    write_dram_insns(
        &dram,
        CODE_PA,
        &[
            OP_LOAD_X0_FROM_X1,
            OP_INC_X0,
            OP_STORE_X0_AT_X1,
            OP_DEC_X2_BNE_BACK3,
            OP_HALT,
        ],
    );
    write_dram_u64(&dram, DATA_A_PA, 10);
    write_dram_u64(&dram, DATA_B_PA, 500);

    chip.emu_mut()
        .set_reg("x1", u128::from(DATA_VA))
        .expect("x1");
    chip.emu_mut().set_reg("x2", 200).expect("x2");
    let exit = chip.run_instructions(10_000).expect("run 1");
    assert_eq!(exit, SysExit::Halted);
    assert_eq!(chip.emu().get_reg("x0").expect("x0"), 210);
    let mut raw = [0u8; 8];
    dram.read_bytes_raw(DATA_A_PA - DRAM_BASE, &mut raw)
        .expect("read A");
    assert_eq!(u64::from_le_bytes(raw), 210);

    // Remap DATA_VA -> DATA_B_PA inside the page table and flush TLBs; JIT + shared_va_tlb
    // must immediately observe DATA_B_PA (500) rather than stale DATA_A_PA (210).
    let data_l3_idx = (DATA_VA >> 12) & 0x1ff;
    write_dram_u64(&dram, L3_PA + data_l3_idx * 8, DATA_B_PA | DESC_PAGE_RWX);
    chip.flush_all_tlbs().expect("flush_all_tlbs");

    chip.set_halted(false);
    chip.emu_mut().set_pc(Address::new(RAM, CODE_VA));
    chip.emu_mut().set_reg("x2", 5).expect("x2");
    let exit2 = chip.run_instructions(1_000).expect("run 2");
    assert_eq!(exit2, SysExit::Halted);
    assert_eq!(chip.emu().get_reg("x0").expect("x0"), 505);
    dram.read_bytes_raw(DATA_B_PA - DRAM_BASE, &mut raw)
        .expect("read B");
    assert_eq!(u64::from_le_bytes(raw), 505);

    // Self-modifying code through a paged SharedRamRegion VA: overwrite CODE_VA + 0x100
    // (previously OP_MOV_X0_CAFE) with OP_MOV_X0_DEAD from guest JIT execution, then execute it.
    let smc_va = CODE_VA + 0x100;
    let smc_pa = CODE_PA + 0x100;
    write_dram_insns(&dram, smc_pa, &[OP_MOV_X0_CAFE, OP_HALT]);
    chip.set_halted(false);
    chip.emu_mut().set_pc(Address::new(RAM, smc_va));
    assert_eq!(
        chip.run_instructions(100).expect("smc pre"),
        SysExit::Halted
    );
    assert_eq!(chip.emu().get_reg("x0").expect("x0"), 0xCAFE_BABE);

    // Guest store to smc_va writes [OP_MOV_X0_DEAD, OP_HALT] as a single u64, then jumps into smc_va.
    let writer_va = CODE_VA + 0x200;
    let writer_pa = CODE_PA + 0x200;
    write_dram_insns(&dram, writer_pa, &[OP_STORE_X0_AT_X1, OP_HALT]);
    let patched_pair = u64::from(OP_MOV_X0_DEAD) | (u64::from(OP_HALT) << 32);
    chip.set_halted(false);
    chip.emu_mut()
        .set_reg("x0", u128::from(patched_pair))
        .expect("x0");
    chip.emu_mut()
        .set_reg("x1", u128::from(smc_va))
        .expect("x1");
    chip.emu_mut().set_pc(Address::new(RAM, writer_va));
    assert_eq!(
        chip.run_instructions(100).expect("smc write"),
        SysExit::Halted
    );

    chip.set_halted(false);
    chip.emu_mut().set_pc(Address::new(RAM, smc_va));
    assert_eq!(
        chip.run_instructions(100).expect("smc post"),
        SysExit::Halted
    );
    assert_eq!(chip.emu().get_reg("x0").expect("x0"), 0xDEAD_BEEF);
}

#[test]
fn external_a64_irq_fiq_and_generic_timer_pending_without_gic() {
    let (mut chip, dram) = build_paged_shared_ram_chip(false);
    // Execute WFE first (must continue without parking in waiting_for_irq), then WFI.
    write_dram_insns(&dram, CODE_PA, &[OP_WFE, OP_WFI, OP_HALT]);
    assert_eq!(
        chip.run_instructions(10).expect("wfi run"),
        SysExit::QuantumLimit
    );
    assert!(chip.is_waiting_for_irq());
    assert_eq!(chip.emu().pc().offset, CODE_VA + 8);

    // Arm physical EL1 generic timer (`ENABLE=1, IMASK=0`, `CVAL=50`).
    chip.emu_mut().set_reg("cntp_ctl_el0", 1).expect("cntp_ctl");
    chip.emu_mut()
        .set_reg("cntp_cval_el0", 50)
        .expect("cntp_cval");

    // Before expiry: not pending, still waiting in WFI.
    let pre = chip.sync_a64_generic_timers(40);
    assert_eq!(pre, A64GenericTimerPending::default());
    assert!(!pre.any());
    assert!(chip.is_waiting_for_irq());

    // At expiry: ISTATUS set, physical_el1 pending, WFI cleared even without GicV3.
    let fired = chip.sync_a64_generic_timers(50);
    assert!(fired.physical_el1);
    assert!(fired.any());
    assert!(!chip.is_waiting_for_irq());
    assert_eq!(chip.a64_generic_timer_pending(), fired);

    // With DAIF.F masked (0x3c0), external FIQ returns false and does not jump to VBAR,
    // while still waking WFI if re-entered.
    assert!(!chip.inject_a64_external_fiq(Some(30)));
    assert_eq!(chip.emu().pc().offset, CODE_VA + 8);

    // Unmask DAIF.F -> external FIQ enters EL1h FIQ vector (VBAR_EL1 + 0x300).
    chip.emu_mut().set_reg("daif", 0x380).expect("unmask F");
    assert!(chip.inject_a64_external_fiq(Some(30)));
    assert_eq!(chip.emu().pc().offset, VBAR_VA + 0x300);
    assert_eq!(
        chip.emu().get_reg("elr_el1").expect("elr"),
        u128::from(CODE_VA + 8)
    );
    assert_eq!(chip.emu().get_reg("daif").expect("daif"), 0x3c0);
    assert_eq!(chip.last_delivered_irq(), Some(30));

    // Unmask DAIF.I -> external IRQ enters EL1h IRQ vector (VBAR_EL1 + 0x280).
    chip.emu_mut().set_pc(Address::new(RAM, CODE_VA + 12));
    chip.emu_mut().set_reg("daif", 0x340).expect("unmask I");
    assert!(chip.inject_a64_external_irq(Some(42)));
    assert_eq!(chip.emu().pc().offset, VBAR_VA + 0x280);
    assert_eq!(
        chip.emu().get_reg("elr_el1").expect("elr"),
        u128::from(CODE_VA + 12)
    );
    assert_eq!(chip.last_delivered_irq(), Some(42));
}

#[test]
fn aarch64_vmsa_stage1_perm_indirection_pie_and_uxn_pxn_ap21() {
    let mut mem = SparsePhysMem::new();
    let l0 = 0x1000u64;
    let l1 = 0x2000u64;
    let l2 = 0x3000u64;
    let l3 = 0x4000u64;
    let pa = 0x5000u64;
    mem.write_u64_le(l0, l1 | DESC_TABLE).expect("l0");
    mem.write_u64_le(l1, l2 | DESC_TABLE).expect("l1");
    mem.write_u64_le(l2, l3 | DESC_TABLE).expect("l2");

    // Leaf with AP[2:1] = 0b11 (bits 7:6 = 0b11), PXN = 0, UXN = 0 -> legacy ARMv8 treats as RO,
    // while BitPositions([54, 53, 7, 6]) index 3 can map it to EL1 RW, NX.
    let pte_ap11 = pa | (0b11 << 6) | DESC_PAGE_RWX;
    mem.write_u64_le(l3, pte_ap11).expect("l3");

    let mut vmsa = Aarch64Vmsa::new();
    vmsa.s1_enabled = true;
    vmsa.ttbr0_el1 = l0;
    vmsa.tcr_el1 = TCR_4K_48B;

    let write_req = TranslateRequest {
        vaddr: 0,
        kind: AccessKind::Write,
        priv_level: 1,
        security: SecurityState::NonSecure,
    };
    let exec_req = TranslateRequest {
        vaddr: 0,
        kind: AccessKind::Exec,
        priv_level: 1,
        security: SecurityState::NonSecure,
    };
    assert!(
        vmsa.translate(write_req, &mut mem).is_err(),
        "legacy AP=0b11 must reject EL1 write"
    );

    let mut entries = [Stage1PermEntry::default(); 16];
    entries[3] = Stage1PermEntry {
        read_el1: true,
        write_el1: true,
        exec_el1: false,
        read_el0: false,
        write_el0: false,
        exec_el0: false,
    };
    vmsa.stage1_perm_indirection = Some(A64Stage1PermIndirection {
        layout: A64PermIndexLayout::BitPositions([54, 53, 7, 6]),
        entries,
    });
    vmsa.tlbi_all();
    assert_eq!(
        vmsa.translate(write_req, &mut mem)
            .expect("UxnPxnAp21 idx 3 allows EL1 write")
            .paddr,
        pa
    );
    assert!(
        vmsa.translate(exec_req, &mut mem).is_err(),
        "UxnPxnAp21 idx 3 denies EL1 exec"
    );

    // ARMv8.9 FEAT_PIE: PIIndex = {UXN(54), PXN(53), DBM(51), AP[1](6)}.
    // Index 5 = PXN(53)=1, AP[1](6)=1 -> PIR_EL1 nibble 5 = 0b0101 (EL1 RW, NX).
    let pte_pie5 = pa | (1 << 53) | (1 << 6) | DESC_PAGE_RWX;
    mem.write_u64_le(l3, pte_pie5).expect("l3 pie");
    vmsa.stage1_perm_indirection = Some(A64Stage1PermIndirection::from_armv89_pir(
        0b0101u64 << (5 * 4),
        0,
    ));
    vmsa.tlbi_all();
    assert_eq!(
        vmsa.translate(write_req, &mut mem)
            .expect("FEAT_PIE nibble 5 allows EL1 write")
            .paddr,
        pa
    );
    assert!(
        vmsa.translate(exec_req, &mut mem).is_err(),
        "FEAT_PIE nibble 5 denies EL1 exec"
    );
}

#[test]
fn a64_pan_sysreg_bit22_and_sctlr_span_on_el1_exception() {
    let (mut chip, dram) = build_paged_shared_ram_chip(false);

    // MSR PAN, x0 (bit 22 set -> pan = 1), MRS x0, PAN (returns 1 << 22), then clear via bit 22 = 0.
    write_dram_insns(
        &dram,
        CODE_PA,
        &[
            OP_MSR_PAN_X0,
            OP_MRS_PAN_X0,
            OP_HALT,
            OP_MSR_PAN_X0,
            OP_MRS_PAN_X0,
            OP_HALT,
        ],
    );
    chip.emu_mut().set_reg("pan", 0).expect("pan");
    chip.emu_mut().set_reg("x0", 1u128 << 22).expect("x0");
    assert_eq!(chip.run_instructions(10).expect("set pan"), SysExit::Halted);
    assert_eq!(chip.emu().get_reg("pan").expect("pan"), 1);
    assert_eq!(chip.emu().get_reg("x0").expect("x0"), 1u128 << 22);

    chip.set_halted(false);
    chip.emu_mut().set_pc(Address::new(RAM, CODE_VA + 12));
    chip.emu_mut().set_reg("x0", 0).expect("x0");
    assert_eq!(chip.run_instructions(10).expect("clr pan"), SysExit::Halted);
    assert_eq!(chip.emu().get_reg("pan").expect("pan"), 0);
    assert_eq!(chip.emu().get_reg("x0").expect("x0"), 0);

    // With SCTLR_EL1.SPAN == 0 (bit 23 clear), taking an EL1 exception sets PSTATE.PAN = 1.
    chip.set_halted(false);
    chip.emu_mut()
        .set_reg("sctlr_el1", 1)
        .expect("sctlr span=0");
    chip.emu_mut().set_reg("daif", 0x380).expect("unmask F");
    assert!(chip.inject_a64_external_fiq(Some(30)));
    assert_eq!(
        chip.emu().get_reg("pan").expect("pan set by SPAN=0"),
        1,
        "SCTLR_EL1.SPAN == 0 must set PAN=1 on EL1 exception entry"
    );

    // With SCTLR_EL1.SPAN == 1 (bit 23 set), PAN=0 is preserved on EL1 exception entry.
    chip.emu_mut().set_pc(Address::new(RAM, CODE_VA));
    chip.emu_mut().set_reg("pan", 0).expect("pan=0");
    chip.emu_mut()
        .set_reg("sctlr_el1", 1u128 | (1u128 << 23))
        .expect("sctlr span=1");
    chip.emu_mut().set_reg("daif", 0x380).expect("unmask F");
    assert!(chip.inject_a64_external_fiq(Some(30)));
    assert_eq!(
        chip.emu().get_reg("pan").expect("pan preserved by SPAN=1"),
        0,
        "SCTLR_EL1.SPAN == 1 must leave PAN unchanged on EL1 exception entry"
    );
}
