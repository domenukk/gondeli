// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-11 regression tests for AArch64 Stage-2 abort routing to `EL2`, `HCR_EL2.TGE`,
//! `HPFAR_EL2` (register + `extra_sysregs` fallback + `MRS HPFAR_EL2`), `ESR_EL2.S1PTW`,
//! `ESR_EL2.ISV` (`SAS`/`SSE`/`SRT`/`SF`/`AR`/`WnR`), `a64_sync_dirty` restore across all three
//! snapshot paths, and atomic `SnapshotV4::save_file`.

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{EmuExit, Emulator};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};
use gndli_system::mmu::aarch64_vmsa::encode_tcr_el1;
use gndli_system::{
    Aarch64Vmsa, ChipId, ChipTranslator, ExceptionLevel, Granule, Machine, PrivGuard, SnapshotV4,
    aarch64_virt_map, aarch64_virt_with_ram,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

const RAM_BASE: u64 = aarch64_virt_map::RAM_BASE;
const RAM_SIZE: u64 = 0x40_000;

// Physical layout inside `RAM_BASE .. RAM_BASE + 0x40_000`.
const CODE_PA: u64 = RAM_BASE;
const DATA_PA: u64 = RAM_BASE + 0x1000;
const VBAR_EL1_PA: u64 = RAM_BASE + 0x2000;
const VBAR_EL2_PA: u64 = RAM_BASE + 0x4000;
const S1_L0_PA: u64 = RAM_BASE + 0x1_0000;
const S1_L1_PA: u64 = RAM_BASE + 0x1_1000;
const S1_L2_PA: u64 = RAM_BASE + 0x1_2000;
const S1_L3_CODE_PA: u64 = RAM_BASE + 0x1_3000;
const S1_L3_DATA_PA: u64 = RAM_BASE + 0x1_4000;
const S2_L0_PA: u64 = RAM_BASE + 0x2_0000;
const S2_L1_PA: u64 = RAM_BASE + 0x2_1000;
const S2_L2_PA: u64 = RAM_BASE + 0x2_2000;
const S2_L3_PA: u64 = RAM_BASE + 0x2_3000;

// Guest virtual addresses (distinct from IPAs to verify `FAR_EL2` vs `HPFAR_EL2`).
const CODE_VA: u64 = 0x0000_0000_0000_1000;
const DATA_VA: u64 = 0x0000_0000_0020_2000; // S1 L2 index 1 -> S1_L3_DATA_PA, L3 index 2
const DATA_RO_VA: u64 = 0x0000_0000_0020_3000; // S1 L2 index 1 -> S1_L3_DATA_PA, L3 index 3
const DATA_AF0_VA: u64 = 0x0000_0000_0020_4000; // S1 L2 index 1 -> S1_L3_DATA_PA, L3 index 4
const DATA_S1RO_VA: u64 = 0x0000_0000_0020_5000; // S1 RO + S2 RO (S1 fault priority test)
const EXEC_UNMAP_VA: u64 = 0x0000_0000_0000_6000; // S1 L3_CODE index 6 -> unmapped S2 IPA
const EXEC_XN_VA: u64 = 0x0000_0000_0000_7000; // S1 L3_CODE index 7 -> S2 XN IPA
const S1_UNMAP_VA: u64 = 0x0000_0000_0020_8000; // unmapped in S1 (for HCR_EL2.TGE test)
const VBAR_EL1_VA: u64 = 0x0000_0000_0000_2000;

// Guest IPAs (in L0=0, L1=1 [0x4000_0000], L2=0, matching `RAM_BASE` = 0x4000_0000).
const CODE_IPA: u64 = RAM_BASE + 0x0_8000;
const VBAR_EL1_IPA: u64 = RAM_BASE + 0x0_9000;
const DATA_UNMAP_IPA: u64 = RAM_BASE + 0x3_5000;
const DATA_RO_IPA: u64 = RAM_BASE + 0x3_6000;
const DATA_AF0_IPA: u64 = RAM_BASE + 0x3_7000;
const EXEC_UNMAP_IPA: u64 = RAM_BASE + 0x3_8000;
const EXEC_XN_IPA: u64 = RAM_BASE + 0x3_9000;

const DESC_TBL: u64 = 0b11;
const DESC_AF: u64 = 1 << 10;
const DESC_PAGE: u64 = 0b11 | DESC_AF;
const S1_AP_EL1_RW: u64 = 0b00 << 6;
const S1_AP_ALL_RW: u64 = 0b01 << 6;
const S1_AP_ALL_RO: u64 = 0b11 << 6;
const S2_AP_NONE: u64 = 0b00 << 6;
const S2_AP_RO: u64 = 0b01 << 6;
const S2_AP_RW: u64 = 0b11 << 6;
const S2_XN_ALL: u64 = 0b10 << 53;
const TCR_EPD1: u64 = 1 << 23;
const T0SZ_48BIT: u8 = 16;
const SL0_L0_4K: u8 = 2;

const VEC_CURR_SPX_SYNC: u64 = 0x200;
const VEC_LOWER_A64_SYNC: u64 = 0x400;
const EC_IABT_LOWER: u64 = 0x20;
const EC_DABT_LOWER: u64 = 0x24;
const EC_DABT_CURR: u64 = 0x25;
const ESR_EC_SHIFT: u32 = 26;
const ESR_IL_BIT: u64 = 1 << 25;
const ESR_ISV_BIT: u64 = 1 << 24;
const ESR_SAS_SHIFT: u32 = 22;
const ESR_SSE_BIT: u64 = 1 << 21;
const ESR_SRT_SHIFT: u32 = 16;
const ESR_SF_BIT: u64 = 1 << 15;
const ESR_AR_BIT: u64 = 1 << 14;
const ESR_S1PTW_BIT: u64 = 1 << 7;
const ESR_WNR_BIT: u64 = 1 << 6;
const ESR_FSC_MASK: u64 = 0x3f;
const HCR_TGE_BIT: u64 = 1 << 27;
const FPEN_ALLOW_ALL: u64 = 3 << 20;

const INSN_NOP: u32 = 0xd503_201f;
const INSN_ISB: u32 = 0xd503_3fdf;
const INSN_MRS_X0_HPFAR_EL2: u32 = 0xd53c_6080;
const INSN_LDR_X3_X1_16: u32 = 0xf940_0823;
const INSN_STR_X3_X1_16: u32 = 0xf900_0823;

const USEROP_ISB: u32 = 0;
const USEROP_UNK_SYSREG_RD: u32 = 1;

const fn cval(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST,
        offset,
        size,
    }
}

const fn expected_hpfar(ipa: u64) -> u64 {
    ((ipa >> 12) << 4) & 0x0000_0fff_ffff_fff0
}

#[derive(Clone, Copy)]
enum MemKind {
    Load(u32),
    Store(u32),
}

/// Classify the real A64 test words used in this file into a simple P-Code load or store at `[x1]`.
fn classify_test_mem_word(word: u32) -> Option<MemKind> {
    match word {
        // Unsigned-offset stores / loads
        0x3900_1423 => Some(MemKind::Store(1)), // strb w3, [x1, #5]
        0x3940_1423 | 0x3980_1423 | 0x39c0_1423 => Some(MemKind::Load(1)), // ldrb/ldrsb x/w
        0x7900_0c23 => Some(MemKind::Store(2)), // strh w3, [x1, #6]
        0x7940_0c23 | 0x7980_0c23 | 0x79c0_0c23 => Some(MemKind::Load(2)), // ldrh/ldrsh x/w
        0xb900_0823 | 0xb900_003f => Some(MemKind::Store(4)), // str w3 / str wzr
        0xb940_0823 | 0xb980_0823 => Some(MemKind::Load(4)), // ldr w3 / ldrsw x3
        0xf900_0823 | 0xf900_003f => Some(MemKind::Store(8)), // str x3 / str xzr
        0xf940_0823 | 0xf940_003f => Some(MemKind::Load(8)), // ldr x3 / ldr xzr
        // Unscaled
        0x381f_f023 => Some(MemKind::Store(1)), // sturb w3, [x1, #-1]
        0xf85f_8023 => Some(MemKind::Load(8)),  // ldur x3, [x1, #-8]
        0xb89f_c023 => Some(MemKind::Load(4)),  // ldursw x3, [x1, #-4]
        // Register-offset
        0xf862_6823 | 0xf862_5823 | 0xf862_c823 => Some(MemKind::Load(8)),
        0x7822_7823 => Some(MemKind::Store(2)), // strh w3, [x1, x2, lsl #1]
        // Acquire / release
        0x089f_fc23 => Some(MemKind::Store(1)), // stlrb
        0x08df_fc23 => Some(MemKind::Load(1)),  // ldarb
        0x489f_fc23 => Some(MemKind::Store(2)), // stlrh
        0x48df_fc23 => Some(MemKind::Load(2)),  // ldarh
        0x889f_fc23 => Some(MemKind::Store(4)), // stlr w3
        0x88df_fc23 => Some(MemKind::Load(4)),  // ldar w3
        0xc89f_fc23 => Some(MemKind::Store(8)), // stlr x3
        0xc8df_fc23 => Some(MemKind::Load(8)),  // ldar x3
        // Excluded (ISV must be 0)
        0xf840_8c23 | 0xf840_8423 => Some(MemKind::Load(8)), // pre/post-index ldr
        0xf81f_0c23 => Some(MemKind::Store(8)),              // pre-index str
        0xa900_0c22 => Some(MemKind::Store(8)),              // stp x2, x3, [x1]
        0xa940_0c22 => Some(MemKind::Load(8)),               // ldp x2, x3, [x1]
        0xfd40_0020 => Some(MemKind::Load(8)),               // ldr d0, [x1]
        0xbd00_0020 => Some(MemKind::Store(4)),              // str s0, [x1]
        0xc85f_7c23 | 0xc85f_fc23 => Some(MemKind::Load(8)), // ldxr / ldaxr
        0xc804_7c23 | 0xc804_fc23 => Some(MemKind::Store(8)), // stxr / stlxr
        0xf822_0023 | 0xf822_8023 | 0xc8a2_7c23 => Some(MemKind::Store(8)), // ldadd / swp / cas
        0xf980_0020 | 0xf89f_8020 | 0xf8a2_6820 => Some(MemKind::Load(1)), // prfm / prfum
        _ => None,
    }
}

struct A64S2Dec {
    isa: IsaInfo,
    has_hpfar_reg: bool,
}

impl A64S2Dec {
    fn new(has_hpfar_reg: bool) -> Arc<Self> {
        let mut names = vec![
            "x0",
            "x1",
            "x2",
            "x3",
            "d0",
            "pc",
            "sp",
            "sp_el0",
            "sp_el1",
            "sp_el2",
            "spsel",
            "daif",
            "currentel",
            "sctlr_el1",
            "sctlr_el2",
            "tcr_el1",
            "tcr_el2",
            "ttbr0_el1",
            "ttbr1_el1",
            "ttbr0_el2",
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
        if has_hpfar_reg {
            names.push("hpfar_el2");
        }
        let regs: Vec<RegisterDef> = names
            .iter()
            .enumerate()
            .map(|(idx, &name)| RegisterDef {
                name: name.into(),
                offset: (idx as u64) * 8,
                size: 8,
            })
            .collect();
        Arc::new(Self {
            has_hpfar_reg,
            isa: IsaInfo {
                language_id: "w11:a64:s2".to_string(),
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
                    SpaceDef {
                        id: UNIQUE,
                        name: "unique".into(),
                        kind: AddressSpaceKind::Unique,
                        addr_bytes: 4,
                        wordsize: 1,
                        big_endian: false,
                        is_default: false,
                    },
                ],
                default_space: RAM,
                const_space: CONST,
                register_space: REG,
                unique_space: UNIQUE,
                registers: RegisterMap::new(REG, regs),
                context_fields: Vec::new(),
                user_ops: vec![
                    "InstructionSynchronizationBarrier".to_string(),
                    "UnkSystemRegRead".to_string(),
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

    fn vn_sized(&self, name: &str, size: u32) -> Varnode {
        let mut v = self.vn(name);
        v.size = size;
        v
    }
}

impl Decoder for A64S2Dec {
    fn isa_info(&self) -> &IsaInfo {
        &self.isa
    }

    fn spec_digest(&self) -> [u8; 32] {
        [if self.has_hpfar_reg { 0x11 } else { 0x12 }; 32]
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
                detail: "short".to_string(),
            });
        }
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let ops = match word {
            INSN_NOP => Vec::new(),
            INSN_ISB => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![cval(u64::from(USEROP_ISB), 4)],
                target_space: None,
                user_op: Some(UserOpId(USEROP_ISB)),
            }],
            INSN_MRS_X0_HPFAR_EL2 if self.has_hpfar_reg => vec![PcodeInst {
                op: PcodeOp::Copy,
                output: Some(self.vn("x0")),
                inputs: vec![self.vn("hpfar_el2")],
                target_space: None,
                user_op: None,
            }],
            INSN_MRS_X0_HPFAR_EL2 => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: Some(self.vn("x0")),
                inputs: vec![
                    cval(u64::from(USEROP_UNK_SYSREG_RD), 4),
                    cval(3, 4),
                    cval(4, 4),
                    cval(6, 4),
                    cval(0, 4),
                    cval(4, 4),
                ],
                target_space: None,
                user_op: Some(UserOpId(USEROP_UNK_SYSREG_RD)),
            }],
            _ => match classify_test_mem_word(word) {
                Some(MemKind::Load(sz)) => vec![PcodeInst {
                    op: PcodeOp::Load,
                    output: Some(self.vn_sized("x3", sz)),
                    inputs: vec![cval(0, 4), self.vn("x1")],
                    target_space: Some(RAM),
                    user_op: None,
                }],
                Some(MemKind::Store(sz)) => vec![PcodeInst {
                    op: PcodeOp::Store,
                    output: None,
                    inputs: vec![cval(0, 4), self.vn("x1"), self.vn_sized("x3", sz)],
                    target_space: Some(RAM),
                    user_op: None,
                }],
                None => {
                    return Err(SleighError::Decode {
                        addr,
                        detail: format!("unknown {word:#010x}"),
                    });
                }
            },
        };
        Ok(DecodedInst {
            addr,
            len: 4,
            mnemonic: "test".to_string(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

fn set_r(emu: &mut Emulator, name: &str, val: u64) {
    emu.set_reg(name, u128::from(val)).expect(name);
}

fn get_r(emu: &Emulator, name: &str) -> u64 {
    emu.get_reg(name).expect(name) as u64
}

fn write_phys_u64(m: &mut Machine, pa: u64, val: u64) {
    m.chip_mut(ChipId(0))
        .expect("chip")
        .emu_mut()
        .mmu_mut()
        .write_phys_raw(Address::new(RAM, pa), &val.to_le_bytes())
        .expect("write_phys_u64");
}

fn write_phys_words(m: &mut Machine, pa: u64, words: &[u32]) {
    let mut raw = Vec::with_capacity(words.len() * 4);
    for &w in words {
        raw.extend_from_slice(&w.to_le_bytes());
    }
    m.chip_mut(ChipId(0))
        .expect("chip")
        .emu_mut()
        .mmu_mut()
        .write_phys_raw(Address::new(RAM, pa), &raw)
        .expect("write_phys_words");
}

fn s2_l3_slot(ipa: u64) -> u64 {
    let idx = (ipa >> 12) & 0x1ff;
    S2_L3_PA + idx * 8
}

struct Stage2Harness {
    machine: Machine,
    vmsa: Arc<Mutex<Aarch64Vmsa>>,
}

fn build_stage2_harness(el: ExceptionLevel, has_hpfar_reg: bool) -> Stage2Harness {
    let mut m = aarch64_virt_with_ram(A64S2Dec::new(has_hpfar_reg), RAM_SIZE).expect("machine");

    // Stage-1 tables (4 KiB granule, 48-bit VA, T0SZ=16).
    // L0[0] -> L1, L1[0] -> L2, L2[0] -> L3_CODE (0..2 MiB), L2[1] -> L3_DATA (2..4 MiB).
    write_phys_u64(&mut m, S1_L0_PA, S1_L1_PA | DESC_TBL);
    write_phys_u64(&mut m, S1_L1_PA, S1_L2_PA | DESC_TBL);
    write_phys_u64(&mut m, S1_L2_PA, S1_L3_CODE_PA | DESC_TBL);
    write_phys_u64(&mut m, S1_L2_PA + 8, S1_L3_DATA_PA | DESC_TBL);

    // Code pages: RO at EL1 & EL0 (so EL1 is NOT implicitly PXN, and EL0 can also execute!).
    write_phys_u64(
        &mut m,
        S1_L3_CODE_PA + 8,
        CODE_IPA | DESC_PAGE | S1_AP_ALL_RO,
    );
    write_phys_u64(
        &mut m,
        S1_L3_CODE_PA + 2 * 8,
        VBAR_EL1_IPA | DESC_PAGE | S1_AP_EL1_RW,
    );
    write_phys_u64(
        &mut m,
        S1_L3_CODE_PA + 6 * 8,
        EXEC_UNMAP_IPA | DESC_PAGE | S1_AP_ALL_RO,
    );
    write_phys_u64(
        &mut m,
        S1_L3_CODE_PA + 7 * 8,
        EXEC_XN_IPA | DESC_PAGE | S1_AP_ALL_RO,
    );

    // Data pages (EL1 & EL0 RW, except DATA_S1RO_VA which is RO in S1).
    write_phys_u64(
        &mut m,
        S1_L3_DATA_PA + 2 * 8,
        DATA_UNMAP_IPA | DESC_PAGE | S1_AP_ALL_RW,
    );
    write_phys_u64(
        &mut m,
        S1_L3_DATA_PA + 3 * 8,
        DATA_RO_IPA | DESC_PAGE | S1_AP_ALL_RW,
    );
    write_phys_u64(
        &mut m,
        S1_L3_DATA_PA + 4 * 8,
        DATA_AF0_IPA | DESC_PAGE | S1_AP_ALL_RW,
    );
    write_phys_u64(
        &mut m,
        S1_L3_DATA_PA + 5 * 8,
        DATA_RO_IPA | DESC_PAGE | S1_AP_ALL_RO,
    );

    // Stage-2 tables (4 KiB granule, 48-bit IPA, SL0=2 -> start L0).
    // RAM_BASE = 0x4000_0000 -> L0[0], L1[1], L2[0].
    write_phys_u64(&mut m, S2_L0_PA, S2_L1_PA | DESC_TBL);
    write_phys_u64(&mut m, S2_L1_PA + 8, S2_L2_PA | DESC_TBL);
    write_phys_u64(&mut m, S2_L2_PA, S2_L3_PA | DESC_TBL);

    // Identity-map Stage-1 page tables in Stage-2 (RW).
    for tbl_pa in [S1_L0_PA, S1_L1_PA, S1_L2_PA, S1_L3_CODE_PA, S1_L3_DATA_PA] {
        write_phys_u64(&mut m, s2_l3_slot(tbl_pa), tbl_pa | DESC_PAGE | S2_AP_RW);
    }
    // Map code and EL1 vector IPAs (note VBAR_EL2_PA is intentionally NOT mapped in Stage-2,
    // proving EL2 bypasses Stage-2 when the abort traps into EL2!).
    write_phys_u64(&mut m, s2_l3_slot(CODE_IPA), CODE_PA | DESC_PAGE | S2_AP_RW);
    write_phys_u64(
        &mut m,
        s2_l3_slot(VBAR_EL1_IPA),
        VBAR_EL1_PA | DESC_PAGE | S2_AP_RW,
    );
    // DATA_UNMAP_IPA and EXEC_UNMAP_IPA stay 0 (S2 L3 translation fault).
    write_phys_u64(
        &mut m,
        s2_l3_slot(DATA_RO_IPA),
        DATA_PA | DESC_PAGE | S2_AP_RO,
    );
    write_phys_u64(
        &mut m,
        s2_l3_slot(DATA_AF0_IPA),
        DATA_PA | DESC_TBL | S2_AP_RW, // AF = 0!
    );
    write_phys_u64(
        &mut m,
        s2_l3_slot(EXEC_XN_IPA),
        CODE_PA | DESC_PAGE | S2_AP_RW | S2_XN_ALL,
    );

    // EL2 lower-EL AArch64 sync vector reads HPFAR_EL2 into x0 and then NOPs.
    write_phys_words(
        &mut m,
        VBAR_EL2_PA + VEC_LOWER_A64_SYNC,
        &[INSN_MRS_X0_HPFAR_EL2, INSN_NOP],
    );
    write_phys_words(&mut m, VBAR_EL1_PA + VEC_CURR_SPX_SYNC, &[INSN_NOP]);
    write_phys_words(&mut m, VBAR_EL1_PA + VEC_LOWER_A64_SYNC, &[INSN_NOP]);

    let tcr = encode_tcr_el1(T0SZ_48BIT, Granule::Kb4, T0SZ_48BIT, Granule::Kb4) | TCR_EPD1;
    let mut vmsa_val = Aarch64Vmsa::new();
    vmsa_val.configure_stage1(S1_L0_PA, T0SZ_48BIT, Granule::Kb4);
    vmsa_val.configure_stage2(S2_L0_PA, T0SZ_48BIT, Granule::Kb4, SL0_L0_4K);
    let vmsa = Arc::new(Mutex::new(vmsa_val));

    let chip = m.chip_mut(ChipId(0)).expect("chip");
    chip.set_priv_guard(PrivGuard::disabled());
    chip.set_translator(Some(ChipTranslator::from_aarch64(Arc::clone(&vmsa))));
    chip.set_auto_sync_paging(true);
    chip.el3_mut().expect("el3").current_el = el;
    let spsel = u64::from(el != ExceptionLevel::El0);
    set_r(chip.emu_mut(), "spsel", spsel);
    set_r(chip.emu_mut(), "sp", 0x7000);
    set_r(chip.emu_mut(), "sp_el2", 0x9000);
    set_r(chip.emu_mut(), "sctlr_el1", 1);
    set_r(chip.emu_mut(), "tcr_el1", tcr);
    set_r(chip.emu_mut(), "ttbr0_el1", S1_L0_PA);
    set_r(chip.emu_mut(), "ttbr1_el1", 0);
    set_r(chip.emu_mut(), "sctlr_el2", 0);
    set_r(chip.emu_mut(), "vbar_el1", VBAR_EL1_VA);
    set_r(chip.emu_mut(), "vbar_el2", VBAR_EL2_PA);
    set_r(chip.emu_mut(), "cpacr_el1", FPEN_ALLOW_ALL);
    set_r(chip.emu_mut(), "cptr_el2", 0);
    set_r(chip.emu_mut(), "hcr_el2", 0);
    set_r(chip.emu_mut(), "x0", 0xdead_beef);
    if has_hpfar_reg {
        set_r(chip.emu_mut(), "hpfar_el2", 0xaaaa_bbbb);
    }
    chip.sync_a64_fp_trap();
    chip.emu_mut().set_pc(Address::new(RAM, CODE_VA));

    Stage2Harness { machine: m, vmsa }
}

#[test]
fn el1_and_el0_stage2_dabt_and_mrs_hpfar_el2_route_to_el2() {
    for (el, expected_spsr_m, has_hpfar_reg) in [
        (ExceptionLevel::El1, 0b0101u64, true),
        (ExceptionLevel::El0, 0b0000u64, true),
        (ExceptionLevel::El1, 0b0101u64, false), // extra_sysregs fallback via UnkSystemRegRead
    ] {
        let mut h = build_stage2_harness(el, has_hpfar_reg);
        write_phys_words(&mut h.machine, CODE_PA, &[INSN_LDR_X3_X1_16]);
        let fault_va = DATA_VA + 0x128;
        let chip = h.machine.chip_mut(ChipId(0)).expect("chip");
        set_r(chip.emu_mut(), "x1", fault_va);

        // Step 1 faults on Stage-2 and delivers to VBAR_EL2 + 0x400, then executes
        // `MRS x0, HPFAR_EL2` at the EL2 vector (proving EL2 bypasses Stage-2!).
        let _ex = chip.run_instructions(1).expect("run");
        assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El2);
        assert_eq!(chip.emu().pc().offset, VBAR_EL2_PA + VEC_LOWER_A64_SYNC + 4);
        assert_eq!(get_r(chip.emu(), "elr_el2"), CODE_VA);
        assert_eq!(get_r(chip.emu(), "spsr_el2") & 0xf, expected_spsr_m);
        assert_eq!(get_r(chip.emu(), "far_el2"), fault_va);
        assert_eq!(get_r(chip.emu(), "sp"), 0x9000);
        assert_eq!(get_r(chip.emu(), "esr_el1"), 0);
        assert_eq!(get_r(chip.emu(), "x0"), expected_hpfar(DATA_UNMAP_IPA));
        if has_hpfar_reg {
            assert_eq!(
                get_r(chip.emu(), "hpfar_el2"),
                expected_hpfar(DATA_UNMAP_IPA)
            );
        }

        let esr = get_r(chip.emu(), "esr_el2");
        assert_eq!(esr >> ESR_EC_SHIFT, EC_DABT_LOWER);
        assert_ne!(esr & ESR_IL_BIT, 0);
        assert_eq!(esr & ESR_FSC_MASK, 0x07); // L3 translation fault
        assert_eq!(esr & ESR_WNR_BIT, 0);
        assert_eq!(esr & ESR_S1PTW_BIT, 0);
        assert_ne!(esr & ESR_ISV_BIT, 0);
        assert_eq!((esr >> ESR_SAS_SHIFT) & 0x3, 3);
        assert_eq!((esr >> ESR_SRT_SHIFT) & 0x1f, 3);
        assert_ne!(esr & ESR_SF_BIT, 0);
    }
}

#[test]
fn el1_and_el0_stage2_iabt_translation_and_xn_route_to_el2() {
    for el in [ExceptionLevel::El0, ExceptionLevel::El1] {
        for (target_va, expected_ipa, expected_fsc) in [
            (EXEC_UNMAP_VA + 0x10, EXEC_UNMAP_IPA, 0x07u64),
            (EXEC_XN_VA + 0x20, EXEC_XN_IPA, 0x0fu64),
        ] {
            let mut h = build_stage2_harness(el, true);
            write_phys_words(&mut h.machine, CODE_PA + 0x20, &[INSN_NOP]);
            let chip = h.machine.chip_mut(ChipId(0)).expect("chip");
            chip.emu_mut().set_pc(Address::new(RAM, target_va));
            let _ex = chip.run_instructions(1).expect("run");

            assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El2);
            assert_eq!(get_r(chip.emu(), "elr_el2"), target_va);
            assert_eq!(get_r(chip.emu(), "far_el2"), target_va);
            assert_eq!(get_r(chip.emu(), "hpfar_el2"), expected_hpfar(expected_ipa));
            let esr = get_r(chip.emu(), "esr_el2");
            assert_eq!(esr >> ESR_EC_SHIFT, EC_IABT_LOWER);
            assert_eq!(esr & ESR_FSC_MASK, expected_fsc);
            assert_eq!(esr & ESR_ISV_BIT, 0);
            assert_eq!(esr & ESR_WNR_BIT, 0);
            assert_eq!(esr & ESR_S1PTW_BIT, 0);
        }
    }
}

#[test]
fn stage2_access_flag_and_cached_permission_fault_and_s1_priority() {
    // 1. Stage-2 Access Flag fault (AF = 0) -> DFSC = 0x0b (level 3).
    {
        let mut h = build_stage2_harness(ExceptionLevel::El1, true);
        write_phys_words(&mut h.machine, CODE_PA, &[INSN_LDR_X3_X1_16]);
        let chip = h.machine.chip_mut(ChipId(0)).expect("chip");
        set_r(chip.emu_mut(), "x1", DATA_AF0_VA + 0x40);
        let _ex = chip.run_instructions(1).expect("run");
        assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El2);
        assert_eq!(get_r(chip.emu(), "esr_el2") & ESR_FSC_MASK, 0x0b);
        assert_eq!(get_r(chip.emu(), "hpfar_el2"), expected_hpfar(DATA_AF0_IPA));
    }

    // 2. Read populates VmsaTlbEntry, then write hits cached Stage-2 RO permission fault!
    {
        let mut h = build_stage2_harness(ExceptionLevel::El1, true);
        write_phys_words(
            &mut h.machine,
            CODE_PA,
            &[INSN_LDR_X3_X1_16, INSN_STR_X3_X1_16],
        );
        let chip = h.machine.chip_mut(ChipId(0)).expect("chip");
        set_r(chip.emu_mut(), "x1", DATA_RO_VA + 0x80);
        let _ex = chip.run_instructions(2).expect("read then faulting write");
        assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El2);
        assert_eq!(get_r(chip.emu(), "elr_el2"), CODE_VA + 4);
        assert_eq!(get_r(chip.emu(), "far_el2"), DATA_RO_VA + 0x80);
        assert_eq!(get_r(chip.emu(), "hpfar_el2"), expected_hpfar(DATA_RO_IPA));
        let esr = get_r(chip.emu(), "esr_el2");
        assert_eq!(esr >> ESR_EC_SHIFT, EC_DABT_LOWER);
        assert_eq!(esr & ESR_FSC_MASK, 0x0f); // L3 permission fault
        assert_ne!(esr & ESR_WNR_BIT, 0);
        assert_ne!(esr & ESR_ISV_BIT, 0);
    }

    // 3. Stage-1 RO + Stage-2 RO: Stage-1 permission fault wins and routes to EL1, not EL2.
    {
        let mut h = build_stage2_harness(ExceptionLevel::El1, true);
        write_phys_words(&mut h.machine, CODE_PA, &[INSN_STR_X3_X1_16]);
        let chip = h.machine.chip_mut(ChipId(0)).expect("chip");
        set_r(chip.emu_mut(), "x1", DATA_S1RO_VA);
        let _ex = chip.run_instructions(1).expect("run");
        assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El1);
        assert_eq!(get_r(chip.emu(), "esr_el1") >> ESR_EC_SHIFT, EC_DABT_CURR);
        assert_eq!(get_r(chip.emu(), "esr_el1") & ESR_FSC_MASK, 0x0f);
        assert_eq!(get_r(chip.emu(), "esr_el2"), 0);
        assert_eq!(get_r(chip.emu(), "hpfar_el2"), 0xaaaa_bbbb);
    }
}

#[test]
fn stage2_s1ptw_sets_bit7_clears_isv_and_wnr_and_records_table_ipa() {
    // 1. S1 L3 data table unmapped in S2 during a STR -> S1PTW=1, ISV=0, WnR=0, DFSC=0x07.
    for (s2_desc, expected_fsc) in [
        (0u64, 0x07u64),
        (S1_L3_DATA_PA | DESC_PAGE | S2_AP_NONE, 0x0fu64),
    ] {
        let mut h = build_stage2_harness(ExceptionLevel::El1, true);
        write_phys_u64(&mut h.machine, s2_l3_slot(S1_L3_DATA_PA), s2_desc);
        h.vmsa.lock().expect("vmsa").tlbi_all();
        write_phys_words(&mut h.machine, CODE_PA, &[INSN_STR_X3_X1_16]);
        let chip = h.machine.chip_mut(ChipId(0)).expect("chip");
        set_r(chip.emu_mut(), "x1", DATA_VA + 0x10);
        let _ex = chip.run_instructions(1).expect("run");

        assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El2);
        assert_eq!(get_r(chip.emu(), "far_el2"), DATA_VA + 0x10);
        assert_eq!(
            get_r(chip.emu(), "hpfar_el2"),
            expected_hpfar(S1_L3_DATA_PA)
        );
        let esr = get_r(chip.emu(), "esr_el2");
        assert_eq!(esr >> ESR_EC_SHIFT, EC_DABT_LOWER);
        assert_eq!(esr & ESR_FSC_MASK, expected_fsc);
        assert_ne!(esr & ESR_S1PTW_BIT, 0);
        assert_eq!(esr & ESR_ISV_BIT, 0);
        assert_eq!(esr & ESR_WNR_BIT, 0);
    }

    // 2. S1 L3 code table unmapped in S2 during instruction fetch -> EC=0x20, S1PTW=1.
    {
        let mut h = build_stage2_harness(ExceptionLevel::El1, true);
        write_phys_u64(&mut h.machine, s2_l3_slot(S1_L3_CODE_PA), 0);
        h.vmsa.lock().expect("vmsa").tlbi_all();
        let chip = h.machine.chip_mut(ChipId(0)).expect("chip");
        let _ex = chip.run_instructions(1).expect("run");
        assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El2);
        assert_eq!(get_r(chip.emu(), "far_el2"), CODE_VA);
        assert_eq!(
            get_r(chip.emu(), "hpfar_el2"),
            expected_hpfar(S1_L3_CODE_PA)
        );
        let esr = get_r(chip.emu(), "esr_el2");
        assert_eq!(esr >> ESR_EC_SHIFT, EC_IABT_LOWER);
        assert_ne!(esr & ESR_S1PTW_BIT, 0);
        assert_eq!(esr & ESR_FSC_MASK, 0x07);
    }
}

#[test]
fn hcr_el2_tge_routes_el0_stage1_abort_to_el2_without_touching_hpfar() {
    let mut h = build_stage2_harness(ExceptionLevel::El0, true);
    write_phys_words(&mut h.machine, CODE_PA, &[INSN_LDR_X3_X1_16]);
    let chip = h.machine.chip_mut(ChipId(0)).expect("chip");
    set_r(chip.emu_mut(), "hcr_el2", HCR_TGE_BIT);
    set_r(chip.emu_mut(), "x1", S1_UNMAP_VA);
    let _ex = chip.run_instructions(1).expect("run");

    assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El2);
    assert_eq!(get_r(chip.emu(), "far_el2"), S1_UNMAP_VA);
    assert_eq!(get_r(chip.emu(), "hpfar_el2"), 0xaaaa_bbbb);
    let esr = get_r(chip.emu(), "esr_el2");
    assert_eq!(esr >> ESR_EC_SHIFT, EC_DABT_LOWER);
    assert_eq!(esr & ESR_ISV_BIT, 0);
    assert_eq!(esr & ESR_S1PTW_BIT, 0);
    assert_eq!(esr & ESR_FSC_MASK, 0x07);
}

#[test]
fn stage2_only_high_52bit_ipa_masks_hpfar_el2() {
    let mut h = build_stage2_harness(ExceptionLevel::El1, true);
    write_phys_words(&mut h.machine, CODE_PA, &[INSN_LDR_X3_X1_16]);
    let high_ipa = 0x000f_1234_5678_9abc_u64;
    let chip = h.machine.chip_mut(ChipId(0)).expect("chip");
    set_r(chip.emu_mut(), "sctlr_el1", 0); // Stage-2-only: VA == IPA
    chip.emu_mut().set_pc(Address::new(RAM, CODE_IPA));
    set_r(chip.emu_mut(), "x1", high_ipa);
    let _ex = chip.run_instructions(1).expect("run");

    assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El2);
    assert_eq!(get_r(chip.emu(), "hpfar_el2"), 0x0000_0f12_3456_7890);
    let esr = get_r(chip.emu(), "esr_el2");
    assert_eq!(esr & ESR_FSC_MASK, 0x00); // Address size fault L0
    assert_eq!(esr & ESR_ISV_BIT, 0);
    assert_eq!(esr & 0x01ff_c000, 0);
}

#[test]
fn stage2_ptw_external_abort_clears_isv_and_missing_el3_refuses_el2_delivery() {
    // Point S2 L2[1] (IPA 0x4020_0000..0x4040_0000) at an unmapped physical table PA so the
    // Stage-2 L3 descriptor fetch triggers Synchronous External Abort on PTW (DFSC = 0x17).
    {
        let mut h = build_stage2_harness(ExceptionLevel::El1, true);
        let unmapped_tbl_pa = 0x9000_0000u64;
        let target_ipa = RAM_BASE + 0x0020_1000;
        write_phys_u64(&mut h.machine, S2_L2_PA + 8, unmapped_tbl_pa | DESC_TBL);
        write_phys_words(&mut h.machine, CODE_PA, &[INSN_LDR_X3_X1_16]);
        let chip = h.machine.chip_mut(ChipId(0)).expect("chip");
        set_r(chip.emu_mut(), "sctlr_el1", 0);
        chip.emu_mut().set_pc(Address::new(RAM, CODE_IPA));
        set_r(chip.emu_mut(), "x1", target_ipa);
        let _ex = chip.run_instructions(1).expect("run");

        assert_eq!(chip.el3().expect("el3").current_el, ExceptionLevel::El2);
        let esr = get_r(chip.emu(), "esr_el2");
        assert_eq!(esr >> ESR_EC_SHIFT, EC_DABT_LOWER);
        assert_eq!(esr & ESR_FSC_MASK, 0x17);
        assert_eq!(esr & ESR_ISV_BIT, 0);
        assert_eq!(esr & 0x01ff_c000, 0);
    }

    // Without an attached `Aarch64El3` state machine, Stage-2 abort must not enter EL2
    // (leaving `currentel` and `hpfar_el2` untouched instead of desyncing `priv_level`).
    {
        let mut h = build_stage2_harness(ExceptionLevel::El1, true);
        write_phys_words(&mut h.machine, CODE_PA, &[INSN_LDR_X3_X1_16]);
        let chip = h.machine.chip_mut(ChipId(0)).expect("chip");
        chip.set_el3(None);
        set_r(chip.emu_mut(), "currentel", 0x4);
        set_r(chip.emu_mut(), "x1", DATA_VA);
        let _ex = chip.run_instructions(1).expect("run");
        assert_ne!(chip.emu().pc().offset, VBAR_EL2_PA + VEC_LOWER_A64_SYNC);
        assert_ne!(chip.emu().pc().offset, VBAR_EL2_PA + VEC_LOWER_A64_SYNC + 4);
        assert_eq!(get_r(chip.emu(), "currentel"), 0x4);
        assert_eq!(get_r(chip.emu(), "esr_el2"), 0);
        assert_eq!(get_r(chip.emu(), "hpfar_el2"), 0xaaaa_bbbb);
    }
}

const F_SSE: u8 = 1 << 0;
const F_SF: u8 = 1 << 1;
const F_AR: u8 = 1 << 2;
const F_WNR: u8 = 1 << 3;

struct IsvCase {
    label: &'static str,
    word: u32,
    sas: u64,
    sse: bool,
    srt: u64,
    sf: bool,
    ar: bool,
    wnr: bool,
}

const fn isv(label: &'static str, word: u32, sas: u64, srt: u64, flags: u8) -> IsvCase {
    IsvCase {
        label,
        word,
        sas,
        sse: (flags & F_SSE) != 0,
        srt,
        sf: (flags & F_SF) != 0,
        ar: (flags & F_AR) != 0,
        wnr: (flags & F_WNR) != 0,
    }
}

#[test]
fn esr_el2_isv_matrix_for_valid_and_excluded_a64_instructions() {
    let valid = [
        isv("strb w3", 0x3900_1423, 0, 3, F_WNR),
        isv("ldrb w3", 0x3940_1423, 0, 3, 0),
        isv("ldrsb x3", 0x3980_1423, 0, 3, F_SSE | F_SF),
        isv("ldrsb w3", 0x39c0_1423, 0, 3, F_SSE),
        isv("strh w3", 0x7900_0c23, 1, 3, F_WNR),
        isv("ldrh w3", 0x7940_0c23, 1, 3, 0),
        isv("ldrsh x3", 0x7980_0c23, 1, 3, F_SSE | F_SF),
        isv("ldrsh w3", 0x79c0_0c23, 1, 3, F_SSE),
        isv("str w3", 0xb900_0823, 2, 3, F_WNR),
        isv("ldr w3", 0xb940_0823, 2, 3, 0),
        isv("ldrsw x3", 0xb980_0823, 2, 3, F_SSE | F_SF),
        isv("str x3", 0xf900_0823, 3, 3, F_SF | F_WNR),
        isv("ldr x3", 0xf940_0823, 3, 3, F_SF),
        isv("str xzr", 0xf900_003f, 3, 31, F_SF | F_WNR),
        isv("str wzr", 0xb900_003f, 2, 31, F_WNR),
        isv("ldr xzr", 0xf940_003f, 3, 31, F_SF),
        isv("sturb w3", 0x381f_f023, 0, 3, F_WNR),
        isv("ldur x3", 0xf85f_8023, 3, 3, F_SF),
        isv("ldursw x3", 0xb89f_c023, 2, 3, F_SSE | F_SF),
        isv("ldr x3,[x1,x2]", 0xf862_6823, 3, 3, F_SF),
        isv("ldr x3,[x1,w2,uxtw#3]", 0xf862_5823, 3, 3, F_SF),
        isv("ldr x3,[x1,w2,sxtw]", 0xf862_c823, 3, 3, F_SF),
        isv("strh w3,[x1,x2,lsl#1]", 0x7822_7823, 1, 3, F_WNR),
        isv("stlrb w3", 0x089f_fc23, 0, 3, F_AR | F_WNR),
        isv("ldarb w3", 0x08df_fc23, 0, 3, F_AR),
        isv("stlrh w3", 0x489f_fc23, 1, 3, F_AR | F_WNR),
        isv("ldarh w3", 0x48df_fc23, 1, 3, F_AR),
        isv("stlr w3", 0x889f_fc23, 2, 3, F_AR | F_WNR),
        isv("ldar w3", 0x88df_fc23, 2, 3, F_AR),
        isv("stlr x3", 0xc89f_fc23, 3, 3, F_SF | F_AR | F_WNR),
        isv("ldar x3", 0xc8df_fc23, 3, 3, F_SF | F_AR),
    ];

    for case in &valid {
        let mut h = build_stage2_harness(ExceptionLevel::El1, true);
        write_phys_words(&mut h.machine, CODE_PA, &[case.word]);
        let chip = h.machine.chip_mut(ChipId(0)).expect("chip");
        set_r(chip.emu_mut(), "x1", DATA_VA);
        let _ex = chip.run_instructions(1).expect(case.label);
        let esr = get_r(chip.emu(), "esr_el2");
        assert_ne!(esr & ESR_ISV_BIT, 0, "{}: expected ISV=1", case.label);
        assert_eq!(
            (esr >> ESR_SAS_SHIFT) & 0x3,
            case.sas,
            "{}: SAS",
            case.label
        );
        assert_eq!((esr & ESR_SSE_BIT) != 0, case.sse, "{}: SSE", case.label);
        assert_eq!(
            (esr >> ESR_SRT_SHIFT) & 0x1f,
            case.srt,
            "{}: SRT",
            case.label
        );
        assert_eq!((esr & ESR_SF_BIT) != 0, case.sf, "{}: SF", case.label);
        assert_eq!((esr & ESR_AR_BIT) != 0, case.ar, "{}: AR", case.label);
        assert_eq!((esr & ESR_WNR_BIT) != 0, case.wnr, "{}: WnR", case.label);
    }

    let excluded = [
        ("ldr pre-index", 0xf840_8c23u32),
        ("ldr post-index", 0xf840_8423),
        ("str pre-index", 0xf81f_0c23),
        ("stp", 0xa900_0c22),
        ("ldp", 0xa940_0c22),
        ("ldr d0 (FP)", 0xfd40_0020),
        ("str s0 (FP)", 0xbd00_0020),
        ("ldxr", 0xc85f_7c23),
        ("ldaxr", 0xc85f_fc23),
        ("stxr", 0xc804_7c23),
        ("stlxr", 0xc804_fc23),
        ("ldadd", 0xf822_0023),
        ("swp", 0xf822_8023),
        ("cas", 0xc8a2_7c23),
        ("prfm uimm", 0xf980_0020),
        ("prfum", 0xf89f_8020),
        ("prfm reg", 0xf8a2_6820),
    ];
    for (label, word) in excluded {
        let mut h = build_stage2_harness(ExceptionLevel::El1, true);
        write_phys_words(&mut h.machine, CODE_PA, &[word]);
        let chip = h.machine.chip_mut(ChipId(0)).expect("chip");
        set_r(chip.emu_mut(), "x1", DATA_VA);
        let _ex = chip.run_instructions(1).expect(label);
        let esr = get_r(chip.emu(), "esr_el2");
        assert_eq!(esr >> ESR_EC_SHIFT, EC_DABT_LOWER, "{label}: EC");
        assert_eq!(esr & ESR_ISV_BIT, 0, "{label}: expected ISV=0");
        assert_eq!(esr & 0x01ff_c000, 0, "{label}: ISS[24:14] must be 0");
    }

    // Unaligned PC must also leave ISV = 0.
    {
        let mut h = build_stage2_harness(ExceptionLevel::El1, true);
        write_phys_words(&mut h.machine, CODE_PA + 2, &[INSN_LDR_X3_X1_16]);
        let chip = h.machine.chip_mut(ChipId(0)).expect("chip");
        chip.emu_mut().set_pc(Address::new(RAM, CODE_VA + 2));
        set_r(chip.emu_mut(), "x1", DATA_VA);
        let _ex = chip.run_instructions(1).expect("unaligned pc");
        assert_eq!(get_r(chip.emu(), "esr_el2") & ESR_ISV_BIT, 0);
    }
}

#[test]
fn a64_sync_dirty_resets_across_all_three_snapshot_restore_paths() {
    let mut m = aarch64_virt_with_ram(A64S2Dec::new(true), 0x10_000).expect("machine");
    let isb_addr = RAM_BASE + 0x10;
    write_phys_words(&mut m, RAM_BASE, &[INSN_NOP]);
    write_phys_words(&mut m, isb_addr, &[INSN_ISB, INSN_NOP]);

    let chip = m.chip_mut(ChipId(0)).expect("chip");
    chip.set_priv_guard(PrivGuard::disabled());
    chip.set_auto_sync_paging(true);
    chip.emu_mut().set_pc(Address::new(RAM, isb_addr));

    let chip_snap = chip.snapshot().expect("chip snap");
    let fast_snap = chip.capture_fast_core_snapshot(false).expect("fast snap");
    let v4_snap = SnapshotV4::capture(&mut m).expect("v4 snap");

    // Helper: run a NOP via `Chip::run_instructions` to clear `a64_sync_dirty`, then confirm a
    // direct `emu_mut().run(1)` on `ISB` skips the `SyncPaging` host exit.
    let clear_dirty_and_verify_skip = |m: &mut Machine| {
        let c = m.chip_mut(ChipId(0)).expect("chip");
        c.emu_mut().set_pc(Address::new(RAM, RAM_BASE));
        let _ex = c.run_instructions(1).expect("nop");
        c.emu_mut().set_pc(Address::new(RAM, isb_addr));
        let exit = c.emu_mut().run(1);
        assert!(
            !matches!(exit, EmuExit::HostTrap(_)),
            "expected clean ISB to skip SyncPaging, got {exit:?}"
        );
    };

    let assert_isb_triggers_sync = |m: &mut Machine, label: &str| {
        let c = m.chip_mut(ChipId(0)).expect("chip");
        c.emu_mut().set_pc(Address::new(RAM, isb_addr));
        let exit = c.emu_mut().run(1);
        assert!(
            matches!(exit, EmuExit::HostTrap(_)),
            "{label}: expected restored a64_sync_dirty=true to trigger SyncPaging on ISB, got {exit:?}"
        );
    };

    clear_dirty_and_verify_skip(&mut m);
    let _rep = m
        .chip_mut(ChipId(0))
        .expect("chip")
        .restore_fast_core_snapshot_report(&fast_snap)
        .expect("restore fast");
    assert_isb_triggers_sync(&mut m, "FastCoreSnapshot");

    clear_dirty_and_verify_skip(&mut m);
    m.chip_mut(ChipId(0))
        .expect("chip")
        .restore(&chip_snap)
        .expect("restore chip");
    assert_isb_triggers_sync(&mut m, "ChipSnapshot");

    clear_dirty_and_verify_skip(&mut m);
    v4_snap.apply_to(&mut m).expect("apply v4");
    assert_isb_triggers_sync(&mut m, "SnapshotV4");
}

#[test]
fn snapshot_v4_save_file_is_atomic_and_leaves_no_temp_files() {
    let mut m = aarch64_virt_with_ram(A64S2Dec::new(true), 0x10_000).expect("machine");
    let snap = SnapshotV4::capture(&mut m).expect("capture");
    let dir = std::env::temp_dir().join(format!("gndli-w11-snap-{}", std::process::id()));
    let _old = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");

    let target = dir.join("state.snap");
    snap.save_file(&target).expect("first save");
    snap.save_file(&target).expect("overwrite save");
    let loaded = SnapshotV4::load_file(&target).expect("load");
    assert_eq!(loaded.to_bytes().expect("b1"), snap.to_bytes().expect("b2"));

    // Reject directory destination and ensure zero stray `.gndli-snap-*` files remain.
    assert!(snap.save_file(&dir).is_err());
    #[cfg(unix)]
    {
        let link = dir.join("link.snap");
        std::os::unix::fs::symlink(&target, &link).expect("symlink");
        assert!(snap.save_file(&link).is_err());
        assert!(SnapshotV4::load_file(&link).is_err());
        let _rm_link = std::fs::remove_file(&link);
    }
    let entries: Vec<String> = std::fs::read_dir(&dir)
        .expect("readdir")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["state.snap".to_string()]);
    let _rm = std::fs::remove_dir_all(&dir);
}
