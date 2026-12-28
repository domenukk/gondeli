//! Shared synthetic offline decoder for `v2_apex_sys`.

#![forbid(unsafe_code)]

use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};

pub const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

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

fn make_toy_isa(arch: ArchId, with_a64_sysregs: bool) -> IsaInfo {
    let mut reg_defs = vec![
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
            name: "a0".into(),
            offset: 16,
            size: 8,
        },
        RegisterDef {
            name: "a1".into(),
            offset: 24,
            size: 8,
        },
        RegisterDef {
            name: "SP".into(),
            offset: 32,
            size: 8,
        },
        RegisterDef {
            name: "PC".into(),
            offset: 40,
            size: 8,
        },
    ];
    if with_a64_sysregs {
        reg_defs.extend([
            RegisterDef {
                name: "currentel".into(),
                offset: 48,
                size: 8,
            },
            RegisterDef {
                name: "spsel".into(),
                offset: 56,
                size: 8,
            },
            RegisterDef {
                name: "daif".into(),
                offset: 64,
                size: 8,
            },
            RegisterDef {
                name: "sctlr_el1".into(),
                offset: 72,
                size: 8,
            },
            RegisterDef {
                name: "vbar_el2".into(),
                offset: 80,
                size: 8,
            },
        ]);
    }
    IsaInfo {
        language_id: format!("toy:{arch:?}"),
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
        registers: RegisterMap::new(REG, reg_defs),
        context_fields: Vec::new(),
        user_ops: vec![
            "halt".into(),              // 0
            "CallSecureMonitor".into(), // 1
            "CallHyperVisor".into(),    // 2
            "ExceptionReturn".into(),   // 3
            "mret".into(),              // 4
            "sret".into(),              // 5
        ],
        program_counter: Some("PC".into()),
        stack_pointer: Some("SP".into()),
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        max_inst_len: 1,
        unique_base: 0,
        unique_mask: 0,
    }
}

/// 1-byte synthetic decoder:
/// - `0x00`: nop
/// - `0x01`: x0 += 1
/// - `0x02`: halt (CALLOTHER 0)
/// - `0x03`: smc #0 (CALLOTHER 1)
/// - `0x04`: hvc #0 (CALLOTHER 2)
/// - `0x05`: eret (CALLOTHER 3)
/// - `0x06`: mret (CALLOTHER 4)
/// - `0x07`: sret (CALLOTHER 5)
/// - `0x08`: msr sctlr_el1, x0 (mnemonic + Copy into offset 72)
/// - `0x09`: empty-mnemonic exec_only Copy into sctlr_el1 (offset 72)
/// - `0x0a`: HLT (x86 mnemonic with no CALLOTHER, loops in place)
/// - `0x0b`: IRETQ (x86 mnemonic)
/// - `0x0c`: csrw satp, a0 (RISC-V mnemonic)
/// - `0x0d`: a1 += 1
/// - `0x0e`: rfeia sp! (ARM mnemonic)
pub struct ToyDecoder {
    info: IsaInfo,
}

impl ToyDecoder {
    pub fn new(arch: ArchId, with_a64_sysregs: bool) -> Arc<Self> {
        Arc::new(Self {
            info: make_toy_isa(arch, with_a64_sysregs),
        })
    }
}

fn callother(id: u64) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::CallOther,
        output: None,
        inputs: vec![vn_const(id, 4)],
        target_space: None,
        user_op: Some(UserOpId(id as u32)),
    }
}

impl Decoder for ToyDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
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
        let Some(&op) = bytes.first() else {
            return Err(SleighError::Decode {
                addr,
                detail: "empty fetch".into(),
            });
        };
        let (mnem, operands, ops) = match op {
            0x00 => ("nop", "", vec![]),
            0x01 => (
                "add",
                "x0, x0, #1",
                vec![PcodeInst {
                    op: PcodeOp::IntAdd,
                    output: Some(vn_reg(0, 8)),
                    inputs: vec![vn_reg(0, 8), vn_const(1, 8)],
                    target_space: None,
                    user_op: None,
                }],
            ),
            0x02 => ("hlt", "", vec![callother(0)]),
            0x03 => ("smc", "#0", vec![callother(1)]),
            0x04 => ("hvc", "#0", vec![callother(2)]),
            0x05 => ("eret", "", vec![callother(3)]),
            0x06 => ("mret", "", vec![callother(4)]),
            0x07 => ("sret", "", vec![callother(5)]),
            0x08 => (
                "msr",
                "sctlr_el1, x0",
                vec![PcodeInst {
                    op: PcodeOp::Copy,
                    output: Some(vn_reg(72, 8)),
                    inputs: vec![vn_reg(0, 8)],
                    target_space: None,
                    user_op: None,
                }],
            ),
            0x09 => (
                "",
                "",
                vec![PcodeInst {
                    op: PcodeOp::Copy,
                    output: Some(vn_reg(72, 8)),
                    inputs: vec![vn_reg(0, 8)],
                    target_space: None,
                    user_op: None,
                }],
            ),
            0x0a => ("HLT", "", vec![]),
            0x0b => ("IRETQ", "", vec![]),
            0x0c => ("csrw", "satp, a0", vec![]),
            0x0d => (
                "addi",
                "a1, a1, 1",
                vec![PcodeInst {
                    op: PcodeOp::IntAdd,
                    output: Some(vn_reg(24, 8)),
                    inputs: vec![vn_reg(24, 8), vn_const(1, 8)],
                    target_space: None,
                    user_op: None,
                }],
            ),
            0x0e => ("rfeia", "sp!", vec![]),
            0x0f => (
                "str",
                "w1, [x0]",
                vec![PcodeInst {
                    op: PcodeOp::Store,
                    output: None,
                    inputs: vec![vn_const(u64::from(RAM.0), 4), vn_reg(0, 8), vn_reg(8, 4)],
                    target_space: Some(RAM),
                    user_op: None,
                }],
            ),
            0x10 => (
                "",
                "",
                vec![PcodeInst {
                    op: PcodeOp::Branch,
                    output: None,
                    inputs: vec![Varnode {
                        space: addr.space,
                        offset: addr.offset,
                        size: 8,
                    }],
                    target_space: None,
                    user_op: None,
                }],
            ),
            0x11 => ("msr", "vbar_el2, x0", vec![]),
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
            mnemonic: mnem.into(),
            operands_text: operands.into(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}
