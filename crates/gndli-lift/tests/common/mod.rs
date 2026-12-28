//! Shared mock decoder and fixture helpers for `gndli-lift` offline integration tests.

use std::sync::atomic::{AtomicU64, Ordering};

use gndli_core::{
    AddrRange, Address, AddressSpaceId, AddressSpaceKind, ArchId, DEFAULT_RAM_SPACE, Endianness,
    MemoryImage, Perms, ProgramDb, Provenance, ProvenanceKind, Segment, Varnode,
};
use gndli_sleigh::{
    ContextFieldDef, ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};

pub const RAM: AddressSpaceId = DEFAULT_RAM_SPACE;
pub const REG: AddressSpaceId = AddressSpaceId(1);
pub const CONST: AddressSpaceId = AddressSpaceId(2);
pub const UNIQUE: AddressSpaceId = AddressSpaceId(3);

pub fn prov() -> Provenance {
    Provenance::certain(ProvenanceKind::Loader, "test")
}

pub fn addr(offset: u64) -> Address {
    Address::new(RAM, offset)
}

pub fn vn_ram(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: RAM,
        offset,
        size,
    }
}

pub fn vn_const(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST,
        offset,
        size,
    }
}

pub fn vn_reg(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: REG,
        offset,
        size,
    }
}

pub fn op(kind: PcodeOp, output: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op: kind,
        output,
        inputs,
        target_space: None,
        user_op: None,
    }
}

pub fn op_callother(uid: u32) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::CallOther,
        output: None,
        inputs: vec![vn_const(u64::from(uid), 4)],
        target_space: None,
        user_op: Some(UserOpId(uid)),
    }
}

pub fn mock_isa_info(arch: ArchId) -> IsaInfo {
    let spaces = vec![
        SpaceDef {
            id: RAM,
            name: "ram".to_string(),
            kind: AddressSpaceKind::Ram,
            addr_bytes: 8,
            wordsize: 1,
            is_default: true,
            big_endian: false,
        },
        SpaceDef {
            id: REG,
            name: "register".to_string(),
            kind: AddressSpaceKind::Register,
            addr_bytes: 4,
            wordsize: 1,
            is_default: false,
            big_endian: false,
        },
        SpaceDef {
            id: CONST,
            name: "const".to_string(),
            kind: AddressSpaceKind::Constant,
            addr_bytes: 8,
            wordsize: 1,
            is_default: false,
            big_endian: false,
        },
        SpaceDef {
            id: UNIQUE,
            name: "unique".to_string(),
            kind: AddressSpaceKind::Unique,
            addr_bytes: 4,
            wordsize: 1,
            is_default: false,
            big_endian: false,
        },
    ];
    let context_fields = vec![
        ContextFieldDef {
            name: "TMode".to_string(),
            low_bit: 0,
            high_bit: 0,
            noflow: false,
            default_value: 0,
        },
        ContextFieldDef {
            name: "condit".to_string(),
            low_bit: 5,
            high_bit: 8,
            noflow: true,
            default_value: 0,
        },
    ];
    IsaInfo {
        language_id: "mock:LE:64".to_string(),
        arch,
        endian: Endianness::Little,
        addr_bits: 64,
        spaces,
        default_space: RAM,
        const_space: CONST,
        register_space: REG,
        unique_space: UNIQUE,
        registers: RegisterMap::new(REG, Vec::new()),
        context_fields,
        user_ops: vec![
            "unmodeled_op".to_string(),
            "stubbed_op".to_string(),
            "trap".to_string(),
        ],
        program_counter: None,
        stack_pointer: None,
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::from_words([0b1_1110_0000, 0, 0, 0]),
        max_inst_len: 15,
        unique_base: 0,
        unique_mask: 0,
    }
}

/// Toy byte-driven decoder:
/// - `0x00`: 1-byte `NOP` (0 ops)
/// - `0x01`: 1-byte `RET`
/// - `0x02 imm`: 2-byte `MOV r0, imm` (for overlap tests when jumping to byte 1)
/// - `0x03 b0 b1 b2`: 4-byte `MOV32 r0, ...`
/// - `0x04 target_u16_le`: 3-byte `JMP target` (direct `Branch`)
/// - `0x05 target_u16_le`: 3-byte `JCC target` (direct `CBranch` on `reg(0)`)
/// - `0x06 target_u16_le`: 3-byte `CALL target`
/// - `0x07`: 1-byte `JMPIND` (`BranchInd`)
/// - `0x08`: 1-byte `CALLIND` (`CallInd`)
/// - `0x09`: 1-byte `REP` (intra-insn `CBranch(const +2)` + `Copy` + `Branch(const -2)`)
/// - `0x0a`: 1-byte `CMOV` (intra-insn `CBranch(const +2)` + `Copy`)
/// - `0x0b target_u16_le`: 3-byte `JMP_PRED` (`CBranch(const +2)` + `Branch(ram:target)`)
/// - `0x0c target_u16_le`: 3-byte `JNEVER` (`CBranch(ram:target, const 0)`)
/// - `0x0d target_u16_le`: 3-byte `JALWAYS` (`CBranch(ram:target, const 1)`)
/// - `0x0e`: 1-byte `SPIN` (`Branch(const 0)`)
/// - `0x0f <14 bytes>`: 15-byte `LONG15` (sum of bytes in `Copy` const)
/// - `0x10 uid`: 2-byte `USEROP uid` (`CallOther`)
/// - `0x11 target_u16_le ds_len`: 4-byte `JMP_DS` (`Branch` with `delay_slot_bytes = ds_len`)
/// - `0x12 target_u16_le`: 3-byte `BLX_THUMB` (`Call` + `globalset(target, TMode=1)`)
/// - `0x13`: 1-byte `IT_START` (sets `next_context` `condit = 1`)
/// - `0x14 target_u16_le ds_len`: 4-byte `JCC_DS` (`CBranch` with `delay_slot_bytes = ds_len`)
/// - `0x15 target_u16_le`: 3-byte `BLX_ARM` (`Call` + `globalset(target, TMode=0)`)
/// - `0xff`: decode error
///
/// Under `TMode == 1`, `0x00` decodes as 2-byte `THUMB_NOP` (`len = 2`) and `0x01` as 2-byte
/// `THUMB_RET` (if `>= 2` bytes available), making ARM vs Thumb decoding visibly distinct.
pub struct MockDecoder {
    info: IsaInfo,
    digest: [u8; 32],
    decode_calls: AtomicU64,
}

impl MockDecoder {
    pub fn new(arch: ArchId, digest_tag: u8) -> Self {
        Self {
            info: mock_isa_info(arch),
            digest: [digest_tag; 32],
            decode_calls: AtomicU64::new(0),
        }
    }

    pub fn calls(&self) -> u64 {
        self.decode_calls.load(Ordering::Relaxed)
    }
}

fn read_u16_le(bytes: &[u8], addr: Address) -> Result<u64, SleighError> {
    if bytes.len() < 2 {
        return Err(SleighError::NoMatch {
            addr,
            available: bytes.len(),
        });
    }
    Ok(u64::from(u16::from_le_bytes([bytes[0], bytes[1]])))
}

impl Decoder for MockDecoder {
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        self.decode_calls.fetch_add(1, Ordering::Relaxed);
        let Some(&opc) = bytes.first() else {
            return Err(SleighError::NoMatch { addr, available: 0 });
        };
        let is_thumb = (ctx.words[0] & 1) != 0;
        let cleared = ctx.apply_noflow_clear(self.info.noflow_mask, self.info.default_context);
        let make = |len: u8, mnem: &str, ops: Vec<PcodeInst>| DecodedInst {
            addr,
            len,
            mnemonic: mnem.to_string(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: cleared,
            context_commits: Vec::new(),
        };

        if is_thumb && opc == 0x00 && bytes.len() >= 2 {
            return Ok(make(2, "THUMB_NOP", Vec::new()));
        }
        if is_thumb && opc == 0x01 && bytes.len() >= 2 {
            return Ok(make(
                2,
                "THUMB_RET",
                vec![op(PcodeOp::Return, None, vec![vn_reg(0, 8)])],
            ));
        }

        match opc {
            0x00 => Ok(make(1, "NOP", Vec::new())),
            0x01 => Ok(make(
                1,
                "RET",
                vec![op(PcodeOp::Return, None, vec![vn_reg(0, 8)])],
            )),
            0x02 => {
                if bytes.len() < 2 {
                    return Err(SleighError::NoMatch {
                        addr,
                        available: bytes.len(),
                    });
                }
                Ok(make(
                    2,
                    "MOV",
                    vec![op(
                        PcodeOp::Copy,
                        Some(vn_reg(0, 1)),
                        vec![vn_const(u64::from(bytes[1]), 1)],
                    )],
                ))
            }
            0x03 => {
                if bytes.len() < 4 {
                    return Err(SleighError::NoMatch {
                        addr,
                        available: bytes.len(),
                    });
                }
                let imm = u32::from_le_bytes([bytes[1], bytes[2], bytes[3], 0]);
                Ok(make(
                    4,
                    "MOV32",
                    vec![op(
                        PcodeOp::Copy,
                        Some(vn_reg(0, 4)),
                        vec![vn_const(u64::from(imm), 4)],
                    )],
                ))
            }
            0x04 => {
                let target = read_u16_le(&bytes[1..], addr)?;
                Ok(make(
                    3,
                    "JMP",
                    vec![op(PcodeOp::Branch, None, vec![vn_ram(target, 8)])],
                ))
            }
            0x05 => {
                let target = read_u16_le(&bytes[1..], addr)?;
                Ok(make(
                    3,
                    "JCC",
                    vec![op(
                        PcodeOp::CBranch,
                        None,
                        vec![vn_ram(target, 8), vn_reg(0, 1)],
                    )],
                ))
            }
            0x06 => {
                let target = read_u16_le(&bytes[1..], addr)?;
                Ok(make(
                    3,
                    "CALL",
                    vec![op(PcodeOp::Call, None, vec![vn_ram(target, 8)])],
                ))
            }
            0x07 => Ok(make(
                1,
                "JMPIND",
                vec![op(PcodeOp::BranchInd, None, vec![vn_reg(0, 8)])],
            )),
            0x08 => Ok(make(
                1,
                "CALLIND",
                vec![op(PcodeOp::CallInd, None, vec![vn_reg(0, 8)])],
            )),
            0x09 => {
                // 0: CBranch(const +3, r0) -> exit (3)
                // 1: Copy r1, r2
                // 2: Branch(const -2) -> 0
                let neg2 = u64::from((-2i32) as u32);
                Ok(make(
                    1,
                    "REP_MOVSB",
                    vec![
                        op(PcodeOp::CBranch, None, vec![vn_const(3, 4), vn_reg(0, 1)]),
                        op(PcodeOp::Copy, Some(vn_reg(8, 8)), vec![vn_reg(16, 8)]),
                        op(PcodeOp::Branch, None, vec![vn_const(neg2, 4)]),
                    ],
                ))
            }
            0x0a => Ok(make(
                1,
                "CMOV",
                vec![
                    op(PcodeOp::CBranch, None, vec![vn_const(2, 4), vn_reg(0, 1)]),
                    op(PcodeOp::Copy, Some(vn_reg(8, 8)), vec![vn_reg(16, 8)]),
                ],
            )),
            0x0b => {
                let target = read_u16_le(&bytes[1..], addr)?;
                Ok(make(
                    3,
                    "JMP_PRED",
                    vec![
                        op(PcodeOp::CBranch, None, vec![vn_const(2, 4), vn_reg(0, 1)]),
                        op(PcodeOp::Branch, None, vec![vn_ram(target, 8)]),
                    ],
                ))
            }
            0x0c => {
                let target = read_u16_le(&bytes[1..], addr)?;
                Ok(make(
                    3,
                    "JNEVER",
                    vec![op(
                        PcodeOp::CBranch,
                        None,
                        vec![vn_ram(target, 8), vn_const(0, 1)],
                    )],
                ))
            }
            0x0d => {
                let target = read_u16_le(&bytes[1..], addr)?;
                Ok(make(
                    3,
                    "JALWAYS",
                    vec![op(
                        PcodeOp::CBranch,
                        None,
                        vec![vn_ram(target, 8), vn_const(1, 1)],
                    )],
                ))
            }
            0x0e => Ok(make(
                1,
                "SPIN",
                vec![op(PcodeOp::Branch, None, vec![vn_const(0, 4)])],
            )),
            0x0f => {
                if bytes.len() < 15 {
                    return Err(SleighError::NoMatch {
                        addr,
                        available: bytes.len(),
                    });
                }
                let last = u64::from(bytes[14]);
                Ok(make(
                    15,
                    "LONG15",
                    vec![op(
                        PcodeOp::Copy,
                        Some(vn_reg(0, 1)),
                        vec![vn_const(last, 1)],
                    )],
                ))
            }
            0x10 => {
                if bytes.len() < 2 {
                    return Err(SleighError::NoMatch {
                        addr,
                        available: bytes.len(),
                    });
                }
                Ok(make(2, "USEROP", vec![op_callother(u32::from(bytes[1]))]))
            }
            0x11 => {
                if bytes.len() < 4 {
                    return Err(SleighError::NoMatch {
                        addr,
                        available: bytes.len(),
                    });
                }
                let target = read_u16_le(&bytes[1..], addr)?;
                let ds_len = bytes[3];
                let mut ops = Vec::new();
                if ds_len > 0 && bytes.len() >= 4 + usize::from(ds_len) {
                    ops.push(op(
                        PcodeOp::Copy,
                        Some(vn_reg(0, 1)),
                        vec![vn_const(u64::from(bytes[4]), 1)],
                    ));
                }
                ops.push(op(PcodeOp::Branch, None, vec![vn_ram(target, 8)]));
                let mut d = make(4, "JMP_DS", ops);
                d.delay_slot_bytes = ds_len;
                Ok(d)
            }
            0x12 => {
                let target = read_u16_le(&bytes[1..], addr)?;
                let mut d = make(
                    3,
                    "BLX_THUMB",
                    vec![op(PcodeOp::Call, None, vec![vn_ram(target, 8)])],
                );
                let mask = ContextState::from_words([1, 0, 0, 0]);
                d.context_commits
                    .push((Address::new(addr.space, target), mask, mask));
                Ok(d)
            }
            0x13 => {
                let mut d = make(1, "IT_START", Vec::new());
                d.next_context = ContextState::from_words([cleared.words[0] | (1 << 5), 0, 0, 0]);
                Ok(d)
            }
            0x14 => {
                if bytes.len() < 4 {
                    return Err(SleighError::NoMatch {
                        addr,
                        available: bytes.len(),
                    });
                }
                let target = read_u16_le(&bytes[1..], addr)?;
                let mut d = make(
                    4,
                    "JCC_DS",
                    vec![op(
                        PcodeOp::CBranch,
                        None,
                        vec![vn_ram(target, 8), vn_reg(0, 1)],
                    )],
                );
                d.delay_slot_bytes = bytes[3];
                Ok(d)
            }
            0x15 => {
                let target = read_u16_le(&bytes[1..], addr)?;
                let mut d = make(
                    3,
                    "BLX_ARM",
                    vec![op(PcodeOp::Call, None, vec![vn_ram(target, 8)])],
                );
                let mask = ContextState::from_words([1, 0, 0, 0]);
                d.context_commits.push((
                    Address::new(addr.space, target),
                    mask,
                    ContextState::ZERO,
                ));
                Ok(d)
            }
            _ => Err(SleighError::NoMatch {
                addr,
                available: bytes.len(),
            }),
        }
    }

    fn spec_digest(&self) -> [u8; 32] {
        self.digest
    }

    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }
}

pub fn db_with_code(arch: ArchId, base: u64, code: &[u8]) -> ProgramDb {
    let mut db = ProgramDb::new(arch, Endianness::Little);
    let range = AddrRange::from_len(RAM, base, code.len() as u64).expect("valid range");
    let seg = Segment::initialized(range, Perms::RX, ".text", None, code.to_vec(), prov())
        .expect("valid seg");
    let mut tx = db.begin();
    tx.add_segment(seg).expect("add segment");
    let _rev = tx.commit().expect("commit");
    db
}

pub fn mem_with_code(base: u64, code: &[u8]) -> MemoryImage {
    let mut mem = MemoryImage::new();
    let range = AddrRange::from_len(RAM, base, code.len() as u64).expect("valid range");
    let seg = Segment::initialized(range, Perms::RWX, ".text", None, code.to_vec(), prov())
        .expect("valid seg");
    mem.add_segment(seg).expect("add seg");
    mem
}

pub fn push_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}
