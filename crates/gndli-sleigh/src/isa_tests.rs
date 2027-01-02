//! Unit tests verifying `CONTRACT_W1` §3 invariant enforcement in `CompiledIsa::decode`.

use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, Varnode};

use crate::backend::{RawDecoded, SleighBackend};
use crate::context::{ContextFieldDef, ContextState};
use crate::error::SleighError;
use crate::isa::{CompileConfig, CompiledIsa};
use crate::model::{PcodeInst, PcodeOp, RegisterDef, SpaceDef};

struct MockBackend {
    spaces: Vec<SpaceDef>,
    user_ops: Vec<String>,
    response: RawDecoded,
}

impl SleighBackend for MockBackend {
    fn backend_tag(&self) -> &'static str {
        "mock"
    }
    fn spec_fingerprint(&self) -> [u8; 32] {
        [7u8; 32]
    }
    fn spaces(&self) -> &[SpaceDef] {
        &self.spaces
    }
    fn default_space(&self) -> AddressSpaceId {
        AddressSpaceId(1)
    }
    fn registers(&self) -> &[RegisterDef] {
        &[]
    }
    fn context_fields(&self) -> &[ContextFieldDef] {
        &[]
    }
    fn user_ops(&self) -> &[String] {
        &self.user_ops
    }
    fn context_len(&self) -> usize {
        4
    }
    fn max_inst_len(&self) -> u8 {
        16
    }
    fn unique_base(&self) -> u64 {
        0
    }
    fn unique_mask(&self) -> u32 {
        0
    }
    fn is_big_endian(&self) -> bool {
        false
    }
    fn decode_raw(
        &self,
        _addr: Address,
        _bytes: &[u8],
        _ctx: ContextState,
    ) -> Result<RawDecoded, SleighError> {
        Ok(self.response.clone())
    }
    fn serialize_backend(&self) -> Result<Vec<u8>, SleighError> {
        Ok(Vec::new())
    }
}

fn make_isa(response: RawDecoded) -> CompiledIsa {
    let backend = MockBackend {
        spaces: vec![
            SpaceDef {
                id: AddressSpaceId(0),
                name: "const".to_string(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: AddressSpaceId(1),
                name: "ram".to_string(),
                kind: AddressSpaceKind::Ram,
                addr_bytes: 8,
                wordsize: 1,
                is_default: true,
                big_endian: false,
            },
            SpaceDef {
                id: AddressSpaceId(2),
                name: "register".to_string(),
                kind: AddressSpaceKind::Register,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
        ],
        user_ops: vec!["trap".to_string()],
        response,
    };
    CompiledIsa::assemble(
        Arc::new(backend),
        "mock".to_string(),
        CompileConfig::default(),
    )
    .expect("assemble mock")
}

fn base_raw(ops: Vec<PcodeInst>) -> RawDecoded {
    RawDecoded {
        len: 2,
        delay_slot_bytes: 0,
        mnemonic: "m".to_string(),
        operands_text: String::new(),
        ops,
        context_effects: Vec::new(),
    }
}

#[test]
fn rejects_zero_len_and_overlong() {
    let addr = Address {
        space: AddressSpaceId(1),
        offset: 0,
    };
    let mut raw = base_raw(Vec::new());
    raw.len = 0;
    let isa = make_isa(raw);
    assert!(matches!(
        isa.decode(addr, &[0, 0], ContextState::ZERO),
        Err(SleighError::InvariantViolation { .. })
    ));

    let mut raw2 = base_raw(Vec::new());
    raw2.len = 5;
    let isa2 = make_isa(raw2);
    assert!(matches!(
        isa2.decode(addr, &[0, 0], ContextState::ZERO),
        Err(SleighError::InvariantViolation { .. })
    ));
}

#[test]
fn rejects_zero_size_varnode_and_missing_target_space() {
    let addr = Address {
        space: AddressSpaceId(1),
        offset: 0,
    };
    let reg = Varnode {
        space: AddressSpaceId(2),
        offset: 0,
        size: 8,
    };
    let zero = Varnode {
        space: AddressSpaceId(2),
        offset: 0,
        size: 0,
    };
    let isa_zero = make_isa(base_raw(vec![PcodeInst {
        op: PcodeOp::Copy,
        output: Some(zero),
        inputs: vec![reg],
        target_space: None,
        user_op: None,
    }]));
    assert!(matches!(
        isa_zero.decode(addr, &[0, 0], ContextState::ZERO),
        Err(SleighError::InvariantViolation { .. })
    ));

    let isa_no_sp = make_isa(base_raw(vec![PcodeInst {
        op: PcodeOp::Load,
        output: Some(reg),
        inputs: vec![
            Varnode {
                space: AddressSpaceId(0),
                offset: 1,
                size: 4,
            },
            reg,
        ],
        target_space: None,
        user_op: None,
    }]));
    assert!(matches!(
        isa_no_sp.decode(addr, &[0, 0], ContextState::ZERO),
        Err(SleighError::InvariantViolation { .. })
    ));

    let isa_const_sp = make_isa(base_raw(vec![PcodeInst {
        op: PcodeOp::Store,
        output: None,
        inputs: vec![
            Varnode {
                space: AddressSpaceId(0),
                offset: 0,
                size: 4,
            },
            reg,
            reg,
        ],
        target_space: Some(AddressSpaceId(0)),
        user_op: None,
    }]));
    assert!(matches!(
        isa_const_sp.decode(addr, &[0, 0], ContextState::ZERO),
        Err(SleighError::InvariantViolation { .. })
    ));
}

#[test]
fn validates_relative_branch_bounds() {
    let addr = Address {
        space: AddressSpaceId(1),
        offset: 0,
    };
    let rel = |delta: i64| PcodeInst {
        op: PcodeOp::Branch,
        output: None,
        inputs: vec![Varnode {
            space: AddressSpaceId(0),
            offset: delta as u64,
            size: 8,
        }],
        target_space: None,
        user_op: None,
    };

    // Valid: 1 op, delta = +1 -> resolves to ops.len() (1).
    assert!(
        make_isa(base_raw(vec![rel(1)]))
            .decode(addr, &[0, 0], ContextState::ZERO)
            .is_ok()
    );

    // Invalid: resolves to -1.
    assert!(matches!(
        make_isa(base_raw(vec![rel(-1)])).decode(addr, &[0, 0], ContextState::ZERO),
        Err(SleighError::InvariantViolation { .. })
    ));

    // Invalid: resolves to 2 > ops.len() (1).
    assert!(matches!(
        make_isa(base_raw(vec![rel(2)])).decode(addr, &[0, 0], ContextState::ZERO),
        Err(SleighError::InvariantViolation { .. })
    ));

    // Valid: 4-byte negative sign-extended offset (-1) from op index 1 -> 0.
    let rel4 = PcodeInst {
        op: PcodeOp::Branch,
        output: None,
        inputs: vec![Varnode {
            space: AddressSpaceId(0),
            offset: 0xffff_ffff,
            size: 4,
        }],
        target_space: None,
        user_op: None,
    };
    assert!(
        make_isa(base_raw(vec![rel(2), rel4]))
            .decode(addr, &[0, 0], ContextState::ZERO)
            .is_ok()
    );

    // Invalid: missing user_op on CallOther.
    let bad_co = PcodeInst {
        op: PcodeOp::CallOther,
        output: None,
        inputs: vec![Varnode {
            space: AddressSpaceId(0),
            offset: 0,
            size: 4,
        }],
        target_space: None,
        user_op: None,
    };
    assert!(matches!(
        make_isa(base_raw(vec![bad_co])).decode(addr, &[0, 0], ContextState::ZERO),
        Err(SleighError::InvariantViolation { .. })
    ));
}

#[test]
fn as_exec_only_releases_display_buffer_capacity() {
    let addr = Address {
        space: AddressSpaceId(1),
        offset: 0,
    };
    let mut raw = base_raw(Vec::new());
    raw.mnemonic = "ADD".to_string();
    raw.operands_text = "RAX, qword ptr [RBP - 0x10]".to_string();
    let full = make_isa(raw);
    let exec = full.as_exec_only();
    let inst = exec
        .decode(addr, &[0, 0], ContextState::ZERO)
        .expect("decode");
    assert!(inst.mnemonic.is_empty());
    assert_eq!(inst.mnemonic.capacity(), 0);
    assert!(inst.operands_text.is_empty());
    assert_eq!(inst.operands_text.capacity(), 0);
}
