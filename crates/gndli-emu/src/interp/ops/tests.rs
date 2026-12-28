//! Interpreter-level tests for `IntAdd`/`IntSub`/`IntMult` forwarding to
//! `CodeInjector::on_arith` (opt-in UBSan signed-overflow checks) on both the scalar fast path
//! and the generic RAM-operand path.

use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};

use crate::mem::{PAGE_SIZE, PagePerm};
use crate::sanitizer::CodeInjector;
use crate::user_sanitizers::{UbKind, UbsanChecker, UserSanitizerSuite};
use crate::{Emulator, EmulatorConfig};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);

const CODE_BASE: u64 = 0x1000;
const DATA_BASE: u64 = 0x4000;
const REG_BYTES: u32 = 8;
const ADDR_BYTES: u8 = 8;
const LANE_BYTES: u32 = 4;
const R0_OFFSET: u64 = 8;
const R1_OFFSET: u64 = 16;

/// Opcode byte: `R0:4 = R0:4 + R1:4` (register-only, scalar fast path).
const OP_ADD_REG: u8 = 0x01;
/// Opcode byte: `R0:4 = ram[DATA_BASE]:4 + R1:4` (RAM operand, generic path).
const OP_ADD_RAM: u8 = 0x02;
/// Opcode byte: `R0:4 = R0:4 - R1:4`.
const OP_SUB_REG: u8 = 0x03;
/// Opcode byte: `R0:4 = R0:4 * R1:4`.
const OP_MUL_REG: u8 = 0x04;

const I32_MAX: u128 = i32::MAX as u128;
const I32_MIN_BITS: u128 = 0x8000_0000;
const TWO: u128 = 2;

fn space(id: AddressSpaceId, name: &str, kind: AddressSpaceKind, is_default: bool) -> SpaceDef {
    SpaceDef {
        id,
        name: name.into(),
        kind,
        addr_bytes: ADDR_BYTES,
        wordsize: 1,
        big_endian: false,
        is_default,
    }
}

fn make_isa() -> IsaInfo {
    let reg_defs = ["PC", "R0", "R1"]
        .iter()
        .enumerate()
        .map(|(i, name)| RegisterDef {
            name: (*name).to_string(),
            offset: (i as u64) * u64::from(REG_BYTES),
            size: REG_BYTES,
        })
        .collect();
    IsaInfo {
        language_id: "ops-arith-test:LE:64".into(),
        arch: ArchId::X86_64,
        endian: Endianness::Little,
        addr_bits: 64,
        spaces: vec![
            space(CONST_SP, "const", AddressSpaceKind::Constant, false),
            space(RAM_SP, "ram", AddressSpaceKind::Ram, true),
            space(REG_SP, "register", AddressSpaceKind::Register, false),
            space(UNIQ_SP, "unique", AddressSpaceKind::Unique, false),
        ],
        default_space: RAM_SP,
        const_space: CONST_SP,
        register_space: REG_SP,
        unique_space: UNIQ_SP,
        registers: RegisterMap::new(REG_SP, reg_defs),
        context_fields: Vec::new(),
        user_ops: Vec::new(),
        program_counter: Some("PC".into()),
        stack_pointer: None,
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        max_inst_len: 4,
        unique_base: 0,
        unique_mask: 0,
    }
}

const fn vn(space: AddressSpaceId, offset: u64, size: u32) -> Varnode {
    Varnode {
        space,
        offset,
        size,
    }
}

struct ArithDecoder {
    info: IsaInfo,
}

impl Decoder for ArithDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x3c; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let opcode = *bytes
            .first()
            .ok_or(SleighError::NoMatch { addr, available: 0 })?;
        let r0 = vn(REG_SP, R0_OFFSET, LANE_BYTES);
        let r1 = vn(REG_SP, R1_OFFSET, LANE_BYTES);
        let (op, lhs) = match opcode {
            OP_ADD_REG => (PcodeOp::IntAdd, r0),
            OP_ADD_RAM => (PcodeOp::IntAdd, vn(RAM_SP, DATA_BASE, LANE_BYTES)),
            OP_SUB_REG => (PcodeOp::IntSub, r0),
            OP_MUL_REG => (PcodeOp::IntMult, r0),
            _ => return Err(SleighError::NoMatch { addr, available: 1 }),
        };
        Ok(DecodedInst {
            addr,
            len: 1,
            mnemonic: format!("{op:?}"),
            operands_text: String::new(),
            ops: vec![PcodeInst {
                op,
                output: Some(r0),
                inputs: vec![lhs, r1],
                target_space: None,
                user_op: None,
            }],
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

/// One observed `on_arith` callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ArithEvent {
    op: PcodeOp,
    lhs: u64,
    rhs: u64,
    width: u32,
}

/// Forwards hooks to a shared [`UserSanitizerSuite`] while recording every `on_arith` call.
struct RecordingSuite {
    suite: Arc<Mutex<UserSanitizerSuite>>,
    events: Arc<Mutex<Vec<ArithEvent>>>,
}

impl CodeInjector for RecordingSuite {
    fn on_arith(&mut self, addr: Address, op: PcodeOp, lhs: u64, rhs: u64, width: u32) {
        self.events.lock().expect("events").push(ArithEvent {
            op,
            lhs,
            rhs,
            width,
        });
        self.suite
            .lock()
            .expect("suite")
            .on_arith(addr, op, lhs, rhs, width);
    }
}

struct Harness {
    emu: Emulator,
    suite: Arc<Mutex<UserSanitizerSuite>>,
    events: Arc<Mutex<Vec<ArithEvent>>>,
}

impl Harness {
    fn new(check_signed_overflow: bool) -> Self {
        let mut emu = Emulator::new(
            Arc::new(ArithDecoder { info: make_isa() }),
            EmulatorConfig::default(),
        );
        for base in [CODE_BASE, DATA_BASE] {
            emu.mmu_mut()
                .map_range(
                    Address::new(RAM_SP, base),
                    PAGE_SIZE as u64,
                    PagePerm::RWX | PagePerm::INIT,
                )
                .expect("map");
        }
        emu.mmu_mut()
            .write_bytes(
                Address::new(RAM_SP, CODE_BASE),
                &[OP_ADD_REG, OP_ADD_RAM, OP_SUB_REG, OP_MUL_REG],
            )
            .expect("code");
        let mut ubsan = UbsanChecker::new();
        ubsan.set_check_signed_overflow(check_signed_overflow);
        let suite = Arc::new(Mutex::new(UserSanitizerSuite {
            ubsan: Some(ubsan),
            ..UserSanitizerSuite::default()
        }));
        let events = Arc::new(Mutex::new(Vec::new()));
        emu.set_code_injector(Some(Box::new(RecordingSuite {
            suite: Arc::clone(&suite),
            events: Arc::clone(&events),
        })));
        Self { emu, suite, events }
    }

    /// Executes the single instruction at `CODE_BASE + index` with the given `R0`/`R1`.
    fn step(&mut self, index: u64, r0: u128, r1: u128) {
        self.emu.set_pc(Address::new(RAM_SP, CODE_BASE + index));
        self.emu.set_reg("R0", r0).expect("r0");
        self.emu.set_reg("R1", r1).expect("r1");
        let _exit = self.emu.run(1);
    }

    fn ub_kinds(&self) -> Vec<u32> {
        let guard = self.suite.lock().expect("suite");
        guard.all_findings().iter().map(|f| f.aux).collect()
    }

    fn events(&self) -> Vec<ArithEvent> {
        self.events.lock().expect("events").clone()
    }
}

#[test]
fn fast_path_int_add_i32_max_plus_one_reports_when_enabled() {
    let mut h = Harness::new(true);
    h.step(0, I32_MAX, 1);
    assert_eq!(h.ub_kinds(), vec![UbKind::SignedAddOverflow as u32]);
    assert_eq!(
        h.events(),
        vec![ArithEvent {
            op: PcodeOp::IntAdd,
            lhs: i32::MAX as u64,
            rhs: 1,
            width: LANE_BYTES,
        }]
    );
    assert_eq!(
        h.emu.get_reg("R0").expect("r0") & u128::from(u32::MAX),
        I32_MIN_BITS
    );
}

#[test]
fn fast_path_int_add_i32_max_plus_one_quiet_when_disabled() {
    let mut h = Harness::new(false);
    h.step(0, I32_MAX, 1);
    assert!(h.ub_kinds().is_empty());
    assert_eq!(h.events().len(), 1);
    assert_eq!(
        h.emu.get_reg("R0").expect("r0") & u128::from(u32::MAX),
        I32_MIN_BITS
    );
}

#[test]
fn ram_operand_add_notifies_exactly_once() {
    let mut h = Harness::new(true);
    h.emu
        .mmu_mut()
        .write_bytes(Address::new(RAM_SP, DATA_BASE), &i32::MAX.to_le_bytes())
        .expect("data");
    h.step(1, 0, 1);
    assert_eq!(h.ub_kinds(), vec![UbKind::SignedAddOverflow as u32]);
    assert_eq!(h.events().len(), 1);
}

#[test]
fn sub_and_mul_overflow_report_when_enabled() {
    let mut h = Harness::new(true);
    h.step(2, I32_MIN_BITS, 1);
    h.step(3, I32_MAX, TWO);
    assert_eq!(
        h.ub_kinds(),
        vec![
            UbKind::SignedSubOverflow as u32,
            UbKind::SignedMulOverflow as u32,
        ]
    );
    assert_eq!(h.events().len(), 2);
}

#[test]
fn non_overflowing_add_is_quiet_when_enabled() {
    let mut h = Harness::new(true);
    h.step(0, 1, 1);
    assert!(h.ub_kinds().is_empty());
}
