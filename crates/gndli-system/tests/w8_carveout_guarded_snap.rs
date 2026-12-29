// SPDX-License-Identifier: MIT OR Apache-2.0
//! Regression tests for Wave-8 `BusFirewall` carveout watchpoint dispatch and
//! `Aarch64GuardedExt` snapshot/digest parity.
//!
//! Covers:
//! 1. Multi-access carveout instructions (`STP`/`LDP`), including atomic rollback on a denied
//!    second access and watchpoint re-arming.
//! 2. Two-address load+store instructions (`MOVS`/`CALL [ro]`/`PUSH [ro]`) checking each access's
//!    own address and direction, plus same-address RMW denial on RO carveouts and `ro_ranges`.
//! 3. Second-access user watchpoint propagation without cycle inflation and clean resume.
//! 4. `TtdSession` cursor synchronization and `ChipReplayBridge` seek/reverse-step across
//!    carveout instructions.
//! 5. `Aarch64GuardedExt` parity in `Chip::state_digest`, `FastCoreSnapshot` (including
//!    non-mutating attachment-mismatch rejection), `SnapshotV4` wire bytes, `WorldSnapshot` wire
//!    bytes, `Machine::restore`, and `Machine::restore_cluster` over `SharedRamRegion`.

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{EmuExit, PagePerm, SharedRamRegion, TtdCursor, TtdSession};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};
use gndli_system::machine_cluster::{ChipCluster, ClusterKind};
use gndli_system::{
    Aarch64GuardedExt, AccessPerms, Chip, ChipConfig, ChipId, ChipReplayBridge, FirewallAction,
    FirewallPolicy, FirewallRule, Machine, SecurityState, SharedFabricFirewall, SnapshotV4,
    SysError, SysExit, WorldRuntime, WorldSharedRamAttachment, WorldSharedRamLink, WorldSnapshot,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

const REG_X0_OFF: u64 = 0;
const REG_X1_OFF: u64 = 8;
const REG_X2_OFF: u64 = 16;
const REG_X3_OFF: u64 = 24;
const REG_PC_OFF: u64 = 32;
const TMP_ADDR_OFF: u64 = 0;
const TMP_VAL_OFF: u64 = 8;
const WORD_BYTES: u32 = 8;
const SPACE_ID_BYTES: u32 = 4;
const SPEC_DIGEST_BYTE: u8 = 0x89;

const OP_STR_X0_AT_X2: u8 = 0x01;
const OP_STP_X0_X1_AT_X2: u8 = 0x03;
const OP_LDP_X0_X1_AT_X2: u8 = 0x04;
const OP_MOVS_X2_TO_X3: u8 = 0x05;
const OP_INC_AT_X2: u8 = 0x06;
const OP_INC_X0: u8 = 0x07;

const CODE_BASE: u64 = 0x1000;
const CODE_SIZE: u64 = 0x1000;
const DATA_BASE: u64 = 0x2000;
const DATA_SIZE: u64 = 0x4000;
const PAGE_BYTES: u64 = 0x1000;
const HALF_PAIR_BOUNDARY: u64 = 0x2100;
const STRADDLE_ADDR: u64 = HALF_PAIR_BOUNDARY - 8;
const SHARED_BASE: u64 = 0x8_0000;
const SHARED_SIZE: u64 = 0x2000;
const SHARED_HI_PAGE: u64 = SHARED_BASE + PAGE_BYTES;

const VAL_A: u64 = 0x1122_3344_5566_7788;
const VAL_B: u64 = 0x99aa_bbcc_ddee_ff00;
const SENTINEL_ORIG: u64 = 0xdead_beef_cafe_babe;
const SENTINEL_RO: u64 = 0x0123_4567_89ab_cdef;
const REMAP_BASE: u64 = 0x11;
const REMAP_ALT: u64 = 0x22;
const REMAP_WIRE: u64 = 0x55;
const MISMATCH_MARKER: u64 = 0xcafe;
const TTD_CHECKPOINT_INTERVAL: u64 = 16;

struct CarveoutTestDecoder {
    info: IsaInfo,
}

impl CarveoutTestDecoder {
    fn new() -> Arc<Self> {
        let regs = RegisterMap::new(
            REG,
            vec![
                RegisterDef {
                    name: "X0".into(),
                    offset: REG_X0_OFF,
                    size: WORD_BYTES,
                },
                RegisterDef {
                    name: "X1".into(),
                    offset: REG_X1_OFF,
                    size: WORD_BYTES,
                },
                RegisterDef {
                    name: "X2".into(),
                    offset: REG_X2_OFF,
                    size: WORD_BYTES,
                },
                RegisterDef {
                    name: "X3".into(),
                    offset: REG_X3_OFF,
                    size: WORD_BYTES,
                },
                RegisterDef {
                    name: "PC".into(),
                    offset: REG_PC_OFF,
                    size: WORD_BYTES,
                },
            ],
        );
        let info = IsaInfo {
            language_id: "w8:carveout:a64".into(),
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
            registers: regs,
            context_fields: Vec::new(),
            user_ops: Vec::new(),
            program_counter: Some("PC".into()),
            stack_pointer: None,
            default_context: ContextState::default(),
            noflow_mask: ContextState::default(),
            max_inst_len: 1,
            unique_base: 0,
            unique_mask: 0,
        };
        Arc::new(Self { info })
    }
}

const fn vn(space: AddressSpaceId, offset: u64, size: u32) -> Varnode {
    Varnode {
        space,
        offset,
        size,
    }
}

impl Decoder for CarveoutTestDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [SPEC_DIGEST_BYTE; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let &op = bytes.first().ok_or_else(|| SleighError::Decode {
            addr,
            detail: "empty".into(),
        })?;
        let x0 = vn(REG, REG_X0_OFF, WORD_BYTES);
        let x1 = vn(REG, REG_X1_OFF, WORD_BYTES);
        let x2 = vn(REG, REG_X2_OFF, WORD_BYTES);
        let x3 = vn(REG, REG_X3_OFF, WORD_BYTES);
        let tmp_addr = vn(UNIQUE, TMP_ADDR_OFF, WORD_BYTES);
        let tmp_val = vn(UNIQUE, TMP_VAL_OFF, WORD_BYTES);
        let sp0 = vn(CONST, 0, SPACE_ID_BYTES);
        let one = vn(CONST, 1, WORD_BYTES);
        let eight = vn(CONST, u64::from(WORD_BYTES), WORD_BYTES);

        let load = |dst: Varnode, ptr: Varnode| PcodeInst {
            op: PcodeOp::Load,
            output: Some(dst),
            inputs: vec![sp0, ptr],
            target_space: Some(RAM),
            user_op: None,
        };
        let store = |ptr: Varnode, val: Varnode| PcodeInst {
            op: PcodeOp::Store,
            output: None,
            inputs: vec![sp0, ptr, val],
            target_space: Some(RAM),
            user_op: None,
        };
        let add = |dst: Varnode, lhs: Varnode, rhs: Varnode| PcodeInst {
            op: PcodeOp::IntAdd,
            output: Some(dst),
            inputs: vec![lhs, rhs],
            target_space: None,
            user_op: None,
        };

        let (mnemonic, ops) = match op {
            OP_STR_X0_AT_X2 => ("str", vec![store(x2, x0)]),
            OP_STP_X0_X1_AT_X2 => (
                "stp",
                vec![add(tmp_addr, x2, eight), store(x2, x0), store(tmp_addr, x1)],
            ),
            OP_LDP_X0_X1_AT_X2 => (
                "ldp",
                vec![add(tmp_addr, x2, eight), load(x0, x2), load(x1, tmp_addr)],
            ),
            OP_MOVS_X2_TO_X3 => ("movs", vec![load(tmp_val, x2), store(x3, tmp_val)]),
            OP_INC_AT_X2 => (
                "inc",
                vec![
                    load(tmp_val, x2),
                    add(tmp_val, tmp_val, one),
                    store(x2, tmp_val),
                ],
            ),
            OP_INC_X0 => ("inc_x0", vec![add(x0, x0, one)]),
            _ => ("nop", Vec::new()),
        };

        Ok(DecodedInst {
            addr,
            len: 1,
            mnemonic: mnemonic.into(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

fn new_chip(id: u16, name: &str, code: &[u8]) -> Chip {
    let mut chip = Chip::new(
        ChipConfig::new(ChipId(id), name),
        CarveoutTestDecoder::new(),
    )
    .expect("create chip");
    chip.map_ram(CODE_BASE, CODE_SIZE, PagePerm::RWX | PagePerm::INIT)
        .expect("map code");
    chip.load_phys(CODE_BASE, code).expect("load code");
    chip
}

fn new_data_chip(code: &[u8]) -> Chip {
    let mut chip = new_chip(0, "ap0", code);
    chip.map_ram(DATA_BASE, DATA_SIZE, PagePerm::RW | PagePerm::INIT)
        .expect("map data");
    chip
}

fn rule(id: u32, name: &str, start: u64, size: u64, perms: AccessPerms) -> FirewallRule {
    FirewallRule {
        name: name.into(),
        start,
        size,
        allowed_states: BTreeSet::from([SecurityState::NonSecure]),
        perms,
        action: FirewallAction::Allow,
        rule_id: id,
        ..Default::default()
    }
}

fn read_u64(chip: &Chip, addr: u64) -> u64 {
    let mut buf = [0u8; WORD_BYTES as usize];
    chip.read_phys(addr, &mut buf).expect("read_phys");
    u64::from_le_bytes(buf)
}

fn write_u64(chip: &mut Chip, addr: u64, val: u64) {
    chip.load_phys(addr, &val.to_le_bytes()).expect("load_phys");
}

fn exec_store(chip: &mut Chip, code_addr: u64, dst: u64, val: u64) -> SysExit {
    chip.emu_mut().set_pc(Address::new(RAM, code_addr));
    chip.emu_mut()
        .set_reg("X0", u128::from(val))
        .expect("set X0");
    chip.emu_mut()
        .set_reg("X2", u128::from(dst))
        .expect("set X2");
    chip.run_instructions(1).expect("run str")
}

#[test]
fn carveout_multi_access_stp_and_ldp_succeed_and_rearm_watchpoints() {
    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    fw.add_rule(rule(1, "rw-low", DATA_BASE, 0x100, AccessPerms::RW));
    fw.add_rule(rule(
        2,
        "ro-hi",
        HALF_PAIR_BOUNDARY,
        0x100,
        AccessPerms::READ,
    ));

    let code = [OP_STP_X0_X1_AT_X2, OP_LDP_X0_X1_AT_X2, OP_STR_X0_AT_X2];
    let mut chip = new_data_chip(&code);
    write_u64(&mut chip, STRADDLE_ADDR, SENTINEL_ORIG);
    write_u64(&mut chip, HALF_PAIR_BOUNDARY, SENTINEL_RO);

    let mut m = Machine::new();
    m.add_chip(chip).expect("add chip");
    m.set_fabric_firewall(Some(fw.clone()));

    let c = m.chip_mut(ChipId(0)).expect("chip 0");
    c.emu_mut().set_pc(Address::new(RAM, CODE_BASE));
    c.emu_mut()
        .set_reg("X0", u128::from(VAL_A))
        .expect("set X0");
    c.emu_mut()
        .set_reg("X1", u128::from(VAL_B))
        .expect("set X1");
    c.emu_mut()
        .set_reg("X2", u128::from(DATA_BASE))
        .expect("set X2");
    let stp_exit = c.run_instructions(1).expect("run stp");
    assert!(matches!(stp_exit, SysExit::QuantumLimit), "{stp_exit:?}");
    assert_eq!(read_u64(c, DATA_BASE), VAL_A);
    assert_eq!(read_u64(c, DATA_BASE + u64::from(WORD_BYTES)), VAL_B);

    c.emu_mut().set_reg("X0", 0).expect("clear X0");
    c.emu_mut().set_reg("X1", 0).expect("clear X1");
    let ldp_exit = c.run_instructions(1).expect("run ldp");
    assert!(matches!(ldp_exit, SysExit::QuantumLimit), "{ldp_exit:?}");
    assert_eq!(c.emu().get_reg("X0").expect("get X0"), u128::from(VAL_A));
    assert_eq!(c.emu().get_reg("X1").expect("get X1"), u128::from(VAL_B));

    // STP straddling RW[0x20f8..0x2100) into RO[0x2100..0x2108) must fail at 0x2100 and roll back
    // the first 8-byte store.
    c.emu_mut().set_pc(Address::new(RAM, CODE_BASE));
    c.emu_mut()
        .set_reg("X2", u128::from(STRADDLE_ADDR))
        .expect("set X2");
    let straddle_exit = c.run_instructions(1).expect("run straddling stp");
    assert!(
        matches!(
            straddle_exit,
            SysExit::TrustViolation {
                addr: HALF_PAIR_BOUNDARY,
                ..
            }
        ),
        "{straddle_exit:?}"
    );
    assert_eq!(read_u64(c, STRADDLE_ADDR), SENTINEL_ORIG);
    assert_eq!(read_u64(c, HALF_PAIR_BOUNDARY), SENTINEL_RO);

    // Tighten firewall rule to RO without re-syncing watchpoints to prove both STP spans stayed
    // armed after handle_firewall_carveout_watchpoint returned.
    fw.reset();
    fw.add_rule(rule(3, "ro-all", DATA_BASE, 0x200, AccessPerms::READ));
    let str_code = CODE_BASE + 2;
    let deny_lo = exec_store(c, str_code, DATA_BASE, 0);
    assert!(
        matches!(
            deny_lo,
            SysExit::TrustViolation {
                addr: DATA_BASE,
                ..
            }
        ),
        "{deny_lo:?}"
    );
    let deny_hi = exec_store(c, str_code, DATA_BASE + u64::from(WORD_BYTES), 0);
    assert!(
        matches!(deny_hi, SysExit::TrustViolation { addr, .. } if addr == DATA_BASE + u64::from(WORD_BYTES)),
        "{deny_hi:?}"
    );
}

#[test]
fn carveout_two_address_load_store_checks_each_address_and_direction() {
    let fw_ro = DATA_BASE;
    let ext_ro = DATA_BASE + PAGE_BYTES;
    let plain_rw = DATA_BASE + 2 * PAGE_BYTES;
    let fw_rw = DATA_BASE + 3 * PAGE_BYTES;

    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    fw.add_rule(rule(1, "fw-ro", fw_ro, PAGE_BYTES, AccessPerms::READ));
    fw.add_rule(rule(2, "ext-ro-rw", ext_ro, PAGE_BYTES, AccessPerms::RW));
    fw.add_rule(rule(3, "fw-rw", fw_rw, PAGE_BYTES, AccessPerms::RW));

    let code = [OP_MOVS_X2_TO_X3, OP_INC_AT_X2, OP_STR_X0_AT_X2];
    let mut chip = new_data_chip(&code);
    write_u64(&mut chip, fw_ro, SENTINEL_RO);
    write_u64(&mut chip, ext_ro, SENTINEL_ORIG);
    let mut ext = Aarch64GuardedExt::new();
    ext.add_ro_range(ext_ro, PAGE_BYTES, false)
        .expect("add ro range");
    chip.set_guarded_ext(Some(ext));

    let mut m = Machine::new();
    m.add_chip(chip).expect("add chip");
    m.set_fabric_firewall(Some(fw));
    let c = m.chip_mut(ChipId(0)).expect("chip 0");

    let run_movs = |chip: &mut Chip, src: u64, dst: u64| -> SysExit {
        chip.emu_mut().set_pc(Address::new(RAM, CODE_BASE));
        chip.emu_mut()
            .set_reg("X2", u128::from(src))
            .expect("set X2");
        chip.emu_mut()
            .set_reg("X3", u128::from(dst))
            .expect("set X3");
        chip.run_instructions(1).expect("run movs")
    };

    // RO carveout -> unwatched RW RAM and -> RW carveout must both succeed.
    assert!(matches!(
        run_movs(c, fw_ro, plain_rw),
        SysExit::QuantumLimit
    ));
    assert_eq!(read_u64(c, plain_rw), SENTINEL_RO);
    assert!(matches!(run_movs(c, fw_ro, fw_rw), SysExit::QuantumLimit));
    assert_eq!(read_u64(c, fw_rw), SENTINEL_RO);

    // RO carveout -> guarded_ext RO range and reverse must deny at the write destination.
    let to_ext_ro = run_movs(c, fw_ro, ext_ro);
    assert!(
        matches!(to_ext_ro, SysExit::TrustViolation { addr, .. } if addr == ext_ro),
        "{to_ext_ro:?}"
    );
    assert_eq!(read_u64(c, ext_ro), SENTINEL_ORIG);

    let to_fw_ro = run_movs(c, ext_ro, fw_ro);
    assert!(
        matches!(to_fw_ro, SysExit::TrustViolation { addr, .. } if addr == fw_ro),
        "{to_fw_ro:?}"
    );
    assert_eq!(read_u64(c, fw_ro), SENTINEL_RO);

    // Same-address RMW must still be denied on both RO regions without mutating RAM.
    struct RmwCase {
        target: u64,
        expected: u64,
    }
    let rmw_cases = [
        RmwCase {
            target: fw_ro,
            expected: SENTINEL_RO,
        },
        RmwCase {
            target: ext_ro,
            expected: SENTINEL_ORIG,
        },
    ];
    for case in rmw_cases {
        c.emu_mut().set_pc(Address::new(RAM, CODE_BASE + 1));
        c.emu_mut()
            .set_reg("X2", u128::from(case.target))
            .expect("set X2");
        let rmw = c.run_instructions(1).expect("run inc");
        assert!(
            matches!(rmw, SysExit::TrustViolation { addr, .. } if addr == case.target),
            "{rmw:?}"
        );
        assert_eq!(read_u64(c, case.target), case.expected);
    }

    // Watchpoints remain armed for direct stores afterward.
    let str_code = CODE_BASE + 2;
    assert!(matches!(
        exec_store(c, str_code, fw_ro, 0),
        SysExit::TrustViolation { addr, .. } if addr == fw_ro
    ));
    assert!(matches!(
        exec_store(c, str_code, ext_ro, 0),
        SysExit::TrustViolation { addr, .. } if addr == ext_ro
    ));
}

#[test]
fn carveout_second_access_user_watchpoint_propagates_and_resumes() {
    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    fw.add_rule(rule(
        1,
        "rw-carveout",
        DATA_BASE,
        PAGE_BYTES,
        AccessPerms::RW,
    ));

    let code = [OP_LDP_X0_X1_AT_X2, OP_STR_X0_AT_X2];
    let mut chip = new_data_chip(&code);
    let second_addr = DATA_BASE + u64::from(WORD_BYTES);
    write_u64(&mut chip, DATA_BASE, VAL_A);
    write_u64(&mut chip, second_addr, VAL_B);

    let mut m = Machine::new();
    m.add_chip(chip).expect("add chip");
    m.set_fabric_firewall(Some(fw.clone()));

    let c = m.chip_mut(ChipId(0)).expect("chip 0");
    c.add_watchpoint(second_addr, u64::from(WORD_BYTES), true, false)
        .expect("add user read wp");
    c.emu_mut().set_pc(Address::new(RAM, CODE_BASE));
    c.emu_mut()
        .set_reg("X2", u128::from(DATA_BASE))
        .expect("set X2");

    let hit = c.run_instructions(1).expect("run ldp");
    assert!(
        matches!(
            hit,
            SysExit::EmuExit {
                exit: EmuExit::Watchpoint { addr, is_write: false },
                ..
            } if addr.offset == second_addr
        ),
        "{hit:?}"
    );
    assert_eq!(c.emu().icount(), 0);
    assert_eq!(c.cycles(), 0);
    assert_eq!(c.emu().get_reg("X0").expect("get X0"), 0);
    assert_eq!(c.emu().get_reg("X1").expect("get X1"), 0);

    let resumed = c.run_instructions(1).expect("resume ldp");
    assert!(matches!(resumed, SysExit::QuantumLimit), "{resumed:?}");
    assert_eq!(c.emu().icount(), 1);
    assert_eq!(c.emu().get_reg("X0").expect("get X0"), u128::from(VAL_A));
    assert_eq!(c.emu().get_reg("X1").expect("get X1"), u128::from(VAL_B));

    // Confirm first carveout span stayed armed after both the stopped and resumed attempts.
    fw.reset();
    fw.add_rule(rule(
        2,
        "ro-carveout",
        DATA_BASE,
        PAGE_BYTES,
        AccessPerms::READ,
    ));
    let deny = exec_store(c, CODE_BASE + 1, DATA_BASE, 0);
    assert!(
        matches!(
            deny,
            SysExit::TrustViolation {
                addr: DATA_BASE,
                ..
            }
        ),
        "{deny:?}"
    );
}

#[test]
fn carveout_ttd_record_and_replay_stay_in_sync() {
    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    fw.add_rule(rule(
        1,
        "rw-carveout",
        DATA_BASE,
        PAGE_BYTES,
        AccessPerms::RW,
    ));

    let code = [OP_INC_X0, OP_STP_X0_X1_AT_X2, OP_LDP_X0_X1_AT_X2, OP_INC_X0];
    let mut chip = new_data_chip(&code);
    chip.emu_mut().set_pc(Address::new(RAM, CODE_BASE));
    chip.emu_mut().set_reg("X0", 0).expect("set X0");
    chip.emu_mut()
        .set_reg("X1", u128::from(VAL_B))
        .expect("set X1");
    chip.emu_mut()
        .set_reg("X2", u128::from(DATA_BASE))
        .expect("set X2");

    let mut m = Machine::new();
    m.add_chip(chip).expect("add chip");
    m.set_fabric_firewall(Some(fw));

    let c = m.chip_mut(ChipId(0)).expect("chip 0");
    let mut ttd = TtdSession::new(c.emu_mut().snapshot(), TTD_CHECKPOINT_INTERVAL);
    let total_insns = code.len() as u64;
    let exit = c
        .run_instructions_traced(total_insns, Some(&mut ttd))
        .expect("traced run");
    assert!(matches!(exit, SysExit::QuantumLimit), "{exit:?}");
    assert_eq!(c.emu().icount(), total_insns);
    assert_eq!(ttd.cursor().icount, total_insns);
    assert_eq!(ttd.max_cursor().icount, total_insns);
    assert_eq!(read_u64(c, DATA_BASE), 1);
    assert_eq!(read_u64(c, DATA_BASE + u64::from(WORD_BYTES)), VAL_B);
    assert_eq!(c.emu().get_reg("X0").expect("get X0"), 2);

    // Seek backward across the carveout STP/LDP (checkpoint interval is 16, so replay must run
    // from icount 0 through the carveout watchpoint bridge).
    let _ex1 = ChipReplayBridge::seek(c, &mut ttd, TtdCursor::at_icount(1)).expect("seek 1");
    assert_eq!(c.emu().icount(), 1);
    assert_eq!(c.emu().pc().offset, CODE_BASE + 1);
    assert_eq!(c.emu().get_reg("X0").expect("get X0"), 1);
    assert_eq!(read_u64(c, DATA_BASE), 0);

    let _ex2 = ChipReplayBridge::seek(c, &mut ttd, TtdCursor::at_icount(2)).expect("seek 2");
    assert_eq!(c.emu().icount(), 2);
    assert_eq!(c.emu().pc().offset, CODE_BASE + 2);
    assert_eq!(read_u64(c, DATA_BASE), 1);
    assert_eq!(read_u64(c, DATA_BASE + u64::from(WORD_BYTES)), VAL_B);

    let _ex4 =
        ChipReplayBridge::seek(c, &mut ttd, TtdCursor::at_icount(total_insns)).expect("seek 4");
    assert_eq!(c.emu().icount(), total_insns);
    assert_eq!(c.emu().get_reg("X0").expect("get X0"), 2);

    let _ex_bs = ChipReplayBridge::reverse_step(c, &mut ttd, 2).expect("reverse step");
    assert_eq!(c.emu().icount(), 2);
}

#[test]
fn guarded_ext_digest_and_fast_core_snapshot_parity() {
    let ro_a = DATA_BASE + PAGE_BYTES;
    let ro_b = DATA_BASE + 2 * PAGE_BYTES;
    let mut chip = new_data_chip(&[OP_STR_X0_AT_X2]);

    let digest_none = chip.state_digest();
    chip.set_guarded_ext(Some(Aarch64GuardedExt::new()));
    let digest_default = chip.state_digest();
    assert_ne!(digest_none, digest_default);

    let mut ext = Aarch64GuardedExt::new();
    ext.set_enabled(true).expect("enable");
    ext.set_perm_remap(REMAP_BASE).expect("set remap");
    ext.add_ro_range(ro_a, PAGE_BYTES, false).expect("add ro_a");
    let expected_ext = ext.clone();
    chip.set_guarded_ext(Some(ext));
    let digest_base = chip.state_digest();
    assert_ne!(digest_default, digest_base);

    let fast = chip
        .capture_fast_core_snapshot(false)
        .expect("capture fast");

    {
        let g = chip.guarded_ext_mut().expect("guarded_ext");
        g.set_perm_remap(REMAP_ALT).expect("mutate remap");
        g.add_ro_range(ro_b, PAGE_BYTES, false).expect("add ro_b");
    }
    let _armed = chip.sync_guarded_ext_watchpoints().expect("sync wps");
    assert_ne!(chip.state_digest(), digest_base);
    assert!(matches!(
        exec_store(&mut chip, CODE_BASE, ro_b, VAL_A),
        SysExit::TrustViolation { addr, .. } if addr == ro_b
    ));

    let _dirty = chip
        .restore_fast_core_snapshot(&fast)
        .expect("restore fast");
    assert_eq!(chip.guarded_ext(), Some(&expected_ext));
    assert_eq!(chip.state_digest(), digest_base);
    assert!(matches!(
        exec_store(&mut chip, CODE_BASE, ro_a, VAL_A),
        SysExit::TrustViolation { addr, .. } if addr == ro_a
    ));
    assert!(matches!(
        exec_store(&mut chip, CODE_BASE, ro_b, VAL_B),
        SysExit::QuantumLimit
    ));
    assert_eq!(read_u64(&chip, ro_b), VAL_B);

    // Attachment mismatch must fail cleanly without mutating live registers.
    chip.set_guarded_ext(None);
    chip.emu_mut()
        .set_reg("X0", u128::from(MISMATCH_MARKER))
        .expect("set marker");
    let mismatch = chip.restore_fast_core_snapshot(&fast);
    assert!(
        matches!(mismatch, Err(SysError::Snapshot(_))),
        "{mismatch:?}"
    );
    assert_eq!(
        chip.emu().get_reg("X0").expect("get X0"),
        u128::from(MISMATCH_MARKER)
    );
}

fn make_shared_ram_machine(with_guarded: Option<Aarch64GuardedExt>) -> Machine {
    let mut chip = new_chip(0, "ap0", &[OP_STR_X0_AT_X2]);
    chip.set_guarded_ext(with_guarded);
    let mut m = Machine::new();
    m.add_chip(chip).expect("add chip");
    let sram = SharedRamRegion::new(SHARED_SIZE);
    m.add_shared_ram("sram0", sram).expect("add shared ram");
    m.attach_shared_ram_to_chip("sram0", ChipId(0), SHARED_BASE)
        .expect("attach shared ram");
    m
}

#[test]
fn guarded_ext_shared_ram_wire_v4_machine_and_cluster_restore() {
    let mut ext = Aarch64GuardedExt::new();
    ext.set_enabled(true).expect("enable");
    ext.set_perm_remap(REMAP_WIRE).expect("set remap");
    ext.add_ro_range(SHARED_BASE, PAGE_BYTES, false)
        .expect("add ro range");
    let expected_ext = ext.clone();

    let mut src = make_shared_ram_machine(Some(ext));
    let src_chip = src.chip_mut(ChipId(0)).expect("chip 0");
    assert!(matches!(
        exec_store(src_chip, CODE_BASE, SHARED_BASE, VAL_A),
        SysExit::TrustViolation {
            addr: SHARED_BASE,
            ..
        }
    ));

    // SnapshotV4 wire round-trip strips WRITE_WATCH via ARCH_PERM_MASK on SharedRamSnapshot;
    // apply_to must restore guarded_ext and re-arm WRITE_WATCH.
    let v4_bytes = SnapshotV4::capture(&mut src)
        .expect("capture v4")
        .to_bytes()
        .expect("encode v4");
    let v4 = SnapshotV4::from_bytes(&v4_bytes).expect("decode v4");
    let mut dst = make_shared_ram_machine(Some(Aarch64GuardedExt::new()));
    v4.apply_to(&mut dst).expect("apply v4");
    let dst_chip = dst.chip_mut(ChipId(0)).expect("dst chip 0");
    assert_eq!(dst_chip.guarded_ext(), Some(&expected_ext));
    assert!(matches!(
        exec_store(dst_chip, CODE_BASE, SHARED_BASE, VAL_A),
        SysExit::TrustViolation {
            addr: SHARED_BASE,
            ..
        }
    ));
    assert!(matches!(
        exec_store(dst_chip, CODE_BASE, SHARED_HI_PAGE, VAL_B),
        SysExit::QuantumLimit
    ));
    assert_eq!(read_u64(dst_chip, SHARED_HI_PAGE), VAL_B);

    // Pre-validation rejects guarded_ext attachment mismatch.
    let mut no_ext = make_shared_ram_machine(None);
    let err = v4.apply_to(&mut no_ext);
    assert!(matches!(err, Err(SysError::Snapshot(_))), "{err:?}");

    // Machine in-memory snapshot/restore keeps WRITE_WATCH armed over SharedRamRegion.
    let msnap = src.snapshot().expect("machine snap");
    src.restore(&msnap).expect("machine restore");
    let src_chip = src.chip_mut(ChipId(0)).expect("chip 0");
    assert!(matches!(
        exec_store(src_chip, CODE_BASE, SHARED_BASE, VAL_A),
        SysExit::TrustViolation {
            addr: SHARED_BASE,
            ..
        }
    ));

    // Cluster snapshot/restore also re-arms guarded_ext WRITE_WATCH on both member and sibling
    // chips sharing the restored SharedRamRegion.
    let mut cm = Machine::new();
    let mut c0 = new_chip(0, "ap0", &[OP_STR_X0_AT_X2]);
    c0.set_guarded_ext(Some(expected_ext.clone()));
    let mut ext1 = Aarch64GuardedExt::new();
    ext1.add_ro_range(SHARED_HI_PAGE, PAGE_BYTES, false)
        .expect("add ext1 ro");
    let mut c1 = new_chip(1, "ap1", &[OP_STR_X0_AT_X2]);
    c1.set_guarded_ext(Some(ext1));
    cm.add_chip(c0).expect("add c0");
    cm.add_chip(c1).expect("add c1");
    cm.add_shared_ram("csram", SharedRamRegion::new(SHARED_SIZE))
        .expect("add csram");
    cm.add_cluster(ChipCluster::new(
        "ap",
        ClusterKind::HomogeneousSmp,
        vec![ChipId(0)],
    ))
    .expect("add cluster");
    cm.attach_shared_ram_to_cluster("csram", "ap", SHARED_BASE)
        .expect("attach to cluster");
    cm.attach_shared_ram_to_chip("csram", ChipId(1), SHARED_BASE)
        .expect("attach to sibling");
    let csnap = cm.snapshot_cluster("ap").expect("snapshot cluster");
    cm.restore_cluster(&csnap).expect("restore cluster");
    assert!(matches!(
        exec_store(
            cm.chip_mut(ChipId(0)).expect("c0"),
            CODE_BASE,
            SHARED_BASE,
            VAL_A
        ),
        SysExit::TrustViolation {
            addr: SHARED_BASE,
            ..
        }
    ));
    assert!(matches!(
        exec_store(
            cm.chip_mut(ChipId(1)).expect("c1"),
            CODE_BASE,
            SHARED_HI_PAGE,
            VAL_B
        ),
        SysExit::TrustViolation {
            addr: SHARED_HI_PAGE,
            ..
        }
    ));
}

#[test]
fn guarded_ext_world_shared_ram_wire_snapshot_rearms_watchpoints() {
    let build_world = |ext: Aarch64GuardedExt| -> WorldRuntime {
        let mut world = WorldRuntime::new();
        let mut chip = new_chip(0, "ap0", &[OP_STR_X0_AT_X2]);
        chip.set_guarded_ext(Some(ext));
        let mut m = Machine::new();
        m.add_chip(chip).expect("add chip");
        world.add_machine("m0", m).expect("add machine");
        world
            .add_world_shared_ram(
                WorldSharedRamLink {
                    name: "ws0".into(),
                    size: SHARED_SIZE,
                    attachments: vec![WorldSharedRamAttachment {
                        machine: "m0".into(),
                        chip: ChipId(0),
                        base: SHARED_BASE,
                    }],
                },
                SharedRamRegion::new(SHARED_SIZE),
            )
            .expect("add world shared ram");
        world
    };

    let mut ext = Aarch64GuardedExt::new();
    ext.set_enabled(true).expect("enable");
    ext.set_perm_remap(REMAP_WIRE).expect("set remap");
    ext.add_ro_range(SHARED_BASE, PAGE_BYTES, false)
        .expect("add ro range");
    let expected_ext = ext.clone();

    let mut src = build_world(ext);
    let wire = src
        .snapshot()
        .expect("world snapshot")
        .to_bytes()
        .expect("encode world snapshot");
    let decoded = WorldSnapshot::from_bytes(&wire).expect("decode world snapshot");

    let mut dst = build_world(Aarch64GuardedExt::new());
    dst.restore(&decoded).expect("restore world");
    let chip = dst
        .machine_mut("m0")
        .expect("m0")
        .chip_mut(ChipId(0))
        .expect("c0");
    assert_eq!(chip.guarded_ext(), Some(&expected_ext));
    assert!(matches!(
        exec_store(chip, CODE_BASE, SHARED_BASE, VAL_A),
        SysExit::TrustViolation {
            addr: SHARED_BASE,
            ..
        }
    ));
}
