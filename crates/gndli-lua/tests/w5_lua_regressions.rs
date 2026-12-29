// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-5 regression tests for `gndli-lua`: `LuaErrorSlot`, `LuaEngine` error inspection,
//! deterministic snapshot/restore on `LuaUserOpHandler` and `LuaHookRegistry`,
//! `CoreIntrospection` / `CoreResetOptions` Lua bridges, and `install_lua_userop_overlay`.

#![forbid(unsafe_code)]

use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{Emulator, EmulatorConfig, PagePerm};
use gndli_lua::{
    HookKind, HookRunOutcome, LuaCodeInjector, LuaConfig, LuaEngine, LuaError, LuaHookRegistry,
    LuaTable, LuaUserOpHandler, core_introspection_to_lua, core_reset_options_from_lua,
    install_lua_userop_overlay, introspect_chip_to_lua, reset_chip_from_lua,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, ExecutionFidelity, IsaInfo, PcodeInst, PcodeOp,
    RegisterDef, RegisterMap, SleighError, SpaceDef, UserOpId,
};
use gndli_system::{Chip, ChipConfig, ChipId, SecurityState, SysExit};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);

struct TinyDec(IsaInfo);

impl TinyDec {
    fn new(arch: ArchId) -> Arc<Self> {
        Arc::new(Self(IsaInfo {
            language_id: format!("w5lua:{arch:?}"),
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
            ],
            default_space: RAM,
            const_space: CONST,
            register_space: REG,
            unique_space: REG,
            registers: RegisterMap::new(
                REG,
                vec![
                    RegisterDef {
                        name: "R0".into(),
                        offset: 0,
                        size: 8,
                    },
                    RegisterDef {
                        name: "SP".into(),
                        offset: 8,
                        size: 8,
                    },
                    RegisterDef {
                        name: "PC".into(),
                        offset: 16,
                        size: 8,
                    },
                ],
            ),
            context_fields: Vec::new(),
            user_ops: vec!["custom_add".into(), "wrmsr".into(), "halt".into()],
            program_counter: Some("PC".into()),
            stack_pointer: Some("SP".into()),
            default_context: ContextState::default(),
            noflow_mask: ContextState::default(),
            max_inst_len: 1,
            unique_base: 0,
            unique_mask: 0,
        }))
    }
}

impl Decoder for TinyDec {
    fn isa_info(&self) -> &IsaInfo {
        &self.0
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
        let &op = bytes.first().ok_or_else(|| SleighError::Decode {
            addr,
            detail: "eof".into(),
        })?;
        let r0 = Varnode {
            space: REG,
            offset: 0,
            size: 8,
        };
        let ops = match op {
            0x00 => Vec::new(),
            // custom_add() -> R0
            0x01 => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: Some(r0),
                inputs: vec![Varnode {
                    space: CONST,
                    offset: 0,
                    size: 4,
                }],
                target_space: None,
                user_op: Some(UserOpId(0)),
            }],
            // wrmsr (privileged at CPL3)
            0x02 => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![Varnode {
                    space: CONST,
                    offset: 1,
                    size: 4,
                }],
                target_space: None,
                user_op: Some(UserOpId(1)),
            }],
            // halt
            0x03 => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![Varnode {
                    space: CONST,
                    offset: 2,
                    size: 4,
                }],
                target_space: None,
                user_op: Some(UserOpId(2)),
            }],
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
            mnemonic: "op".into(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

#[test]
fn error_slot_and_engine_last_error() {
    let eng = LuaEngine::with_defaults().expect("eng");
    assert_eq!(eng.last_error().expect("le"), None);
    let _err = eng.exec("error('boom_engine')").unwrap_err();
    let peek = eng.last_error().expect("peek").expect("some");
    assert!(matches!(peek, LuaError::Runtime(ref m) if m.contains("boom_engine")));
    let taken = eng.take_last_error().expect("take").expect("some");
    assert_eq!(taken, peek);
    assert_eq!(eng.last_error().expect("cleared"), None);

    // LuaCodeInjector error_slot survives move into Box<dyn CodeInjector>.
    let inj = LuaCodeInjector::from_source(
        "function on_insn(addr, mnem, len, ic) error('inj_fail_' .. tostring(addr)) end",
        LuaConfig::default(),
    )
    .expect("inj");
    assert!(inj.has_on_insn());
    assert!(!inj.has_on_edge());
    let slot = inj.error_slot();
    let cloned = inj.clone();
    assert!(!slot.has_error().expect("has"));

    let mut emu = Emulator::new(TinyDec::new(ArchId::X86_64), EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM, 0x1000), &[0x00])
        .expect("w");
    emu.set_pc(Address::new(RAM, 0x1000));
    emu.set_code_injector(Some(Box::new(inj)));
    let _exit = emu.run(1);

    assert!(slot.has_error().expect("has err"));
    let peeked = slot.last_error().expect("peek").expect("err");
    assert!(peeked.to_string().contains("inj_fail_4096"));
    let drained = cloned.take_last_error().expect("drain").expect("err");
    assert_eq!(drained, peeked);
    assert!(!slot.has_error().expect("empty"));
}

#[test]
fn userop_and_hook_registry_deterministic_snapshot_restore() {
    let eng = Arc::new(LuaEngine::with_defaults().expect("eng"));
    eng.exec(
        "counter = 7\n\
         function on_snapshot() return tostring(counter) end\n\
         function on_restore(s) counter = tonumber(s) end",
    )
    .expect("seed");

    let mut uop = LuaUserOpHandler::with_engine(Arc::clone(&eng))
        .expect("uop")
        .with_fidelity(ExecutionFidelity::Architectural);
    uop.register_body("zeta", "return 2").expect("z");
    uop.register_body("alpha", "return 1").expect("a");
    assert_eq!(uop.len(), 2);
    assert!(!uop.is_empty());

    let snap1 = uop.snapshot().expect("snap1");
    let snap2 = uop.snapshot().expect("snap2");
    assert_eq!(snap1, snap2);

    // Mutate handlers & Lua state, then reject corrupt snapshot atomically.
    eng.exec("counter = 99").expect("mut");
    let _rem = uop.unregister("alpha").expect("unreg");
    let mut bad = snap1.clone();
    bad.push(0xff);
    assert!(uop.restore(&bad).is_err());
    assert_eq!(uop.len(), 1);
    assert_eq!(eng.eval_as::<i64>("return counter").expect("c"), 99);

    uop.restore(&snap1).expect("restore");
    assert_eq!(uop.registered_names(), vec!["alpha", "zeta"]);
    assert_eq!(uop.fidelity(), ExecutionFidelity::Architectural);
    assert_eq!(eng.eval_as::<i64>("return counter").expect("c"), 7);

    // LuaHookRegistry deterministic snapshot/restore.
    let mut hooks = LuaHookRegistry::with_engine(Arc::clone(&eng)).expect("hooks");
    let h1 = hooks
        .add_code_hook(0x1001, "return function(emu, addr) return 'stop' end")
        .expect("h1");
    let h2 = hooks
        .add_range_hook(
            0x1000,
            0x1010,
            "return function(emu, addr) return 'continue' end",
        )
        .expect("h2");
    assert!(hooks.set_enabled(h2, false));
    assert_eq!(hooks.is_enabled(h2), Some(false));
    let hsnap1 = hooks.snapshot().expect("hsnap1");
    let hsnap2 = hooks.snapshot().expect("hsnap2");
    assert_eq!(hsnap1, hsnap2);

    assert!(hooks.remove_hook(h1).expect("rm"));
    assert_eq!(hooks.len(), 1);
    let mut hbad = hsnap1.clone();
    hbad[0] ^= 0xff;
    assert!(hooks.restore(&hbad).is_err());
    // HookId(0) is rejected by restore (live IDs start at 1).
    let mut hzero = hsnap1.clone();
    hzero[16..24].fill(0);
    assert!(hooks.restore(&hzero).is_err());
    assert_eq!(hooks.len(), 1);

    hooks.restore(&hsnap1).expect("hrestore");
    assert_eq!(hooks.len(), 2);
    assert_eq!(hooks.is_enabled(h1), Some(true));
    assert_eq!(hooks.is_enabled(h2), Some(false));

    let mut emu = Emulator::new(TinyDec::new(ArchId::X86_64), EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM, 0x1000), &[0x00, 0x00, 0x00])
        .expect("w");
    emu.set_pc(Address::new(RAM, 0x1000));
    let out = hooks.run(&mut emu, 10).expect("run");
    assert_eq!(
        out,
        HookRunOutcome::StoppedByHook {
            hook: h1,
            addr: Address::new(RAM, 0x1001),
        }
    );
    let _k = HookKind::Block;
}

#[test]
fn core_introspection_reset_and_guarded_userop_overlay() {
    let mut chip = Chip::new(
        ChipConfig::new(ChipId(3), "soc3"),
        TinyDec::new(ArchId::X86_64),
    )
    .expect("chip");
    chip.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .expect("ram");
    // [custom_add, halt]
    chip.load_phys(0x1000, &[0x01, 0x03, 0x02]).expect("load");

    let mut opts_tbl = LuaTable::new();
    let _t = opts_tbl.set("entry_pc", 0x1000i64).expect("pc");
    let _t = opts_tbl.set("reset_security", "Secure").expect("sec");
    let _t = opts_tbl.set("reset_priv_level", 1i64).expect("priv");
    let mut init_regs = LuaTable::new();
    let _t = init_regs.set("SP", 0x1ff0i64).expect("sp");
    let _t = opts_tbl
        .set("init_regs", init_regs.into_value())
        .expect("ir");
    let parsed = core_reset_options_from_lua(&opts_tbl).expect("parse");
    assert_eq!(parsed.reset_security, Some(SecurityState::Secure));
    reset_chip_from_lua(&mut chip, &opts_tbl).expect("reset");

    let info = chip.introspect(&["SP"]);
    let lua_info = core_introspection_to_lua(&info).expect("to_lua");
    assert_eq!(lua_info.get::<i64>("id").expect("id"), 3);
    assert_eq!(lua_info.get::<i64>("pc").expect("pc"), 0x1000);
    assert_eq!(lua_info.get::<String>("security").expect("sec"), "S");
    let lua_info2 = introspect_chip_to_lua(&chip, &["SP"]).expect("chip to lua");
    assert_eq!(lua_info2.get::<i64>("priv_level").expect("p"), 1);

    // Install Lua overlay trying to handle both `custom_add` and privileged `wrmsr`.
    let mut uop = LuaUserOpHandler::new(LuaConfig::default()).expect("uop");
    uop.register_body("custom_add", "return 0x1234")
        .expect("ca");
    uop.register_body("wrmsr", "return 0x9999").expect("wr");
    install_lua_userop_overlay(&mut chip, uop);
    assert!(chip.has_user_op_overlay());

    // `custom_add` handled by Lua; `halt` falls through to SysUserOpHandler/DefaultUserOpHandler.
    let ex = chip.run_instructions(10).expect("run");
    assert_eq!(ex, SysExit::Halted);
    assert_eq!(chip.emu().get_reg("R0").expect("r0"), 0x1234);

    // At CPL3 (priv 0), `wrmsr` MUST still trap with TrustViolation (overlay never runs!).
    chip.set_halted(false);
    chip.set_priv_level(Some(0));
    chip.emu_mut().set_pc(Address::new(RAM, 0x1002));
    let ex_priv = chip.run_instructions(1).expect("priv");
    assert!(
        matches!(ex_priv, SysExit::TrustViolation { .. }),
        "{ex_priv:?}"
    );
}

#[test]
fn sandbox_shadows_double_underscore_cit() {
    let engine = LuaEngine::new(LuaConfig::default()).expect("engine");
    let res: bool = engine
        .eval_as(
            "return __cit == nil and cit == nil and luafl == nil and boajit == nil and load == nil",
        )
        .expect("eval");
    assert!(res, "sandbox must shadow __cit and JIT globals");
}
