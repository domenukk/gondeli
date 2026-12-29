// SPDX-License-Identifier: MIT OR Apache-2.0
//! End-to-end integration tests for `gndli-lua`.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{
    CpuState, EmuExit, Emulator, EmulatorConfig, NondetSource, PagePerm, SoftMmu, SyscallHandler,
    SyscallKind, UserOpContext, UserOpHandler, UserOpOutcome, Value,
};
use gndli_jit::{INTERCEPT_CALLOTHER, JitConfig, JitEngine, TierPolicy, check_no_rwx};
use gndli_lua::{
    ExecutionMode, HookRunOutcome, LuaCodeInjector, LuaConfig, LuaEngine, LuaError,
    LuaHookRegistry, LuaPayloadTransform, LuaPeripheral, LuaSyscallHandler, LuaUserOpHandler,
    LuaValue, MAX_PENDING_IRQS, MAX_TRANSFORM_BYTES, apply_chain, configure_jit_for_lua_userops,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};
use gndli_system::{
    AccessKind, BusError, BusTxn, Chip, ChipConfig, ChipId, Peripheral, SecurityState,
};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);

const CODE_BASE: u64 = 0x1000;
const DATA_BASE: u64 = 0x2000;
const MMIO_BASE: u64 = 0x4000_0000;
const MMIO_SIZE: u64 = 0x1000;

struct MiniDecoder {
    info: IsaInfo,
    digest: [u8; 32],
}

impl MiniDecoder {
    fn new() -> Self {
        let info = IsaInfo {
            language_id: "mini-lua:LE:64:default".to_string(),
            arch: ArchId::Custom(0x4c55_4131),
            endian: Endianness::Little,
            addr_bits: 64,
            spaces: vec![
                SpaceDef {
                    id: CONST_SP,
                    name: "const".to_string(),
                    kind: AddressSpaceKind::Constant,
                    addr_bytes: 8,
                    wordsize: 1,
                    is_default: false,
                    big_endian: false,
                },
                SpaceDef {
                    id: RAM_SP,
                    name: "ram".to_string(),
                    kind: AddressSpaceKind::Ram,
                    addr_bytes: 8,
                    wordsize: 1,
                    is_default: true,
                    big_endian: false,
                },
                SpaceDef {
                    id: REG_SP,
                    name: "register".to_string(),
                    kind: AddressSpaceKind::Register,
                    addr_bytes: 4,
                    wordsize: 1,
                    is_default: false,
                    big_endian: false,
                },
                SpaceDef {
                    id: UNIQ_SP,
                    name: "unique".to_string(),
                    kind: AddressSpaceKind::Unique,
                    addr_bytes: 4,
                    wordsize: 1,
                    is_default: false,
                    big_endian: false,
                },
            ],
            default_space: RAM_SP,
            const_space: CONST_SP,
            register_space: REG_SP,
            unique_space: UNIQ_SP,
            registers: RegisterMap::new(
                REG_SP,
                vec![
                    RegisterDef {
                        name: "R0".to_string(),
                        offset: 0,
                        size: 8,
                    },
                    RegisterDef {
                        name: "R1".to_string(),
                        offset: 8,
                        size: 8,
                    },
                    RegisterDef {
                        name: "R2".to_string(),
                        offset: 16,
                        size: 8,
                    },
                    RegisterDef {
                        name: "cr0".to_string(),
                        offset: 64,
                        size: 4,
                    },
                    RegisterDef {
                        name: "PC".to_string(),
                        offset: 128,
                        size: 8,
                    },
                ],
            ),
            context_fields: Vec::new(),
            user_ops: vec![
                "pause".to_string(),
                "custom_crypto".to_string(),
                "maybe_delegate".to_string(),
                "stop_now".to_string(),
                "jump_to".to_string(),
                "syscall".to_string(),
                "halt_cpu".to_string(),
            ],
            program_counter: Some("PC".to_string()),
            stack_pointer: None,
            default_context: ContextState::ZERO,
            noflow_mask: ContextState::ZERO,
            max_inst_len: 1,
            unique_base: 0,
            unique_mask: 0,
        };
        Self {
            info,
            digest: [0x5a; 32],
        }
    }
}

fn vn_const(val: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST_SP,
        offset: val,
        size,
    }
}

fn vn_reg(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: REG_SP,
        offset,
        size,
    }
}

fn vn_ram(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: RAM_SP,
        offset,
        size,
    }
}

fn callother(uid: u32, out: Option<Varnode>, mut args: Vec<Varnode>) -> PcodeInst {
    let mut inputs = Vec::with_capacity(args.len() + 1);
    inputs.push(vn_const(u64::from(uid), 4));
    inputs.append(&mut args);
    PcodeInst {
        op: PcodeOp::CallOther,
        output: out,
        inputs,
        target_space: None,
        user_op: Some(UserOpId(uid)),
    }
}

impl Decoder for MiniDecoder {
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let Some(&tag) = bytes.first() else {
            return Err(SleighError::NoMatch { addr, available: 0 });
        };
        struct DecodedSpec {
            mnemonic: &'static str,
            ops: Vec<PcodeInst>,
        }
        let spec = match tag {
            // 0x00: NOP
            0x00 => DecodedSpec {
                mnemonic: "nop",
                ops: Vec::new(),
            },
            // 0x01: R0 = R0 + 1
            0x01 => DecodedSpec {
                mnemonic: "inc_r0",
                ops: vec![PcodeInst {
                    op: PcodeOp::IntAdd,
                    output: Some(vn_reg(0, 8)),
                    inputs: vec![vn_reg(0, 8), vn_const(1, 8)],
                    target_space: None,
                    user_op: None,
                }],
            },
            // 0x02: CALLOTHER pause()
            0x02 => DecodedSpec {
                mnemonic: "pause",
                ops: vec![callother(0, None, Vec::new())],
            },
            // 0x03: R0 = CALLOTHER custom_crypto(R1, cr0)
            0x03 => DecodedSpec {
                mnemonic: "crypto",
                ops: vec![callother(
                    1,
                    Some(vn_reg(0, 8)),
                    vec![vn_reg(8, 8), vn_reg(64, 4)],
                )],
            },
            // 0x04: R0 = CALLOTHER maybe_delegate(R1)
            0x04 => DecodedSpec {
                mnemonic: "mdeleg",
                ops: vec![callother(2, Some(vn_reg(0, 8)), vec![vn_reg(8, 8)])],
            },
            // 0x05: CALLOTHER stop_now()
            0x05 => DecodedSpec {
                mnemonic: "stop",
                ops: vec![callother(3, None, Vec::new())],
            },
            // 0x06: CALLOTHER jump_to(R1)
            0x06 => DecodedSpec {
                mnemonic: "jmp_op",
                ops: vec![callother(4, None, vec![vn_reg(8, 8)])],
            },
            // 0x07: CALLOTHER syscall()
            0x07 => DecodedSpec {
                mnemonic: "syscall",
                ops: vec![callother(5, None, Vec::new())],
            },
            // 0x08: R1 = R1 + 10
            0x08 => DecodedSpec {
                mnemonic: "add_r1",
                ops: vec![PcodeInst {
                    op: PcodeOp::IntAdd,
                    output: Some(vn_reg(8, 8)),
                    inputs: vec![vn_reg(8, 8), vn_const(10, 8)],
                    target_space: None,
                    user_op: None,
                }],
            },
            // 0x09: BRANCH CODE_BASE + 3
            0x09 => DecodedSpec {
                mnemonic: "jmp3",
                ops: vec![PcodeInst {
                    op: PcodeOp::Branch,
                    output: None,
                    inputs: vec![vn_ram(CODE_BASE + 3, 8)],
                    target_space: None,
                    user_op: None,
                }],
            },
            // 0x0a: CALLOTHER halt_cpu()
            0x0a => DecodedSpec {
                mnemonic: "hlt",
                ops: vec![callother(6, None, Vec::new())],
            },
            _ => {
                return Err(SleighError::NoMatch {
                    addr,
                    available: bytes.len(),
                });
            }
        };
        Ok(DecodedInst {
            addr,
            len: 1,
            mnemonic: spec.mnemonic.to_string(),
            operands_text: String::new(),
            ops: spec.ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }

    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        self.digest
    }
}

struct CountingFallback {
    calls: Arc<AtomicUsize>,
}

impl UserOpHandler for CountingFallback {
    fn handle(
        &mut self,
        user_op: UserOpId,
        name: &str,
        _args: &[Value],
        out_size: Option<u8>,
        _ctx: &mut UserOpContext<'_>,
    ) -> Result<UserOpOutcome, EmuExit> {
        let _prev = self.calls.fetch_add(1, Ordering::Relaxed);
        match name {
            "maybe_delegate" => Ok(UserOpOutcome::Continue(Some(Value::from_u64(
                999,
                out_size.unwrap_or(8),
            )))),
            "halt_cpu" => Ok(UserOpOutcome::Exit(EmuExit::Halted)),
            other => Err(EmuExit::UnmodeledOp {
                user_op,
                name: other.to_string(),
                addr: Address::new(RAM_SP, CODE_BASE),
            }),
        }
    }
}

struct FallbackSyscall {
    calls: Arc<AtomicUsize>,
}

impl SyscallHandler for FallbackSyscall {
    fn handle_syscall(
        &mut self,
        cpu: &mut CpuState,
        _mmu: &mut SoftMmu,
        isa: &IsaInfo,
        _addr: Address,
        _kind: SyscallKind,
        _nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        let _prev = self.calls.fetch_add(1, Ordering::Relaxed);
        cpu.set_reg(isa, "R0", 0x777)
            .map_err(|err| EmuExit::HostTrap(err.to_string()))?;
        Ok(None)
    }
}

fn new_emu(code: &[u8]) -> Emulator {
    let decoder = Arc::new(MiniDecoder::new());
    let mut emu = Emulator::new(decoder, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(Address::new(RAM_SP, CODE_BASE), 0x1000, PagePerm::RX)
        .expect("map code");
    emu.mmu_mut()
        .map_range(Address::new(RAM_SP, DATA_BASE), 0x1000, PagePerm::RW)
        .expect("map data");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, CODE_BASE), code, true)
        .expect("write code");
    emu.set_pc(Address::new(RAM_SP, CODE_BASE));
    emu
}

#[test]
fn sandbox_isolation_fuel_limit_module_reuse_and_no_rwx() {
    let cfg = LuaConfig {
        max_fuel: 5_000,
        max_memory_bytes: 1024 * 1024,
        enable_jit: true,
        deterministic: true,
        ..LuaConfig::default()
    };
    let engine = LuaEngine::new(cfg).expect("create engine");

    let blocked = [
        "return os.execute('true')",
        "return io.open('/etc/passwd', 'r')",
        "return package.loadlib('libc.so.6', 'system')",
        "return loadfile('/etc/passwd')",
        "return dofile('/etc/passwd')",
        "return require('math')",
        "return debug.getregistry()",
        "return string.dump(function() return 1 end)",
    ];
    for snippet in blocked {
        let res = engine.eval(snippet);
        assert!(res.is_err(), "sandbox must reject `{snippet}`, got {res:?}");
    }
    // Both text and binary `load()` are disabled (shadowed to `nil`) in strict sandbox mode.
    assert!(engine.eval(r#"return load("return 1", nil, "b")"#).is_err());
    assert!(engine.eval(r#"return load("return 1")"#).is_err());

    let inf = engine.exec("while true do end");
    assert!(
        matches!(inf, Err(LuaError::FuelExhausted { .. })),
        "infinite loop must exhaust fuel cleanly, got {inf:?}"
    );

    let m1 = engine
        .load_module(
            "sum",
            r#"
            local n = ...
            local s = 0
            for i = 1, n do s = s + i end
            return s
            "#,
        )
        .expect("load module");
    let m2 = engine
        .load_module(
            "sum",
            r#"
            local n = ...
            local s = 0
            for i = 1, n do s = s + i end
            return s
            "#,
        )
        .expect("cached module");
    assert_eq!(m1, m2, "identical source must reuse cached module handle");
    assert!(engine.has_module("sum").expect("has_module"));
    assert_eq!(engine.call_module_as::<i64>(m1, 50).expect("call 1"), 1275);
    assert_eq!(engine.call_module_as::<i64>(m1, 100).expect("call 2"), 5050);

    let telem = engine.telemetry();
    assert!(telem.calls >= 12);
    assert!(telem.fuel_used > 0);
    assert!(telem.errors > blocked.len() as u64);

    let mode = engine.execution_mode().expect("exec mode");
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    {
        assert_eq!(mode, ExecutionMode::NativeJit);
        assert!(engine.compiled_code_slots().expect("slots") > 0);
    }
    #[cfg(not(feature = "jit"))]
    {
        assert_eq!(mode, ExecutionMode::Interpreter);
    }
    assert!(
        check_no_rwx().is_empty(),
        "RWX mapping detected after Lua JIT execution"
    );

    assert!(engine.reset().is_ok());
    assert!(!engine.has_module("sum").expect("cleared after reset"));
    assert!(matches!(
        engine.call_module(m1, 1),
        Err(LuaError::NotFound(_))
    ));
}

#[test]
fn lua_userop_override_delegation_varnode_and_jit_intercept() {
    // Program: pause; crypto; mdeleg (delegates); halt_cpu
    let mut emu = new_emu(&[0x02, 0x03, 0x04, 0x0a]);
    emu.set_reg("R1", 0x10).expect("set R1");
    emu.set_reg("cr0", 7).expect("set cr0");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, DATA_BASE), &[0xaa, 0xbb])
        .expect("seed ram");

    let fb_calls = Arc::new(AtomicUsize::new(0));
    let mut handler = LuaUserOpHandler::new(LuaConfig::default())
        .expect("userop handler")
        .with_fallback(Box::new(CountingFallback {
            calls: Arc::clone(&fb_calls),
        }));

    handler
        .register(
            "pause",
            r#"
            return function(emu)
                emu.reg_write("R2", 0x55)
                return nil
            end
            "#,
        )
        .expect("reg pause");
    handler
        .register(
            "custom_crypto",
            r#"
            return function(emu)
                local vn = emu.arg_varnode(2)
                assert(vn.reg_name == "cr0", "expected cr0 varnode")
                assert(vn.size == 4, "expected 4-byte cr0")
                assert(vn.offset == 64, "expected offset 64")
                assert(#emu.args == 2)
                local raw = emu.mem_read(0x2000, 2)
                assert(string.byte(raw, 1) == 0xaa)
                emu.mem_write(0x2000, string.char(0xde, 0xad))
                local a = emu.arg(1)
                local b = emu.arg(2)
                emu.reg_write("R1", 0)
                return (a ~ 0x5a) + b
            end
            "#,
        )
        .expect("reg custom_crypto");
    handler
        .register(
            "maybe_delegate",
            r#"
            return function(emu)
                assert(emu.reg_read("R0") == ((0x10 ~ 0x5a) + 7), "custom_crypto output mismatch")
                if emu.arg(1) == 0 then
                    return "unhandled"
                end
                return emu.arg(1) * 3
            end
            "#,
        )
        .expect("reg maybe_delegate");
    handler
        .register("stop_now", "return function() return 'halt' end")
        .expect("reg stop_now");
    handler
        .register(
            "jump_to",
            "return function(emu) emu.set_pc(emu.arg(1)); return nil end",
        )
        .expect("reg jump_to");

    let mut jit = JitEngine::new(JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: 1,
        },
        ..JitConfig::default()
    })
    .expect("jit engine");
    // Warm up inline `pause` handling before installing Lua userop.
    emu.set_user_op_handler(Box::new(gndli_emu::DefaultUserOpHandler));
    let _warm = jit.run(&mut emu, 1).expect("warm jit");
    assert_eq!(emu.get_reg("R2").expect("R2"), 0);

    // Install Lua userop handler and configure JIT so `pause` is never bypassed.
    emu.set_pc(Address::new(RAM_SP, CODE_BASE));
    emu.set_user_op_handler(Box::new(handler));
    let epoch = configure_jit_for_lua_userops(&mut jit);
    assert_ne!(jit.intercept_mask() & INTERCEPT_CALLOTHER, 0);
    assert!(epoch >= 1);

    let exit = jit.run(&mut emu, 64).expect("jit run");
    assert_eq!(exit, EmuExit::Halted);
    assert_eq!(emu.get_reg("R2").expect("R2 from Lua pause"), 0x55);
    // `maybe_delegate(0)` returned `"unhandled"` -> fallback returned 999.
    assert_eq!(emu.get_reg("R0").expect("R0 from fallback"), 999);
    assert!(fb_calls.load(Ordering::Relaxed) >= 2);
    let mut mem = [0u8; 2];
    emu.mmu_mut()
        .read_bytes(Address::new(RAM_SP, DATA_BASE), &mut mem)
        .expect("read ram");
    assert_eq!(mem, [0xde, 0xad]);

    // Verify `jump_to` redirects PC, high-bit 64-bit register round-trip, and `stop_now` halts.
    let mut emu2 = new_emu(&[0x06, 0x01, 0x05]);
    emu2.set_reg("R1", u128::from(CODE_BASE + 2))
        .expect("set target");
    emu2.set_reg("R2", 0xdead_beef_cafe_babe).expect("set hi");
    let mut h2 = LuaUserOpHandler::new(LuaConfig::default()).expect("h2");
    h2.register_body(
        "jump_to",
        r#"
        local hi = emu.reg_read("R2")
        assert(hi == (0xdeadbeefcafebabe | 0))
        emu.reg_write("R2", ~hi)
        emu.set_pc(emu.arg(1))
        "#,
    )
    .expect("reg jump");
    h2.register_body("stop_now", "return 'halt'")
        .expect("reg stop");
    emu2.set_user_op_handler(Box::new(h2));
    assert_eq!(emu2.run(16), EmuExit::Halted);
    assert_eq!(emu2.get_reg("R0").expect("R0 skipped inc"), 0);
    assert_eq!(
        emu2.get_reg("R2").expect("R2 bitnot"),
        u128::from(!0xdead_beef_cafe_babe_u64)
    );
}

#[test]
fn lua_hooks_snapshot_restore_skip_and_syscalls() {
    // Program: inc_r0; inc_r0; add_r1; jmp3; nop; inc_r0
    // Offsets: 0(+1),  1(+1),  2(+10), 3(->3)
    let mut emu = new_emu(&[0x01, 0x01, 0x08, 0x00, 0x01]);
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, DATA_BASE), &[0x11])
        .expect("seed data");

    let mut hooks = LuaHookRegistry::new(LuaConfig::default()).expect("hook registry");
    // Snapshot at CODE_BASE + 0 on first visit, mutate RAM.
    let _snap_id = hooks
        .add_code_hook(
            CODE_BASE,
            r#"
            local taken = nil
            return function(emu, _addr)
                if taken == nil then
                    taken = emu.snapshot()
                    saved_snap = taken
                    emu.mem_write(0x2000, string.char(0x22))
                end
                return "continue"
            end
            "#,
        )
        .expect("add snap hook");
    // At CODE_BASE + 1: first hit restores snapshot once (reverting RAM to 0x11 and R0 to 0).
    let _rewind_id = hooks
        .add_code_hook(
            CODE_BASE + 1,
            r#"
            local rewound = false
            return function(emu, _addr)
                if not rewound then
                    rewound = true
                    local b = string.byte(emu.mem_read(0x2000, 1), 1)
                    assert(b == 0x22)
                    emu.restore(saved_snap)
                    return "continue"
                end
                return "continue"
            end
            "#,
        )
        .expect("add rewind hook");
    // Skip `add_r1` at CODE_BASE + 2 so R1 stays 0.
    let _skip_id = hooks
        .add_code_hook(CODE_BASE + 2, "return function() return 'skip' end")
        .expect("add skip hook");
    // Range hook stops before CODE_BASE + 4 (final inc_r0).
    let stop_id = hooks
        .add_range_hook(
            CODE_BASE + 4,
            CODE_BASE + 5,
            "return function() return 'stop' end",
        )
        .expect("add stop hook");
    // Block hook counts block entries.
    let _blk_id = hooks
        .add_block_hook(
            r#"
            block_hits = 0
            return function(_emu, _addr)
                block_hits = block_hits + 1
            end
            "#,
        )
        .expect("add block hook");

    let outcome = hooks.run(&mut emu, 64).expect("run hooks");
    assert_eq!(
        outcome,
        HookRunOutcome::StoppedByHook {
            hook: stop_id,
            addr: Address::new(RAM_SP, CODE_BASE + 4),
        }
    );
    assert_eq!(emu.get_reg("R0").expect("R0"), 2);
    assert_eq!(emu.get_reg("R1").expect("R1 skipped"), 0);
    let mut byte = [0u8; 1];
    emu.mmu_mut()
        .read_bytes(Address::new(RAM_SP, DATA_BASE), &mut byte)
        .expect("read reverted ram");
    assert_eq!(byte[0], 0x11, "CoW snapshot restore must revert RAM byte");
    let block_hits: i64 = hooks
        .engine()
        .get_global("block_hits")
        .expect("block_hits global");
    assert!(block_hits >= 2);

    // Exact-address-only breakpoint fast path (no range/block hooks).
    let mut emu_bp = new_emu(&[0x01, 0x08, 0x01]);
    let mut bp_hooks = LuaHookRegistry::new(LuaConfig::default()).expect("bp hooks");
    let _skip_bp = bp_hooks
        .add_code_hook(CODE_BASE + 1, "return function() return 'skip' end")
        .expect("add bp skip");
    assert_eq!(
        bp_hooks.run(&mut emu_bp, 3).expect("run bp hooks"),
        HookRunOutcome::Completed(EmuExit::StepLimit)
    );
    assert_eq!(emu_bp.get_reg("R0").expect("bp R0"), 2);
    assert_eq!(emu_bp.get_reg("R1").expect("bp R1 skipped"), 0);
    assert!(!emu_bp.has_breakpoint(Address::new(RAM_SP, CODE_BASE + 1)));

    // Passive CodeInjector adapter (including edge callback via jmp3).
    let injector = LuaCodeInjector::from_source(
        "insns = 0; edges = 0\n\
         function on_insn(_addr, _mnem, _len, _ic) insns = insns + 1 end\n\
         function on_edge(_from, _to, _ind) edges = edges + 1 end",
        LuaConfig::default(),
    )
    .expect("injector");
    let inj_engine = Arc::clone(injector.engine());
    let mut emu_inj = new_emu(&[0x09, 0x00, 0x00, 0x01]);
    let _err_before = injector.take_last_error().expect("take err");
    emu_inj.set_code_injector(Some(Box::new(injector)));
    assert_eq!(emu_inj.run(2), EmuExit::StepLimit);
    assert_eq!(inj_engine.get_global::<i64>("insns").expect("insns"), 2);
    assert_eq!(inj_engine.get_global::<i64>("edges").expect("edges"), 1);

    // Syscall handler with fallback delegation and exit code.
    let fb_calls = Arc::new(AtomicUsize::new(0));
    let mut sys = LuaSyscallHandler::new(LuaConfig::default())
        .expect("syscall handler")
        .with_handler(
            r#"
            return function(emu, kind, _imm)
                assert(kind == "syscall")
                local nr = emu.reg_read("R1")
                if nr == 1 then
                    emu.reg_write("R0", 0x1234)
                    return nil
                elseif nr == 2 then
                    return "unhandled"
                end
                return 42
            end
            "#,
        )
        .expect("set syscall handler")
        .with_fallback(Box::new(FallbackSyscall {
            calls: Arc::clone(&fb_calls),
        }));

    let dec = MiniDecoder::new();
    let isa = dec.isa_info();
    let mut cpu = CpuState::new(isa);
    let mut mmu = SoftMmu::default();
    let pc = Address::new(RAM_SP, CODE_BASE);

    cpu.set_reg(isa, "R1", 1).expect("nr=1");
    assert_eq!(
        sys.handle_syscall(&mut cpu, &mut mmu, isa, pc, SyscallKind::Syscall, None),
        Ok(None)
    );
    assert_eq!(cpu.get_reg(isa, "R0").expect("R0"), 0x1234);

    cpu.set_reg(isa, "R1", 2).expect("nr=2");
    assert_eq!(
        sys.handle_syscall(&mut cpu, &mut mmu, isa, pc, SyscallKind::Syscall, None),
        Ok(None)
    );
    assert_eq!(cpu.get_reg(isa, "R0").expect("R0 fallback"), 0x777);
    assert_eq!(fb_calls.load(Ordering::Relaxed), 1);

    cpu.set_reg(isa, "R1", 60).expect("nr=60");
    assert_eq!(
        sys.handle_syscall(&mut cpu, &mut mmu, isa, pc, SyscallKind::Syscall, None),
        Ok(Some(42))
    );
}

#[test]
fn lua_peripheral_on_live_chip_reset_irq_and_snapshot() {
    let irq_seen = Arc::new(AtomicU32::new(0));
    let irq_clone = Arc::clone(&irq_seen);
    let src = r#"
        local ctrl = 0
        local data = 0x11223344

        function on_read(offset, _size)
            if offset == 0 then return ctrl end
            if offset == 4 then return data end
            return 0
        end

        function on_write(offset, _size, val)
            if offset == 0 then
                ctrl = val
                if (val & 1) ~= 0 then
                    raise_irq(7)
                else
                    clear_irq(7)
                end
            elseif offset == 4 then
                data = val
            end
        end

        function on_reset()
            ctrl = 0
            data = 0x11223344
        end

        function on_snapshot()
            return string.pack("<I8I8", ctrl, data)
        end

        function on_restore(blob)
            ctrl, data = string.unpack("<I8I8", blob)
        end
    "#;
    let periph =
        LuaPeripheral::from_source("lua_timer", MMIO_BASE, MMIO_SIZE, src, LuaConfig::default())
            .expect("build peripheral")
            .with_default_irq(7)
            .expect("default irq")
            .with_irq_callback(move |irq| irq_clone.store(irq, Ordering::Relaxed))
            .expect("irq cb");
    assert_eq!(periph.base(), MMIO_BASE);
    assert!(periph.ttd_supported());

    let decoder = Arc::new(MiniDecoder::new());
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "soc0"), decoder).expect("chip");
    chip.map_peripheral(MMIO_BASE, Box::new(periph))
        .expect("map peripheral");

    let rd = |off: u64| {
        BusTxn::cpu(
            ChipId(0),
            MMIO_BASE + off,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            1,
        )
    };
    let wr = |off: u64| {
        BusTxn::cpu(
            ChipId(0),
            MMIO_BASE + off,
            4,
            AccessKind::Write,
            SecurityState::NonSecure,
            1,
        )
    };

    assert_eq!(
        chip.bus_mut().read_u32(rd(4)).expect("init data"),
        0x1122_3344
    );
    chip.bus_mut()
        .write_u32(wr(4), 0xcafe_babe)
        .expect("write data");
    chip.bus_mut().write_u32(wr(0), 1).expect("raise irq");
    assert_eq!(irq_seen.load(Ordering::Relaxed), 7);
    assert_eq!(chip.bus_mut().collect_pending_irqs(), vec![7]);

    let snap = chip.snapshot().expect("chip snapshot");

    // Mutate after snapshot, then restore.
    chip.bus_mut()
        .write_u32(wr(4), 0xdead_0001)
        .expect("mutate");
    chip.bus_mut().write_u32(wr(0), 0).expect("clear irq");
    assert!(chip.bus_mut().collect_pending_irqs().is_empty());

    chip.restore(&snap).expect("chip restore");
    assert_eq!(
        chip.bus_mut().read_u32(rd(4)).expect("restored"),
        0xcafe_babe
    );
    assert_eq!(chip.bus_mut().collect_pending_irqs(), vec![7]);

    // Reset returns power-on defaults and clears IRQs.
    chip.reset().expect("chip reset");
    assert_eq!(
        chip.bus_mut().read_u32(rd(4)).expect("reset data"),
        0x1122_3344
    );
    assert!(chip.bus_mut().collect_pending_irqs().is_empty());

    // Corrupt peripheral snapshot header fails closed without mutating live state.
    let mut bad_snap = snap;
    let _prev = bad_snap
        .bus_snapshots_mut()
        .insert(MMIO_BASE, b"BAD!".to_vec());
    assert!(chip.restore(&bad_snap).is_err());
    assert_eq!(
        chip.bus_mut()
            .read_u32(rd(4))
            .expect("unchanged after bad restore"),
        0x1122_3344
    );
}

#[test]
fn lua_payload_transform_and_bounds() {
    let xor = LuaPayloadTransform::from_source(
        r#"
        function transform(bytes)
            local out = {}
            for i = 1, #bytes do
                out[i] = string.char(string.byte(bytes, i) ~ 0x5a)
            end
            return table.concat(out)
        end
        "#,
        1024,
        LuaConfig::default(),
    )
    .expect("xor transform");

    let rev = LuaPayloadTransform::from_closure(
        "return function(bytes) return string.reverse(bytes) end",
        1024,
        LuaConfig::default(),
    )
    .expect("rev transform");

    let plain = b"\x00gondeli\xff";
    let enc = xor.apply(plain).expect("encode");
    assert_eq!(xor.apply(&enc).expect("decode"), plain);
    let chained = apply_chain(plain, &[xor, rev]).expect("chain");
    let mut expected: Vec<u8> = plain.iter().map(|b| b ^ 0x5a).collect();
    expected.reverse();
    assert_eq!(chained, expected);

    let bomb = LuaPayloadTransform::from_source(
        "function transform(bytes) return string.rep(bytes, 16) end",
        10,
        LuaConfig::default(),
    )
    .expect("bomb transform");
    let err = bomb
        .apply(b"AB")
        .expect_err("must enforce max_output_bytes");
    assert_eq!(
        err,
        LuaError::OutputTooLarge {
            actual: 32,
            limit: 10,
        }
    );

    // Ensure `LuaValue` re-export is usable cleanly.
    assert_eq!(LuaValue::Int(7), LuaValue::Int(7));

    // MAX_TRANSFORM_BYTES aligns with cit-lua's 64 MiB single-string ceiling.
    assert_eq!(MAX_TRANSFORM_BYTES, 64 * 1024 * 1024);
    let too_big = LuaPayloadTransform::from_source(
        "function transform(b) return b end",
        MAX_TRANSFORM_BYTES + 1,
        LuaConfig::default(),
    );
    assert!(matches!(too_big, Err(LuaError::InvalidConfig(_))));
}

#[test]
fn peripheral_raise_irq_enforces_cap_and_preserves_snapshot() {
    let src = r#"
        function on_read(_offset, _size) return 0 end
        function on_write(offset, _size, val)
            if offset == 0 then
                for i = 0, val - 1 do
                    raise_irq(i)
                end
            elseif offset == 4 then
                raise_irq(val)
            end
        end
        function on_snapshot() return "ok" end
        function on_restore(_blob) end
    "#;
    let cfg = LuaConfig {
        max_fuel: 2_000_000,
        ..LuaConfig::default()
    };
    let mut periph =
        LuaPeripheral::from_source("irq_cap", MMIO_BASE, MMIO_SIZE, src, cfg).expect("periph");
    let txn = |off: u64| {
        BusTxn::cpu(
            ChipId(0),
            MMIO_BASE + off,
            4,
            AccessKind::Write,
            SecurityState::NonSecure,
            1,
        )
    };
    let cap_u32 = u32::try_from(MAX_PENDING_IRQS).expect("cap fits u32");
    periph
        .write(0, &txn(0), &cap_u32.to_le_bytes())
        .expect("fill exact cap");
    assert_eq!(periph.pending_irqs().len(), MAX_PENDING_IRQS);

    // Re-raising an already-pending IRQ is idempotent even at the cap.
    periph
        .write(4, &txn(4), &0u32.to_le_bytes())
        .expect("duplicate irq allowed at cap");
    assert_eq!(periph.pending_irqs().len(), MAX_PENDING_IRQS);

    // Raising a new distinct IRQ beyond the cap fails closed without breaking snapshot().
    let err = periph
        .write(4, &txn(4), &cap_u32.to_le_bytes())
        .expect_err("must reject irq past cap");
    assert!(matches!(err, BusError::DeviceFault { .. }));
    assert_eq!(periph.pending_irqs().len(), MAX_PENDING_IRQS);
    assert!(periph.snapshot().is_ok());
}

#[test]
fn snapshot_restore_rejects_cross_isa_mismatch() {
    let mut dec_b = MiniDecoder::new();
    dec_b.info.language_id = "mini-other:LE:64:default".to_string();
    dec_b.digest = [0xa5; 32];

    let mut emu_a = new_emu(&[0x01]);
    emu_a.set_reg("R0", 0x11).expect("set R0 A");

    let mut emu_b = Emulator::new(Arc::new(dec_b), EmulatorConfig::default());
    emu_b
        .mmu_mut()
        .map_range(Address::new(RAM_SP, CODE_BASE), 0x1000, PagePerm::RX)
        .expect("map B code");
    emu_b
        .mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, CODE_BASE), &[0x01], true)
        .expect("write B code");
    emu_b.set_pc(Address::new(RAM_SP, CODE_BASE));
    emu_b.set_reg("R0", 0x99).expect("set R0 B");

    let mut hooks = LuaHookRegistry::new(LuaConfig::default()).expect("hooks");
    let _id = hooks
        .add_code_hook(
            CODE_BASE,
            r#"
            return function(emu, _addr)
                if saved_id == nil then
                    saved_id = emu.snapshot()
                    return "stop"
                end
                emu.restore(saved_id)
                return "continue"
            end
            "#,
        )
        .expect("add hook");

    assert!(matches!(
        hooks.run(&mut emu_a, 4),
        Ok(HookRunOutcome::StoppedByHook { .. })
    ));
    let err = hooks
        .run(&mut emu_b, 4)
        .expect_err("cross-ISA restore must fail");
    assert!(
        matches!(&err, LuaError::Runtime(msg) if msg.contains("ISA mismatch")),
        "expected ISA mismatch error, got {err:?}"
    );
    assert_eq!(
        emu_b.get_reg("R0").expect("R0 B untouched"),
        0x99,
        "failed restore must leave active CPU state untouched"
    );
}

#[test]
fn hook_noop_set_pc_matches_between_bp_and_stepped_and_checks_space() {
    for with_block_hook in [false, true] {
        let mut emu = new_emu(&[0x01, 0x01]);
        let mut hooks = LuaHookRegistry::new(LuaConfig::default()).expect("hooks");
        let _id = hooks
            .add_code_hook(
                CODE_BASE,
                r#"
                hits = 0
                return function(emu, _addr)
                    hits = hits + 1
                    emu.set_pc(emu.pc())
                    return "continue"
                end
                "#,
            )
            .expect("add noop set_pc hook");
        if with_block_hook {
            let _blk = hooks
                .add_block_hook("return function(_emu, _addr) return 'continue' end")
                .expect("add dummy block hook");
        }
        assert_eq!(
            hooks.run(&mut emu, 2).expect("run"),
            HookRunOutcome::Completed(EmuExit::StepLimit)
        );
        assert_eq!(emu.get_reg("R0").expect("R0"), 2);
        assert_eq!(
            hooks.engine().get_global::<i64>("hits").expect("hits"),
            1,
            "with_block_hook={with_block_hook} should fire once and execute instruction"
        );
        assert!(!emu.has_breakpoint(Address::new(RAM_SP, CODE_BASE)));
    }

    // Address hook must not match a breakpoint at the same offset in a non-default space.
    let mut emu_alt = new_emu(&[0x01]);
    let alt_pc = Address::new(AddressSpaceId(9), CODE_BASE);
    emu_alt.add_breakpoint(alt_pc);
    emu_alt.set_pc(alt_pc);
    let mut hooks_alt = LuaHookRegistry::new(LuaConfig::default()).expect("hooks alt");
    let _id = hooks_alt
        .add_code_hook(
            CODE_BASE,
            "fired = false\nreturn function() fired = true; return 'stop' end",
        )
        .expect("add alt hook");
    assert_eq!(
        hooks_alt.run(&mut emu_alt, 2).expect("run alt"),
        HookRunOutcome::Completed(EmuExit::Breakpoint(alt_pc))
    );
    assert!(
        !hooks_alt
            .engine()
            .get_global::<bool>("fired")
            .expect("fired")
    );
}
