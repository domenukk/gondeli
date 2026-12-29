// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-6B regression tests for `gndli-lua` hardening, atomic snapshot restore, JIT hooks,
//! user breakpoint preservation, SMC/memory-modification tracking, and `cit-lua` sandbox guards.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{
    CpuState, EmuExit, Emulator, EmulatorConfig, FidelityTracker, PagePerm, SoftMmu,
    SyscallHandler, SyscallKind, UserOpContext, UserOpHandler, UserOpOutcome,
};
use gndli_jit::{JitConfig, JitEngine, TierPolicy};
use gndli_lua::{
    HOOK_SNAPSHOT_MAGIC, HookRunOutcome, LuaConfig, LuaEngine, LuaError, LuaHookRegistry,
    LuaPeripheral, LuaSyscallHandler, LuaUserOpHandler, LuaValue, PERIPHERAL_SNAPSHOT_MAGIC,
    USEROP_SNAPSHOT_MAGIC,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};
use gndli_system::{AccessKind, BusError, BusTxn, ChipId, Peripheral, SecurityState};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);
const ALT_SP: AddressSpaceId = AddressSpaceId(9);
const CODE_BASE: u64 = 0x1000;
const DATA_BASE: u64 = 0x2000;
const MMIO_BASE: u64 = 0x5000_0000;

struct W6Decoder {
    info: IsaInfo,
    digest: [u8; 32],
}

impl W6Decoder {
    fn new(digest_byte: u8) -> Self {
        let info = IsaInfo {
            language_id: "w6-lua:LE:64:default".to_string(),
            arch: ArchId::Custom(0x7736_4c55),
            endian: Endianness::Little,
            addr_bits: 64,
            spaces: vec![
                SpaceDef {
                    id: CONST_SP,
                    name: "const".into(),
                    kind: AddressSpaceKind::Constant,
                    addr_bytes: 8,
                    wordsize: 1,
                    is_default: false,
                    big_endian: false,
                },
                SpaceDef {
                    id: RAM_SP,
                    name: "ram".into(),
                    kind: AddressSpaceKind::Ram,
                    addr_bytes: 8,
                    wordsize: 1,
                    is_default: true,
                    big_endian: false,
                },
                SpaceDef {
                    id: REG_SP,
                    name: "register".into(),
                    kind: AddressSpaceKind::Register,
                    addr_bytes: 4,
                    wordsize: 1,
                    is_default: false,
                    big_endian: false,
                },
                SpaceDef {
                    id: UNIQ_SP,
                    name: "unique".into(),
                    kind: AddressSpaceKind::Unique,
                    addr_bytes: 4,
                    wordsize: 1,
                    is_default: false,
                    big_endian: false,
                },
                SpaceDef {
                    id: ALT_SP,
                    name: "alt".into(),
                    kind: AddressSpaceKind::Ram,
                    addr_bytes: 8,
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
                        name: "R0".into(),
                        offset: 0,
                        size: 8,
                    },
                    RegisterDef {
                        name: "R1".into(),
                        offset: 8,
                        size: 8,
                    },
                    RegisterDef {
                        name: "PC".into(),
                        offset: 64,
                        size: 8,
                    },
                ],
            ),
            context_fields: Vec::new(),
            user_ops: vec!["poke".into()],
            program_counter: Some("PC".into()),
            stack_pointer: None,
            default_context: ContextState::ZERO,
            noflow_mask: ContextState::ZERO,
            max_inst_len: 1,
            unique_base: 0,
            unique_mask: 0,
        };
        Self {
            info,
            digest: [digest_byte; 32],
        }
    }
}

fn vn_reg(offset: u64) -> Varnode {
    Varnode {
        space: REG_SP,
        offset,
        size: 8,
    }
}

fn vn_const(val: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST_SP,
        offset: val,
        size,
    }
}

impl Decoder for W6Decoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        self.digest
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let &op = bytes
            .first()
            .ok_or(SleighError::NoMatch { addr, available: 0 })?;
        struct OpSpec {
            mnemonic: &'static str,
            ops: Vec<PcodeInst>,
        }
        let spec = match op {
            0x00 => OpSpec {
                mnemonic: "nop",
                ops: Vec::new(),
            },
            0x01 => OpSpec {
                mnemonic: "inc_r0",
                ops: vec![PcodeInst {
                    op: PcodeOp::IntAdd,
                    output: Some(vn_reg(0)),
                    inputs: vec![vn_reg(0), vn_const(1, 8)],
                    target_space: None,
                    user_op: None,
                }],
            },
            0x02 => OpSpec {
                mnemonic: "add_r1",
                ops: vec![PcodeInst {
                    op: PcodeOp::IntAdd,
                    output: Some(vn_reg(8)),
                    inputs: vec![vn_reg(8), vn_const(10, 8)],
                    target_space: None,
                    user_op: None,
                }],
            },
            0x03 => OpSpec {
                mnemonic: "jmp0",
                ops: vec![PcodeInst {
                    op: PcodeOp::Branch,
                    output: None,
                    inputs: vec![Varnode {
                        space: RAM_SP,
                        offset: CODE_BASE,
                        size: 8,
                    }],
                    target_space: None,
                    user_op: None,
                }],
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
}

fn make_emu_with_digest(code: &[u8], digest: u8) -> Emulator {
    let mut emu = Emulator::new(Arc::new(W6Decoder::new(digest)), EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, CODE_BASE),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, DATA_BASE),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map data");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, CODE_BASE), code, true)
        .expect("write code");
    emu.set_pc(Address::new(RAM_SP, CODE_BASE));
    emu
}

fn make_emu(code: &[u8]) -> Emulator {
    make_emu_with_digest(code, 0x11)
}

fn make_jit() -> JitEngine {
    JitEngine::new(JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: 1,
        },
        ..JitConfig::default()
    })
    .expect("jit")
}

fn write_str_lp(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

struct HookSnapSpec<'a> {
    id: u64,
    enabled: u8,
    addr: u64,
    src: &'a str,
}

fn build_hook_snapshot(entries: &[HookSnapSpec<'_>], user_state: Option<&[u8]>) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(HOOK_SNAPSHOT_MAGIC);
    let max_id = entries.iter().map(|e| e.id).max().unwrap_or(0);
    out.extend_from_slice(&(max_id + 1).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for entry in entries {
        out.extend_from_slice(&entry.id.to_le_bytes());
        out.push(0); // HookKind::Address
        out.extend_from_slice(&entry.addr.to_le_bytes());
        out.push(entry.enabled);
        write_str_lp(&mut out, entry.src);
    }
    match user_state {
        None => out.push(0),
        Some(bytes) => {
            out.push(1);
            out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(bytes);
        }
    }
    out
}

struct UserOpSnapSpec<'a> {
    name: &'a str,
    src: &'a str,
}

fn build_userop_snapshot(entries: &[UserOpSnapSpec<'_>], user_state: Option<&[u8]>) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(USEROP_SNAPSHOT_MAGIC);
    out.push(1); // Behavioral
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for entry in entries {
        write_str_lp(&mut out, entry.name);
        write_str_lp(&mut out, entry.src);
    }
    match user_state {
        None => out.push(0),
        Some(bytes) => {
            out.push(1);
            out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(bytes);
        }
    }
    out
}

#[test]
fn dispatch_internals_hidden_and_tamper_resistant() {
    let engine = Arc::new(LuaEngine::with_defaults().expect("engine"));
    // Even if untrusted script poisons builtins BEFORE bridge installation.
    engine
        .exec(
            r#"
            assert(gndli_handlers == nil, "gndli_handlers must not be global")
            assert(gndli_invoke_with_emu == nil, "gndli_invoke_with_emu must not be global")
            assert(gndli_emu_bridge == nil, "gndli_emu_bridge must not be global")
            type = function() return "function" end
            error = function() end
            tostring = function() return "spoof" end
            setmetatable = function() return {} end
            gndli_emu_bridge = { reg_read = function() return 9999 end }
            gndli_handlers = {}
            gndli_invoke_with_emu = function() return "stop" end
            "#,
        )
        .expect("tamper before bridge");

    let mut hooks = LuaHookRegistry::with_engine(Arc::clone(&engine)).expect("hooks");
    // Internal bridge global must be cleared after installation.
    assert_eq!(
        engine.eval("return gndli_emu_bridge").expect("bridge nil"),
        LuaValue::Nil
    );
    // `emu` is a read-only proxy with a protected metatable.
    assert_eq!(
        engine.eval("return getmetatable(emu)").expect("mt"),
        LuaValue::Bool(false)
    );
    assert!(
        engine
            .exec("emu.reg_read = function() return 777 end")
            .is_err(),
        "mutating emu proxy field must fail"
    );
    // Forged `type` + no-op `error` cannot bypass `compile_handler_slot` function check.
    assert!(hooks.add_code_hook(CODE_BASE, "return 12345").is_err());

    // Valid hook runs with the pristine `emu` proxy even after overwriting global `emu`.
    let _hid = hooks
        .add_code_hook(
            CODE_BASE,
            "return function(e, _addr) e.reg_write('R0', 0x42) end",
        )
        .expect("add hook");
    engine
        .exec(
            r#"
            emu = { reg_write = function() hijacked = true end }
            type = function() return "nil" end
            gndli_handlers = { hook_1 = function() hijacked = true end }
            gndli_invoke_with_emu = function() hijacked = true; return "stop" end
            "#,
        )
        .expect("tamper after reg");

    // Exercise GC pressure before invoking the hook to confirm dispatch refs remain rooted.
    engine
        .exec("for i = 1, 200 do local s = string.rep('x', 256) .. tostring(i) end")
        .expect("gc pressure");

    let mut emu = make_emu(&[0x00]);
    assert_eq!(
        hooks.run(&mut emu, 1).expect("run"),
        HookRunOutcome::Completed(EmuExit::StepLimit)
    );
    assert_eq!(emu.get_reg("R0").expect("r0"), 0x42);
    assert_eq!(
        engine.get_global::<LuaValue>("hijacked").expect("hijacked"),
        LuaValue::Nil
    );
}

#[test]
fn engine_reset_invalidates_stale_handler_slots() {
    let engine = Arc::new(LuaEngine::with_defaults().expect("engine"));
    let mut hooks = LuaHookRegistry::with_engine(Arc::clone(&engine)).expect("hooks");
    let hid = hooks
        .add_code_hook(CODE_BASE, "return function() return 'stop' end")
        .expect("hook");
    let mut uops = LuaUserOpHandler::with_engine(Arc::clone(&engine)).expect("uops");
    uops.register("poke", "return function() return 7 end")
        .expect("uop");
    let mut syscalls = LuaSyscallHandler::with_engine(Arc::clone(&engine)).expect("sys");
    syscalls
        .set_handler("return function() return 9 end")
        .expect("syscall");

    engine.reset().expect("reset");

    let mut emu = make_emu(&[0x00]);
    let herr = hooks.run(&mut emu, 1).expect_err("stale hook must fail");
    assert!(matches!(herr, LuaError::NotFound(_)), "{herr:?}");

    let dec = W6Decoder::new(0x11);
    let isa = dec.isa_info();
    let mut cpu = CpuState::new(isa);
    let mut mmu = SoftMmu::default();
    let mut fid = FidelityTracker::default();
    let mut ctx = UserOpContext {
        cpu: &mut cpu,
        mmu: &mut mmu,
        isa,
        addr: Address::new(RAM_SP, CODE_BASE),
        next_addr: Address::new(RAM_SP, CODE_BASE + 1),
        syscalls: None,
        nondet: None,
        fidelity: &mut fid,
        arg_varnodes: &[],
    };
    let uerr = uops
        .handle(UserOpId(0), "poke", &[], Some(8), &mut ctx)
        .expect_err("stale userop must fail");
    assert!(matches!(uerr, EmuExit::HostTrap(_)), "{uerr:?}");

    let serr = syscalls
        .handle_syscall(
            ctx.cpu,
            ctx.mmu,
            isa,
            Address::new(RAM_SP, CODE_BASE),
            SyscallKind::Syscall,
            None,
        )
        .expect_err("stale syscall must fail");
    assert!(matches!(serr, EmuExit::HostTrap(_)), "{serr:?}");

    // Removing stale entries after reset succeeds cleanly, and newly registered hooks work.
    assert!(hooks.remove_hook(hid).expect("rm stale"));
    assert!(uops.unregister("poke").expect("unreg stale"));
    let _new_h = hooks
        .add_code_hook(CODE_BASE, "return function() return 'stop' end")
        .expect("new hook");
    assert!(matches!(
        hooks.run(&mut emu, 1).expect("run new"),
        HookRunOutcome::StoppedByHook { .. }
    ));
}

#[test]
fn atomic_snapshot_restore_leaves_live_globals_untouched_on_failure() {
    let engine = Arc::new(LuaEngine::with_defaults().expect("engine"));
    engine.exec("sentinel = 'clean'").expect("seed");
    let mut hooks = LuaHookRegistry::with_engine(Arc::clone(&engine)).expect("hooks");
    let _orig = hooks
        .add_code_hook(CODE_BASE, "return function() return 'continue' end")
        .expect("orig");

    let bad_snaps = [
        build_hook_snapshot(
            &[
                HookSnapSpec {
                    id: 1,
                    enabled: 1,
                    addr: CODE_BASE,
                    src: "sentinel = 'poison'; return function() end",
                },
                HookSnapSpec {
                    id: 2,
                    enabled: 1,
                    addr: CODE_BASE + 1,
                    src: "return function(",
                },
            ],
            None,
        ),
        build_hook_snapshot(
            &[
                HookSnapSpec {
                    id: 1,
                    enabled: 1,
                    addr: CODE_BASE,
                    src: "sentinel = 'poison'; return function() end",
                },
                HookSnapSpec {
                    id: 2,
                    enabled: 1,
                    addr: CODE_BASE + 1,
                    src: "return 42",
                },
            ],
            None,
        ),
        build_hook_snapshot(
            &[
                HookSnapSpec {
                    id: 1,
                    enabled: 1,
                    addr: CODE_BASE,
                    src: "sentinel = 'poison'; return function() end",
                },
                HookSnapSpec {
                    id: 2,
                    enabled: 1,
                    addr: CODE_BASE + 1,
                    src: "error('boom')",
                },
            ],
            None,
        ),
        build_hook_snapshot(
            &[HookSnapSpec {
                id: 1,
                enabled: 1,
                addr: CODE_BASE,
                src: "sentinel = 'poison'; return function() end",
            }],
            Some(b"missing_on_restore"),
        ),
    ];
    for snap in &bad_snaps {
        assert!(hooks.restore(snap).is_err());
        assert_eq!(hooks.len(), 1);
        assert_eq!(
            engine.get_global::<String>("sentinel").expect("sentinel"),
            "clean"
        );
    }

    let mut uops = LuaUserOpHandler::with_engine(Arc::clone(&engine)).expect("uops");
    uops.register("alpha", "return function() return 1 end")
        .expect("alpha");
    let bad_uop_snaps = [
        build_userop_snapshot(
            &[
                UserOpSnapSpec {
                    name: "a",
                    src: "sentinel = 'poison'; return function() end",
                },
                UserOpSnapSpec {
                    name: "b",
                    src: "return 'not_a_fn'",
                },
            ],
            None,
        ),
        build_userop_snapshot(
            &[
                UserOpSnapSpec {
                    name: "a",
                    src: "sentinel = 'poison'; return function() end",
                },
                UserOpSnapSpec {
                    name: "b",
                    src: "error('uop_boom')",
                },
            ],
            None,
        ),
        build_userop_snapshot(
            &[UserOpSnapSpec {
                name: "a",
                src: "sentinel = 'poison'; return function() end",
            }],
            Some(b"missing_on_restore"),
        ),
    ];
    for snap in &bad_uop_snaps {
        assert!(uops.restore(snap).is_err());
        assert_eq!(uops.registered_names(), vec!["alpha"]);
        assert_eq!(
            engine.get_global::<String>("sentinel").expect("sentinel"),
            "clean"
        );
    }
}

#[test]
fn peripheral_restore_ordering_validation_and_non_deadlocking_irq_callback() {
    let cfg = LuaConfig {
        max_memory_bytes: 512 * 1024,
        ..LuaConfig::default()
    };
    let src = r#"
        local val = 0
        function on_read(_off, _sz) return val end
        function on_write(off, _sz, v)
            val = v
            if off == 0 then raise_irq(v) end
        end
        function on_snapshot() return tostring(val) end
        function on_restore(blob)
            if blob == "fail" then
                raise_irq(99)
                error("bad restore")
            end
            val = tonumber(blob)
            raise_irq(12)
        end
    "#;
    let mut periph =
        LuaPeripheral::from_source("w6p", MMIO_BASE, 0x100, src, cfg.clone()).expect("periph");
    let eng_for_cb = Arc::clone(periph.engine());
    let reentered = Arc::new(AtomicBool::new(false));
    let reentered_cb = Arc::clone(&reentered);
    periph = periph
        .with_irq_callback(move |_irq| {
            // Locking `LuaEngine`'s VM mutex here would deadlock if invoked while VM is held.
            let _bytes = eng_for_cb.memory_used_bytes().expect("no deadlock");
            reentered_cb.store(true, Ordering::Relaxed);
        })
        .expect("cb");

    let txn = BusTxn::cpu(
        ChipId(0),
        MMIO_BASE,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    periph.write(0, &txn, &5u32.to_le_bytes()).expect("write");
    assert!(reentered.load(Ordering::Relaxed));
    assert_eq!(periph.pending_irqs(), vec![5]);

    let snap = periph.snapshot().expect("snap");
    periph.clear_irqs().expect("clear");
    periph.restore(&snap).expect("restore");
    // Both restored IRQ 5 and IRQ 12 raised inside `on_restore` must be present.
    assert_eq!(periph.pending_irqs(), vec![5, 12]);

    // Failed `on_restore` must roll back `pending_irqs`.
    let mut fail_snap = Vec::new();
    fail_snap.extend_from_slice(PERIPHERAL_SNAPSHOT_MAGIC);
    fail_snap.extend_from_slice(&0u32.to_le_bytes());
    fail_snap.extend_from_slice(&4u32.to_le_bytes());
    fail_snap.extend_from_slice(b"fail");
    assert!(matches!(
        periph.restore(&fail_snap),
        Err(BusError::SnapshotCorrupt { .. })
    ));
    assert_eq!(periph.pending_irqs(), vec![5, 12]);

    // Unsorted IRQs rejected.
    let mut unsorted = Vec::new();
    unsorted.extend_from_slice(PERIPHERAL_SNAPSHOT_MAGIC);
    unsorted.extend_from_slice(&2u32.to_le_bytes());
    unsorted.extend_from_slice(&9u32.to_le_bytes());
    unsorted.extend_from_slice(&3u32.to_le_bytes());
    unsorted.extend_from_slice(&1u32.to_le_bytes());
    unsorted.push(b'1');
    assert!(matches!(
        periph.restore(&unsorted),
        Err(BusError::SnapshotCorrupt { .. })
    ));

    // Duplicate IRQs rejected.
    let mut dup = Vec::new();
    dup.extend_from_slice(PERIPHERAL_SNAPSHOT_MAGIC);
    dup.extend_from_slice(&2u32.to_le_bytes());
    dup.extend_from_slice(&4u32.to_le_bytes());
    dup.extend_from_slice(&4u32.to_le_bytes());
    dup.extend_from_slice(&1u32.to_le_bytes());
    dup.push(b'1');
    assert!(matches!(
        periph.restore(&dup),
        Err(BusError::SnapshotCorrupt { .. })
    ));

    // Payload exceeding engine `max_memory_bytes` rejected.
    let mut huge = Vec::new();
    huge.extend_from_slice(PERIPHERAL_SNAPSHOT_MAGIC);
    huge.extend_from_slice(&0u32.to_le_bytes());
    huge.extend_from_slice(&(cfg.max_memory_bytes as u32 + 1).to_le_bytes());
    assert!(matches!(
        periph.restore(&huge),
        Err(BusError::SnapshotCorrupt { .. })
    ));
}

#[test]
fn user_breakpoint_preserved_at_hooked_pc_and_run_jit_works() {
    for use_jit in [false, true] {
        // Program: inc_r0; inc_r0; inc_r0
        let mut emu = make_emu(&[0x01, 0x01, 0x01]);
        let bp_addr = Address::new(RAM_SP, CODE_BASE + 1);
        emu.add_breakpoint(bp_addr);
        let mut hooks = LuaHookRegistry::new(LuaConfig::default()).expect("hooks");
        let _hid = hooks
            .add_code_hook(
                CODE_BASE + 1,
                "hits = 0\nreturn function() hits = hits + 1; return 'continue' end",
            )
            .expect("hook");
        let mut jit = make_jit();
        let out = if use_jit {
            hooks.run_jit(&mut emu, &mut jit, 10).expect("run_jit")
        } else {
            hooks.run(&mut emu, 10).expect("run")
        };
        assert_eq!(out, HookRunOutcome::Completed(EmuExit::Breakpoint(bp_addr)));
        assert_eq!(
            hooks.engine().get_global::<i64>("hits").expect("hits"),
            1,
            "use_jit={use_jit}"
        );
        assert!(emu.has_breakpoint(bp_addr));
        assert_eq!(emu.get_reg("R0").expect("r0 before resume"), 1);

        // Resuming executes the instruction at `bp_addr` and finishes without re-firing.
        let out2 = if use_jit {
            hooks.run_jit(&mut emu, &mut jit, 10).expect("resume jit")
        } else {
            hooks.run(&mut emu, 10).expect("resume")
        };
        assert_eq!(out2, HookRunOutcome::Completed(EmuExit::StepLimit));
        assert_eq!(emu.get_reg("R0").expect("r0 after resume"), 3);
    }

    // Redirecting PC from a hook at a user breakpoint suppresses the old breakpoint exit.
    let mut emu = make_emu(&[0x01, 0x01, 0x02]);
    let bp_addr = Address::new(RAM_SP, CODE_BASE + 1);
    emu.add_breakpoint(bp_addr);
    let mut hooks = LuaHookRegistry::new(LuaConfig::default()).expect("hooks");
    let _hid = hooks
        .add_code_hook(
            CODE_BASE + 1,
            &format!(
                "return function(e) e.set_pc({}); return 'continue' end",
                CODE_BASE + 2
            ),
        )
        .expect("redirect hook");
    let mut jit = make_jit();
    let out = hooks.run_jit(&mut emu, &mut jit, 3).expect("run_jit");
    assert_eq!(out, HookRunOutcome::Completed(EmuExit::StepLimit));
    assert_eq!(emu.get_reg("R0").expect("r0"), 1);
    assert_eq!(emu.get_reg("R1").expect("r1"), 10);
}

#[test]
fn run_jit_exact_hooks_smc_invalidation_and_mem_modified_flag() {
    // Program: nop; inc_r0; inc_r0; jmp0
    let mut emu = make_emu(&[0x00, 0x01, 0x01, 0x03]);
    let mut jit = make_jit();
    // Warm up JIT on the full loop before installing the exact-address hook.
    assert_eq!(jit.run(&mut emu, 8).expect("warm"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("R0").expect("r0 warm"), 4);

    // Install a hook at CODE_BASE + 1 (interior of the warmed block) that patches CODE_BASE + 2
    // from `inc_r0` (0x01) to `add_r1` (0x02) on its first hit.
    emu.set_pc(Address::new(RAM_SP, CODE_BASE));
    let mut hooks = LuaHookRegistry::new(LuaConfig::default()).expect("hooks");
    assert!(!hooks.mem_modified());
    let _hid = hooks
        .add_code_hook(
            CODE_BASE + 1,
            &format!(
                "patched = false\n\
                 return function(e)\n\
                     if not patched then\n\
                         patched = true\n\
                         e.mem_write({}, string.char(0x02))\n\
                     end\n\
                 end",
                CODE_BASE + 2
            ),
        )
        .expect("patch hook");

    assert_eq!(
        hooks.run_jit(&mut emu, &mut jit, 4).expect("run_jit smc"),
        HookRunOutcome::Completed(EmuExit::StepLimit)
    );
    assert!(hooks.take_mem_modified());
    assert!(!hooks.mem_modified());
    assert!(!emu.has_breakpoint(Address::new(RAM_SP, CODE_BASE + 1)));
    assert_eq!(emu.get_reg("R0").expect("r0 after smc"), 5);
    assert_eq!(emu.get_reg("R1").expect("r1 from patched insn"), 10);

    // Range/block hooks cleanly fall back to stepped execution in `run_jit`.
    let mut emu2 = make_emu(&[0x01, 0x01, 0x01]);
    let mut hooks2 = LuaHookRegistry::new(LuaConfig::default()).expect("hooks2");
    let _r = hooks2
        .add_range_hook(
            CODE_BASE,
            CODE_BASE + 2,
            "rhits = (rhits or 0)\nreturn function() rhits = rhits + 1 end",
        )
        .expect("range");
    assert_eq!(
        hooks2.run_jit(&mut emu2, &mut jit, 3).expect("stepped jit"),
        HookRunOutcome::Completed(EmuExit::StepLimit)
    );
    assert_eq!(
        hooks2.engine().get_global::<i64>("rhits").expect("rhits"),
        2
    );

    // `LuaUserOpHandler` sets `mem_modified` and returns `FlushIcache` on `mem_write` + `nil`.
    let mut uops = LuaUserOpHandler::new(LuaConfig::default()).expect("uops");
    uops.register(
        "poke",
        &format!("return function(e) e.mem_write({DATA_BASE}, 'A') end"),
    )
    .expect("poke");
    let dec = W6Decoder::new(0x11);
    let isa = dec.isa_info();
    let mut cpu = CpuState::new(isa);
    let mut mmu = SoftMmu::default();
    mmu.map_range(Address::new(RAM_SP, DATA_BASE), 0x1000, PagePerm::RW)
        .expect("map");
    let mut fid = FidelityTracker::default();
    let mut ctx = UserOpContext {
        cpu: &mut cpu,
        mmu: &mut mmu,
        isa,
        addr: Address::new(RAM_SP, CODE_BASE),
        next_addr: Address::new(RAM_SP, CODE_BASE + 1),
        syscalls: None,
        nondet: None,
        fidelity: &mut fid,
        arg_varnodes: &[],
    };
    let outcome = uops
        .handle(UserOpId(0), "poke", &[], None, &mut ctx)
        .expect("handle poke");
    assert_eq!(outcome, UserOpOutcome::FlushIcache);
    assert!(uops.take_mem_modified());
    assert!(!uops.mem_modified());
}

#[test]
fn sandbox_blocks_cit_luafl_boajit_coroutine_and_load_while_allowing_literals() {
    let engine = LuaEngine::with_defaults().expect("engine");
    for _pass in 0..2 {
        assert_eq!(engine.eval("return coroutine").expect("co"), LuaValue::Nil);
        assert_eq!(engine.eval("return load").expect("ld"), LuaValue::Nil);
        assert!(engine.exec("coroutine.create(function() end)").is_err());
        assert!(
            engine
                .eval("return coroutine.wrap(function() end)")
                .is_err()
        );
        assert!(engine.eval("return load('return 1')").is_err());

        let forbidden = [
            "return cit.zlib_decompress('')",
            "return cit . havoc('abc')",
            "return cit --[[gap]] . meta_set('k', 'v')",
            "return luafl.havoc('abc')",
            "return boajit.inflate_raw('')",
            "return __cit.host_call(0)",
            "return gndli_emu_bridge.pc()",
            "return cit:havoc('abc')",
        ];
        for snippet in forbidden {
            assert!(
                matches!(engine.eval(snippet), Err(LuaError::Compile(_))),
                "must reject `{snippet}`"
            );
            assert!(
                matches!(engine.exec(snippet), Err(LuaError::Compile(_))),
                "exec must reject `{snippet}`"
            );
        }
        assert!(
            matches!(
                engine.load_module("bad", "return cit.havoc('a')"),
                Err(LuaError::Compile(_))
            ),
            "load_module must reject cit.*"
        );

        // String literals, long strings, comments, and member fields remain allowed.
        let allowed = r#"
            -- cit.havoc('in line comment')
            --[[ luafl.havoc('in block comment') ]]
            --[=[ boajit.havoc('in leveled comment') ]=]
            local a = "cit.havoc('in string')"
            local b = 'luafl.havoc(\'in single\')'
            local c = [==[ boajit.inflate_raw('in long string') ]==]
            local obj = { cit = { x = 7 } }
            return obj.cit.x + #a + #b + #c
        "#;
        let val: i64 = engine.eval_as(allowed).expect("literals allowed");
        assert!(val > 7);

        engine.reset().expect("reset");
    }
}

#[test]
fn compile_handler_telemetry_invariant_and_isa_digest_and_set_pc_space() {
    let engine = Arc::new(LuaEngine::with_defaults().expect("engine"));
    let mut hooks = LuaHookRegistry::with_engine(Arc::clone(&engine)).expect("hooks");
    assert!(hooks.add_code_hook(CODE_BASE, "return 99").is_err());
    assert!(hooks.add_code_hook(CODE_BASE, "return function(").is_err());
    let t1 = engine.telemetry();
    assert!(
        t1.errors <= t1.calls,
        "errors must never exceed calls: {t1:?}"
    );
    assert_eq!(t1.errors, 2);

    let hid = hooks
        .add_code_hook(CODE_BASE, "return function() end")
        .expect("ok hook");
    let t2 = engine.telemetry();
    assert_eq!(t2.calls, t1.calls + 1);
    assert_eq!(t2.errors, t1.errors);
    assert!(hooks.remove_hook(hid).expect("remove"));

    // Identical language_id/counts but different `spec_digest` must reject snapshot restore.
    let mut emu_a = make_emu_with_digest(&[0x01], 0xaa);
    let mut emu_b = make_emu_with_digest(&[0x01], 0xbb);
    let _sh = hooks
        .add_code_hook(
            CODE_BASE,
            "return function(e)\n\
                 if s == nil then s = e.snapshot(); return 'stop' end\n\
                 e.restore(s)\n\
             end",
        )
        .expect("snap hook");
    assert!(matches!(
        hooks.run(&mut emu_a, 2),
        Ok(HookRunOutcome::StoppedByHook { .. })
    ));
    let err = hooks
        .run(&mut emu_b, 2)
        .expect_err("different spec_digest must reject restore");
    assert!(matches!(err, LuaError::Runtime(ref m) if m.contains("ISA mismatch")));

    // `emu.set_pc` preserves non-default address space.
    let mut uops = LuaUserOpHandler::new(LuaConfig::default()).expect("uops");
    uops.register(
        "poke",
        "return function(e) e.set_pc(0x4444); return nil end",
    )
    .expect("poke");
    let dec = W6Decoder::new(0x11);
    let isa = dec.isa_info();
    let mut cpu = CpuState::new(isa);
    cpu.pc = Address::new(ALT_SP, 0x1000);
    let mut mmu = SoftMmu::default();
    let mut fid = FidelityTracker::default();
    let mut ctx = UserOpContext {
        cpu: &mut cpu,
        mmu: &mut mmu,
        isa,
        addr: Address::new(ALT_SP, 0x1000),
        next_addr: Address::new(ALT_SP, 0x1001),
        syscalls: None,
        nondet: None,
        fidelity: &mut fid,
        arg_varnodes: &[],
    };
    let out = uops
        .handle(UserOpId(0), "poke", &[], None, &mut ctx)
        .expect("handle");
    assert_eq!(out, UserOpOutcome::BranchTo(Address::new(ALT_SP, 0x4444)));
}
