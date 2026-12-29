// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14C tests for `gndli-lua`:
//! 1. `LuaIoMode::{Sandboxed, Memory, ScopedDir}` isolation, VFS, `require`, `coroutine`, and
//!    symlink/escape/binary-load/debug/intrinsic blocking.
//! 2. Frozen read-only `gndli.{Action, UserOp, Syscall}` (and `emu.*`) typed enum sentinel tables
//!    with zero collision against 64-bit integer returns from `on_userop`.
//! 3. `emu.set_pc(addr)` and `emu.return_from_hook(...)` control-flow redirection across Tier-0
//!    and JIT (`run_jit`), across `hook_addr`, `hook_range`, and `hook_block`, with `nil`,
//!    `gndli.Action.Continue`, and `gndli.Action.Skip` (plus unredirected `Skip`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{
    CpuState, EmuExit, Emulator, EmulatorConfig, FidelityTracker, NondetSource, PagePerm, SoftMmu,
    SyscallHandler, SyscallKind, UserOpContext, UserOpHandler, UserOpOutcome, Value,
};
use gndli_jit::{JitConfig, JitEngine};
use gndli_lua::{
    HookRunOutcome, LuaConfig, LuaEngine, LuaHookRegistry, LuaIoMode, LuaSyscallHandler,
    LuaUserOpHandler,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const CODE_BASE: u64 = 0x1000;
const PAGE_BYTES: u64 = 0x1000;
const REG_SIZE_BYTES: u32 = 8;
const INSN_LEN_BYTES: u8 = 4;
const STACK_BASE: u64 = 0x8000;
const FALLBACK_USEROP_RET: u64 = 0xdead_beef;
const FALLBACK_SYSCALL_EXIT: i32 = 99;
const MAGIC_USEROP_TAG_VALS: [i64; 7] = [0, 1, 2, 3, -1, i64::MAX, i64::MIN];

const OP_NOP: u8 = 0x00;
const OP_ADD_R0_1: u8 = 0x01;
const OP_ADD_R0_10: u8 = 0x02;
const OP_ADD_R0_100: u8 = 0x03;
const OP_ADD_R0_1000: u8 = 0x04;
const OP_HALT: u8 = 0x0f;
const OP_BRANCH_PLUS8: u8 = 0x05;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gndli_w14c_lua_{label}_{}_{nanos}_{seq}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

struct TinyDecoder {
    info: IsaInfo,
}

impl TinyDecoder {
    fn new(arch: ArchId) -> Self {
        let regs = if arch == ArchId::X86_64 {
            vec![
                RegisterDef {
                    name: "RIP".to_string(),
                    offset: 0,
                    size: REG_SIZE_BYTES,
                },
                RegisterDef {
                    name: "RSP".to_string(),
                    offset: 8,
                    size: REG_SIZE_BYTES,
                },
                RegisterDef {
                    name: "RAX".to_string(),
                    offset: 16,
                    size: REG_SIZE_BYTES,
                },
                RegisterDef {
                    name: "R0".to_string(),
                    offset: 24,
                    size: REG_SIZE_BYTES,
                },
            ]
        } else {
            vec![
                RegisterDef {
                    name: "PC".to_string(),
                    offset: 0,
                    size: REG_SIZE_BYTES,
                },
                RegisterDef {
                    name: "R0".to_string(),
                    offset: 8,
                    size: REG_SIZE_BYTES,
                },
            ]
        };
        let pc_name = regs[0].name.clone();
        let sp_name = (arch == ArchId::X86_64).then(|| "RSP".to_string());
        let info = IsaInfo {
            language_id: format!("w14c-tiny:{arch:?}:LE:64"),
            arch,
            endian: Endianness::Little,
            addr_bits: 64,
            spaces: vec![
                SpaceDef {
                    id: CONST_SP,
                    name: "const".to_string(),
                    kind: AddressSpaceKind::Constant,
                    addr_bytes: 8,
                    wordsize: 1,
                    big_endian: false,
                    is_default: false,
                },
                SpaceDef {
                    id: RAM_SP,
                    name: "ram".to_string(),
                    kind: AddressSpaceKind::Ram,
                    addr_bytes: 8,
                    wordsize: 1,
                    big_endian: false,
                    is_default: true,
                },
                SpaceDef {
                    id: REG_SP,
                    name: "register".to_string(),
                    kind: AddressSpaceKind::Register,
                    addr_bytes: 4,
                    wordsize: 1,
                    big_endian: false,
                    is_default: false,
                },
            ],
            default_space: RAM_SP,
            const_space: CONST_SP,
            register_space: REG_SP,
            unique_space: REG_SP,
            registers: RegisterMap::new(REG_SP, regs),
            context_fields: Vec::new(),
            user_ops: vec!["custom_op".to_string(), "halt_op".to_string()],
            program_counter: Some(pc_name),
            stack_pointer: sp_name,
            default_context: ContextState::ZERO,
            noflow_mask: ContextState::ZERO,
            max_inst_len: INSN_LEN_BYTES,
            unique_base: 0,
            unique_mask: 0,
        };
        Self { info }
    }

    fn r0_vn(&self) -> Varnode {
        self.info
            .registers
            .varnode_by_name("R0")
            .expect("R0 varnode")
    }
}

impl Decoder for TinyDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x14; 32]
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
        let r0 = self.r0_vn();
        let make_add = |delta: u64| {
            vec![PcodeInst {
                op: PcodeOp::IntAdd,
                output: Some(r0),
                inputs: vec![
                    r0,
                    Varnode {
                        space: CONST_SP,
                        offset: delta,
                        size: REG_SIZE_BYTES,
                    },
                ],
                target_space: None,
                user_op: None,
            }]
        };
        let (mnemonic, ops) = match op {
            OP_NOP => ("nop", Vec::new()),
            OP_ADD_R0_1 => ("add1", make_add(1)),
            OP_ADD_R0_10 => ("add10", make_add(10)),
            OP_ADD_R0_100 => ("add100", make_add(100)),
            OP_ADD_R0_1000 => ("add1000", make_add(1000)),
            OP_BRANCH_PLUS8 => (
                "jmp8",
                vec![PcodeInst {
                    op: PcodeOp::Branch,
                    output: None,
                    inputs: vec![Varnode {
                        space: RAM_SP,
                        offset: addr.offset.wrapping_add(u64::from(INSN_LEN_BYTES) * 2),
                        size: REG_SIZE_BYTES,
                    }],
                    target_space: None,
                    user_op: None,
                }],
            ),
            OP_HALT => (
                "halt",
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![Varnode {
                        space: CONST_SP,
                        offset: 1,
                        size: 4,
                    }],
                    target_space: None,
                    user_op: Some(UserOpId(1)),
                }],
            ),
            _ => ("unk", Vec::new()),
        };
        Ok(DecodedInst {
            addr,
            len: INSN_LEN_BYTES,
            delay_slot_bytes: 0,
            mnemonic: mnemonic.to_string(),
            operands_text: String::new(),
            ops,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

struct HaltOnOp;

impl UserOpHandler for HaltOnOp {
    fn handle(
        &mut self,
        _user_op: UserOpId,
        name: &str,
        _args: &[Value],
        _out_size: Option<u8>,
        ctx: &mut UserOpContext<'_>,
    ) -> Result<UserOpOutcome, EmuExit> {
        if name == "halt_op" {
            Ok(UserOpOutcome::Exit(EmuExit::Halted))
        } else {
            Err(EmuExit::HostTrap(format!(
                "unexpected {name} at {}",
                ctx.addr
            )))
        }
    }
}

struct FallbackUserOp;

impl UserOpHandler for FallbackUserOp {
    fn handle(
        &mut self,
        _user_op: UserOpId,
        _name: &str,
        _args: &[Value],
        out_size: Option<u8>,
        _ctx: &mut UserOpContext<'_>,
    ) -> Result<UserOpOutcome, EmuExit> {
        Ok(UserOpOutcome::Continue(Some(Value::from_u64(
            FALLBACK_USEROP_RET,
            out_size.unwrap_or(8),
        ))))
    }
}

struct FallbackSyscall;

impl SyscallHandler for FallbackSyscall {
    fn handle_syscall(
        &mut self,
        _cpu: &mut CpuState,
        _mmu: &mut SoftMmu,
        _isa: &IsaInfo,
        _addr: Address,
        _kind: SyscallKind,
        _nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        Ok(Some(FALLBACK_SYSCALL_EXIT))
    }
}

fn build_emu(arch: ArchId, program: &[u8]) -> Emulator {
    let dec: Arc<dyn Decoder> = Arc::new(TinyDecoder::new(arch));
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, CODE_BASE),
            PAGE_BYTES,
            PagePerm::RX | PagePerm::INIT,
        )
        .expect("map code");
    let mut buf = vec![0u8; program.len() * usize::from(INSN_LEN_BYTES)];
    for (idx, &op) in program.iter().enumerate() {
        buf[idx * usize::from(INSN_LEN_BYTES)] = op;
    }
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, CODE_BASE), &buf, true)
        .expect("write code");
    if arch == ArchId::X86_64 {
        emu.mmu_mut()
            .map_range(
                Address::new(RAM_SP, STACK_BASE),
                PAGE_BYTES,
                PagePerm::RW | PagePerm::INIT,
            )
            .expect("map stack");
        emu.set_reg("RSP", u128::from(STACK_BASE)).expect("set RSP");
    }
    emu.set_pc(Address::new(RAM_SP, CODE_BASE));
    emu.set_user_op_handler(Box::new(HaltOnOp));
    emu
}

fn assert_dangerous_globals_stripped(engine: &LuaEngine) {
    let stripped: bool = engine
        .eval_as(
            "return debug == nil and string.dump == nil and collectgarbage == nil \
             and cit == nil and __cit == nil and luafl == nil and boajit == nil \
             and (os == nil or (os.execute == nil and os.exit == nil)) \
             and (io == nil or io.popen == nil) \
             and (package == nil or (package.loaded.debug == nil and package.loadlib == nil and package.searchers[3] == nil))",
        )
        .expect("check stripped globals");
    assert!(stripped, "dangerous globals must remain nil");

    for snippet in [
        "return debug.getinfo(1)",
        "return string.dump(function() return 1 end)",
        "return collectgarbage('count')",
        "return boajit.inflate_raw('')",
        "return __cit.host_call(0)",
        "return cit.version()",
        "return luafl.noop()",
        "return gndli_emu_bridge.pc()",
    ] {
        assert!(
            engine.eval(snippet).is_err(),
            "snippet must fail: `{snippet}`"
        );
    }
}

#[test]
fn lua_io_mode_memory_supports_vfs_and_coroutines_while_blocking_escapes() {
    let cfg = LuaConfig {
        io_mode: LuaIoMode::Memory,
        ..LuaConfig::default()
    };
    let engine = LuaEngine::new(cfg).expect("memory engine");
    assert_dangerous_globals_stripped(&engine);

    let ok: String = engine
        .eval_as(
            r#"
            local f = assert(io.open("vec.bin", "wb"))
            f:write("hello-memfs")
            f:close()
            local r = assert(io.open("vec.bin", "rb"))
            local data = r:read("a")
            r:close()

            assert(os.rename("vec.bin", "vec2.bin"))
            local lf = assert(io.open("mod.lua", "wb"))
            lf:write("return 'from-dofile'")
            lf:close()
            local df = dofile("mod.lua")
            local fn = assert(loadfile("mod.lua"))
            local lr = fn()
            local tn = os.tmpname()
            assert(type(tn) == "string" and #tn > 0)
            assert(os.remove("vec2.bin"))
            assert(io.open("vec2.bin", "rb") == nil)

            assert(type(coroutine) == "table" and type(coroutine.create) == "function")
            local dyn = assert(load("return 40 + 2"))
            return data .. "|" .. df .. "|" .. lr .. "|" .. tostring(dyn())
            "#,
        )
        .expect("memfs script");
    assert_eq!(ok, "hello-memfs|from-dofile|from-dofile|42");

    #[cfg(all(
        feature = "jit",
        not(target_family = "wasm"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        let co_res: String = engine
            .eval_as(
                r#"
                local co = coroutine.create(function()
                    coroutine.yield("step1")
                    return "step2"
                end)
                local ok1, v1 = coroutine.resume(co)
                local ok2, v2 = coroutine.resume(co)
                assert(ok1 and ok2)
                return v1 .. "|" .. v2
                "#,
            )
            .expect("memfs coroutine");
        assert_eq!(co_res, "step1|step2");
    }

    // Binary load/loadfile/dofile, `require("debug")`, and `load` of forbidden namespaces are blocked.
    let blocked_checks: bool = engine
        .eval_as(
            r#"
            local ok_req_dbg = pcall(require, "debug")
            local fn_b, err_b = load("return 1", "=x", "b")
            local fn_bt, err_bt = load("return 1", "=x", "bt")
            local fn_boajit, err_bj = load("return boajit.inflate_raw('')")
            local bf = assert(io.open("bad.luac", "wb"))
            bf:write("\x1bLua\x54\x00")
            bf:close()
            local lf_b = loadfile("bad.luac", "b")
            local lf_t = loadfile("bad.luac")
            local ok_df_b = pcall(dofile, "bad.luac")
            local ef = assert(io.open("evil.lua", "wb"))
            ef:write("return boajit.inflate_raw('')")
            ef:close()
            local lf_e = loadfile("evil.lua")
            local host_open = io.open("/etc/passwd", "rb")
            return (not ok_req_dbg) and fn_b == nil and err_b ~= nil
                and fn_bt == nil and err_bt ~= nil
                and fn_boajit == nil and err_bj ~= nil
                and lf_b == nil and lf_t == nil and (not ok_df_b)
                and lf_e == nil and host_open == nil
            "#,
        )
        .expect("blocked checks");
    assert!(blocked_checks);

    // Reset preserves sandbox stripping and typed enums.
    engine.reset().expect("reset");
    assert_dangerous_globals_stripped(&engine);
    let after_reset: i64 = engine
        .eval_as("return gndli.Action.Skip.__gndli_action")
        .expect("enum after reset");
    assert_eq!(after_reset, 1);
}

#[test]
fn lua_io_mode_scoped_dir_confines_io_require_and_rejects_symlinks() {
    let root = temp_dir("scoped_root");
    let work = root.join("work");
    fs::create_dir_all(&work).expect("mkdir work");
    let outside = root.join("secret.txt");
    fs::write(&outside, "TOP_SECRET").expect("write secret");
    fs::write(
        work.join("helpers.lua"),
        "return { add = function(a, b) return a + b end }\n",
    )
    .expect("write helpers");
    fs::write(work.join("input.bin"), b"VEC123").expect("write input");
    fs::write(work.join("evil.lua"), "return boajit.inflate_raw('')\n").expect("write evil");
    let not_a_dir = root.join("file.txt");
    fs::write(&not_a_dir, "x").expect("write file");

    // Validation failures: empty, NUL, nonexistent, file, symlink leaf, symlink ancestor.
    for bad in [
        PathBuf::new(),
        PathBuf::from("a\0b"),
        root.join("does_not_exist"),
        not_a_dir,
    ] {
        let cfg = LuaConfig {
            io_mode: LuaIoMode::ScopedDir(bad.clone()),
            ..LuaConfig::default()
        };
        assert!(LuaEngine::new(cfg).is_err(), "expected error for {bad:?}");
    }

    #[cfg(unix)]
    {
        let link_leaf = root.join("work_link");
        std::os::unix::fs::symlink(&work, &link_leaf).expect("symlink leaf");
        let cfg_leaf = LuaConfig {
            io_mode: LuaIoMode::ScopedDir(link_leaf),
            ..LuaConfig::default()
        };
        assert!(LuaEngine::new(cfg_leaf).is_err());

        let inner = work.join("sub");
        fs::create_dir_all(&inner).expect("mkdir sub");
        let cfg_anc = LuaConfig {
            io_mode: LuaIoMode::ScopedDir(root.join("work_link").join("sub")),
            ..LuaConfig::default()
        };
        assert!(LuaEngine::new(cfg_anc).is_err());

        // Symlink inside `work` pointing outside must be blocked by `io.open` and `require`.
        std::os::unix::fs::symlink(&outside, work.join("leak.txt")).expect("symlink leak");
        let outside_mod = root.join("ext_mod.lua");
        fs::write(&outside_mod, "return { leaked = true }\n").expect("write ext_mod");
        std::os::unix::fs::symlink(&outside_mod, work.join("ext_mod.lua")).expect("symlink mod");
    }

    let engine = LuaEngine::new(LuaConfig {
        io_mode: LuaIoMode::ScopedDir(work.clone()),
        ..LuaConfig::default()
    })
    .expect("scoped engine");
    assert_dangerous_globals_stripped(&engine);

    let res: String = engine
        .eval_as(
            r#"
            local helpers = require("helpers")
            local rf = assert(io.open("input.bin", "rb"))
            local inp = rf:read("a")
            rf:close()
            local wf = assert(io.open("dump.bin", "wb"))
            wf:write("OUT:" .. inp .. ":" .. tostring(helpers.add(19, 23)))
            wf:close()

            assert(type(coroutine) == "table" and type(coroutine.create) == "function")

            local esc_rel = io.open("../secret.txt", "rb")
            local esc_abs = io.open("/etc/passwd", "rb")
            local ok_evil = pcall(require, "evil")
            local ok_dbg = pcall(require, "debug")
            local ok_bin = load("return 1", "=b", "b")
            return tostring(helpers.add(2, 3))
                .. "|" .. tostring(esc_rel == nil) .. "|" .. tostring(esc_abs == nil)
                .. "|" .. tostring(not ok_evil) .. "|" .. tostring(not ok_dbg)
                .. "|" .. tostring(ok_bin == nil)
            "#,
        )
        .expect("scoped script");
    assert_eq!(res, "5|true|true|true|true|true");

    #[cfg(all(
        feature = "jit",
        not(target_family = "wasm"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        let cv: i64 = engine
            .eval_as(
                r#"
                local co = coroutine.create(function() coroutine.yield(7) end)
                local ok, val = coroutine.resume(co)
                assert(ok)
                return val
                "#,
            )
            .expect("scoped coroutine");
        assert_eq!(cv, 7);
    }
    assert_eq!(
        fs::read_to_string(work.join("dump.bin")).expect("read dump"),
        "OUT:VEC123:42"
    );

    #[cfg(unix)]
    {
        let sym_blocked: bool = engine
            .eval_as(
                r#"
                local leak = io.open("leak.txt", "rb")
                local ok_ext = pcall(require, "ext_mod")
                return leak == nil and (not ok_ext)
                "#,
            )
            .expect("symlink checks");
        assert!(sym_blocked, "symlinks escaping ScopedDir must be rejected");
    }

    fs::remove_dir_all(&root).expect("cleanup");
}

#[test]
fn typed_enum_tables_are_frozen_and_never_collide_with_u64_returns() {
    // Use Memory mode so `rawset` is present and we can prove singleton spoofing fails.
    let engine = Arc::new(
        LuaEngine::new(LuaConfig {
            io_mode: LuaIoMode::Memory,
            ..LuaConfig::default()
        })
        .expect("engine"),
    );

    let frozen_ok: bool = engine
        .eval_as(
            r#"
            assert(gndli.Action.Continue.__gndli_action == 0)
            assert(gndli.Action.Skip.__gndli_action == 1)
            assert(gndli.Action.Stop.__gndli_action == 2)
            assert(gndli.UserOp.Unhandled.__gndli_userop == 1)
            assert(gndli.UserOp.Halt.__gndli_userop == 2)
            assert(gndli.UserOp.FlushIcache.__gndli_userop == 3)
            assert(gndli.Syscall.Continue.__gndli_syscall == 1)
            assert(gndli.Syscall.Unhandled.__gndli_syscall == 2)
            assert(gndli.Syscall.Halt.__gndli_syscall == 3)
            local ex = gndli.Syscall.exit(42)
            assert(ex.__gndli_syscall == 4 and ex.code == 42)
            assert(getmetatable(gndli) == false)
            assert(getmetatable(gndli.Action) == false)
            assert(getmetatable(gndli.Action.Continue) == false)
            assert(getmetatable(ex) == false)
            assert(not pcall(function() gndli.Action = 1 end))
            assert(not pcall(function() gndli.Action.Continue = 1 end))
            assert(not pcall(function() gndli.Action.Continue.__gndli_action = 9 end))
            assert(not pcall(function() gndli.UserOp.Halt = 1 end))
            assert(not pcall(function() gndli.Syscall.exit = 1 end))
            assert(not pcall(function() ex.code = 0 end))
            assert(not pcall(function() gndli.Syscall.exit("nope") end))
            assert(not pcall(function() gndli.Syscall.exit(1.5) end))
            assert(not pcall(function() gndli.Syscall.exit(1.0) end))
            assert(not pcall(function() gndli.Syscall.exit(1e30) end))
            -- Attempt to poison proxy via rawset; unwrap_return must still return canonical tag 0.
            rawset(gndli.Action.Continue, "__gndli_action", 2)
            return true
            "#,
        )
        .expect("frozen checks");
    assert!(frozen_ok);

    // 1. UserOp: every integer (including 0, 1, 2, 3, -1, i64::MAX, i64::MIN) is returned verbatim,
    //    while `gndli.UserOp.*` and `emu.UserOp.*` return typed outcomes.
    let mut uops = LuaUserOpHandler::with_engine(Arc::clone(&engine))
        .expect("uops")
        .with_fallback(Box::new(FallbackUserOp));
    uops.register(
        "echo_int",
        "return function(emu) assert(emu.UserOp == gndli.UserOp); return emu.arg(1) end",
    )
    .expect("reg echo");
    uops.register("unh", "return function() return gndli.UserOp.Unhandled end")
        .expect("reg unh");
    uops.register("hlt", "return function(emu) return emu.UserOp.Halt end")
        .expect("reg hlt");
    uops.register(
        "fls",
        "return function() return gndli.UserOp.FlushIcache end",
    )
    .expect("reg fls");
    uops.register("bad", "return function() return gndli.Action.Stop end")
        .expect("reg bad");

    let isa = TinyDecoder::new(ArchId::Custom(1)).info;
    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::default();
    let mut fidelity = FidelityTracker::default();
    let addr = Address::new(RAM_SP, CODE_BASE);
    let mut ctx = UserOpContext {
        cpu: &mut cpu,
        mmu: &mut mmu,
        isa: &isa,
        addr,
        next_addr: Address::new(RAM_SP, CODE_BASE + u64::from(INSN_LEN_BYTES)),
        syscalls: None,
        nondet: None,
        fidelity: &mut fidelity,
        arg_varnodes: &[],
    };

    for &val in &MAGIC_USEROP_TAG_VALS {
        let bits = u64::from_ne_bytes(val.to_ne_bytes());
        let out = uops
            .handle(
                UserOpId(0),
                "echo_int",
                &[Value::from_u64(bits, 8)],
                Some(8),
                &mut ctx,
            )
            .expect("echo int");
        assert_eq!(out, UserOpOutcome::Continue(Some(Value::from_u64(bits, 8))));
    }
    assert_eq!(
        uops.handle(UserOpId(0), "unh", &[], Some(8), &mut ctx)
            .expect("unh"),
        UserOpOutcome::Continue(Some(Value::from_u64(FALLBACK_USEROP_RET, 8)))
    );
    assert_eq!(
        uops.handle(UserOpId(0), "hlt", &[], None, &mut ctx)
            .expect("hlt"),
        UserOpOutcome::Exit(EmuExit::Halted)
    );
    assert_eq!(
        uops.handle(UserOpId(0), "fls", &[], None, &mut ctx)
            .expect("fls"),
        UserOpOutcome::FlushIcache
    );
    assert!(
        uops.handle(UserOpId(0), "bad", &[], None, &mut ctx)
            .is_err()
    );

    // 2. Syscall: typed `gndli.Syscall.*` and `exit(code)` + mismatch rejection.
    let mut sys = LuaSyscallHandler::with_engine(Arc::clone(&engine))
        .expect("sys")
        .with_fallback(Box::new(FallbackSyscall));
    sys.set_handler(
        r#"return function(emu, _kind, imm)
            assert(emu.Syscall == gndli.Syscall)
            if imm == 1 then return gndli.Syscall.Continue end
            if imm == 2 then return gndli.Syscall.Unhandled end
            if imm == 3 then return emu.Syscall.Halt end
            if imm == 4 then return gndli.Syscall.exit(-7) end
            return gndli.Action.Continue
        end"#,
    )
    .expect("set sys handler");
    assert_eq!(
        sys.handle_syscall(&mut cpu, &mut mmu, &isa, addr, SyscallKind::Svc(1), None)
            .expect("cont"),
        None
    );
    assert_eq!(
        sys.handle_syscall(&mut cpu, &mut mmu, &isa, addr, SyscallKind::Svc(2), None)
            .expect("unh"),
        Some(FALLBACK_SYSCALL_EXIT)
    );
    assert_eq!(
        sys.handle_syscall(&mut cpu, &mut mmu, &isa, addr, SyscallKind::Svc(3), None),
        Err(EmuExit::Halted)
    );
    assert_eq!(
        sys.handle_syscall(&mut cpu, &mut mmu, &isa, addr, SyscallKind::Svc(4), None)
            .expect("exit"),
        Some(-7)
    );
    assert!(
        sys.handle_syscall(&mut cpu, &mut mmu, &isa, addr, SyscallKind::Svc(5), None)
            .is_err()
    );

    // 3. Hook: `rawset`-tampered `gndli.Action.Continue` still continues (not Stop), `Skip` and `Stop` work.
    let mut emu = build_emu(
        ArchId::Custom(1),
        &[OP_ADD_R0_1, OP_ADD_R0_10, OP_ADD_R0_100, OP_HALT],
    );
    let mut hooks = LuaHookRegistry::with_engine(Arc::clone(&engine)).expect("hooks");
    hooks
        .add_code_hook(CODE_BASE, "return function(emu) assert(emu.Action == gndli.Action); return gndli.Action.Continue end")
        .expect("h0");
    hooks
        .add_code_hook(
            CODE_BASE + 4,
            "return function() return gndli.Action.Skip end",
        )
        .expect("h1");
    let stop_id = hooks
        .add_code_hook(
            CODE_BASE + 8,
            "return function(emu) return emu.Action.Stop end",
        )
        .expect("h2");
    let outcome = hooks.run(&mut emu, 16).expect("run");
    assert_eq!(
        outcome,
        HookRunOutcome::StoppedByHook {
            hook: stop_id,
            addr: Address::new(RAM_SP, CODE_BASE + 8),
        }
    );
    assert_eq!(emu.get_reg("R0").expect("R0"), 1);

    // Mismatched sentinel table rejected in hook.
    let mut bad_hooks = LuaHookRegistry::new(LuaConfig::default()).expect("bad hooks");
    bad_hooks
        .add_code_hook(CODE_BASE, "return function() return gndli.UserOp.Halt end")
        .expect("add bad");
    let mut emu2 = build_emu(ArchId::Custom(1), &[OP_NOP, OP_HALT]);
    assert!(bad_hooks.run(&mut emu2, 8).is_err());
}

#[derive(Clone, Copy)]
enum HookMode {
    Addr,
    Range,
    Block,
}

#[derive(Clone, Copy)]
enum ReturnKind {
    Nil,
    Continue,
    Skip,
}

#[test]
fn set_pc_redirects_across_tier0_jit_hook_kinds_and_return_actions() {
    // Program layout (4 bytes per instruction):
    // +0:  add1     (0x1000)
    // +4:  add10    (0x1004)  <-- hook redirects here -> 0x1010 (skipping add10, add100, branch)
    // +8:  add100   (0x1008)
    // +12: jmp8     (0x100c)  -> 0x1014 (creates block boundary for hook_block)
    // +16: add1000  (0x1010)  <-- redirect target
    // +20: halt     (0x1014)
    let program = [
        OP_BRANCH_PLUS8, // +0: jumps to +8 so +8 is a block entry when testing Block
        OP_ADD_R0_1,     // +4: skipped by jmp8
        OP_ADD_R0_10,    // +8: redirect trigger (0x1008) -> 0x1010
        OP_ADD_R0_100,   // +12: MUST be skipped even when returning Skip!
        OP_ADD_R0_1000,  // +16: redirect target (0x1010)
        OP_HALT,         // +20: halt (0x1014)
    ];
    let trigger = CODE_BASE + 8;
    let target = CODE_BASE + 16;

    for use_jit in [false, true] {
        for mode in [HookMode::Addr, HookMode::Range, HookMode::Block] {
            for ret in [ReturnKind::Nil, ReturnKind::Continue, ReturnKind::Skip] {
                let ret_expr = match ret {
                    ReturnKind::Nil => "nil",
                    ReturnKind::Continue => "gndli.Action.Continue",
                    ReturnKind::Skip => "gndli.Action.Skip",
                };
                let src = format!(
                    "return function(emu, addr) if addr == {trigger} then emu.set_pc({target}); return {ret_expr} end end"
                );
                let mut hooks = LuaHookRegistry::new(LuaConfig::default()).expect("hooks");
                match mode {
                    HookMode::Addr => {
                        let _id = hooks.add_code_hook(trigger, &src).expect("addr hook");
                    }
                    HookMode::Range => {
                        let _id = hooks
                            .add_range_hook(CODE_BASE, CODE_BASE + 24, &src)
                            .expect("range hook");
                    }
                    HookMode::Block => {
                        let _id = hooks.add_block_hook(&src).expect("block hook");
                    }
                }
                let mut emu = build_emu(ArchId::Custom(2), &program);
                let outcome = if use_jit {
                    let mut jit = JitEngine::new(JitConfig::default()).expect("jit");
                    hooks.run_jit(&mut emu, &mut jit, 32).expect("run_jit")
                } else {
                    hooks.run(&mut emu, 32).expect("run")
                };
                assert_eq!(outcome, HookRunOutcome::Completed(EmuExit::Halted));
                assert_eq!(
                    emu.get_reg("R0").expect("R0"),
                    1000,
                    "use_jit={use_jit} mode={} ret={ret_expr}",
                    match mode {
                        HookMode::Addr => "addr",
                        HookMode::Range => "range",
                        HookMode::Block => "block",
                    }
                );
            }
        }
    }

    // Redirecting to ANOTHER hooked address via `set_pc` + `gndli.Action.Skip` fires the second hook.
    let mut emu = build_emu(ArchId::Custom(2), &program);
    let mut hooks = LuaHookRegistry::new(LuaConfig::default()).expect("hooks");
    hooks
        .add_code_hook(
            trigger,
            &format!("return function(emu) emu.set_pc({target}); return gndli.Action.Skip end"),
        )
        .expect("h1");
    hooks
        .add_code_hook(
            target,
            "return function(emu) emu.reg_write('R0', 77); return gndli.Action.Continue end",
        )
        .expect("h2");
    let mut jit = JitEngine::new(JitConfig::default()).expect("jit");
    assert_eq!(
        hooks.run_jit(&mut emu, &mut jit, 32).expect("run_jit"),
        HookRunOutcome::Completed(EmuExit::Halted)
    );
    assert_eq!(emu.get_reg("R0").expect("R0"), 1077);

    // Unredirected `gndli.Action.Skip` in stepped mode (range hook) still skips the instruction.
    let mut emu_skip = build_emu(
        ArchId::Custom(2),
        &[OP_ADD_R0_1, OP_ADD_R0_10, OP_ADD_R0_100, OP_HALT],
    );
    let mut range_hooks = LuaHookRegistry::new(LuaConfig::default()).expect("range");
    range_hooks
        .add_range_hook(
            CODE_BASE,
            CODE_BASE + 16,
            &format!(
                "return function(_emu, addr) if addr == {} then return gndli.Action.Skip end end",
                CODE_BASE + 4
            ),
        )
        .expect("range hook");
    assert_eq!(
        range_hooks.run(&mut emu_skip, 16).expect("run"),
        HookRunOutcome::Completed(EmuExit::Halted)
    );
    assert_eq!(emu_skip.get_reg("R0").expect("R0"), 101);

    // `emu.return_from_hook(55)` + `gndli.Action.Skip` preserves the popped return address (x86_64).
    let ret_target = CODE_BASE + 16;
    let mut emu_ret = build_emu(ArchId::X86_64, &program);
    emu_ret
        .mmu_mut()
        .write_bytes(Address::new(RAM_SP, STACK_BASE), &ret_target.to_le_bytes())
        .expect("push ret addr");
    let mut ret_hooks = LuaHookRegistry::new(LuaConfig::default()).expect("ret hooks");
    ret_hooks
        .add_code_hook(
            trigger,
            "return function(emu) emu.return_from_hook(55); return gndli.Action.Skip end",
        )
        .expect("ret hook");
    assert_eq!(
        ret_hooks.run(&mut emu_ret, 32).expect("run"),
        HookRunOutcome::Completed(EmuExit::Halted)
    );
    assert_eq!(emu_ret.get_reg("RAX").expect("RAX"), 55);
    assert_eq!(emu_ret.get_reg("R0").expect("R0"), 1000);
}

#[test]
fn review_1666_loadfile_searcher_bypasses_and_determinism_and_bom_shebang() {
    let root = temp_dir("r1666");
    let work = root.join("work");
    let sub = work.join("sub");
    fs::create_dir_all(&sub).expect("mkdir sub");
    fs::write(work.join("123"), b"return 42 -- \0tail\n").expect("write 123 nul");
    fs::write(work.join("124"), b"return boajit.inflate_raw('')\n").expect("write 124 bj");
    fs::write(work.join("evil.lua"), b"return boajit.inflate_raw('')\n").expect("write evil");
    fs::write(
        work.join("bom_shebang.lua"),
        b"\xef\xbb\xbf#!/usr/bin/env lua\nreturn 'ok_shebang'\n",
    )
    .expect("write shebang");
    fs::write(
        work.join("shebang_bin.lua"),
        b"#!/usr/bin/env lua\n\x1bLua\x54",
    )
    .expect("write sb");
    fs::write(work.join("shebang_nul.lua"), b"#!comment\0\nreturn 1\n").expect("write sn");
    fs::write(sub.join("bj.lua"), b"return boajit.inflate_raw('')\n").expect("write sub bj");
    fs::write(sub.join("good.lua"), b"return { v = 99 }\n").expect("write sub good");
    fs::write(work.join("alt.x"), b"return boajit.inflate_raw('')\n").expect("write alt.x");

    let det_engine = LuaEngine::new(LuaConfig {
        io_mode: LuaIoMode::ScopedDir(work.clone()),
        deterministic: true,
        ..LuaConfig::default()
    })
    .expect("det scoped engine");

    let checks_ok: bool = det_engine
        .eval_as(
            r#"
            -- 1. Numeric filenames coerced and checked (both NUL and forbidden namespace rejected).
            local f123 = loadfile(123)
            local ok_d123 = pcall(dofile, 123)
            local f124 = loadfile(124)
            local ok_d124 = pcall(dofile, 124)
            local fnil = loadfile(nil)
            assert(f123 == nil and (not ok_d123) and f124 == nil and (not ok_d124) and fnil == nil)

            -- 2. Valid UTF-8 BOM + shebang works; shebang + binary or NUL rejected.
            assert(dofile("bom_shebang.lua") == "ok_shebang")
            assert(loadfile("shebang_bin.lua") == nil)
            assert(loadfile("shebang_nul.lua") == nil)

            -- 3. `getmetatable(fh).__index.read` spoof cannot bypass check_src or smuggle evil file.
            local probe = assert(io.open("bom_shebang.lua", "rb"))
            local mt = getmetatable(probe)
            local real_read = mt.__index.read
            probe:close()
            mt.__index.read = function() return "" end
            local spoof_lf = loadfile("evil.lua")
            local ok_spoof_req = pcall(require, "evil")
            mt.__index.read = real_read
            assert(spoof_lf == nil and (not ok_spoof_req))

            -- 4. Custom `package.path` templates (subdir and non-.lua ext) still run check_src.
            package.path = "sub/?.lua"
            assert(require("good").v == 99)
            assert(not pcall(require, "bj"))
            package.path = "?.x"
            assert(not pcall(require, "alt"))

            -- 5. Deterministic mode strips wall-clock `os.clock`, `os.time`, and no-arg `os.date()`.
            assert(os.clock == nil and os.time == nil)
            assert(not pcall(os.date))
            assert(os.date("!%Y", 0) == "1970")
            return true
            "#,
        )
        .expect("r1666 checks");
    assert!(checks_ok);

    // Non-deterministic mode preserves `os.clock`, `os.time`, and no-arg `os.date()`.
    let nondet_engine = LuaEngine::new(LuaConfig {
        io_mode: LuaIoMode::Memory,
        deterministic: false,
        ..LuaConfig::default()
    })
    .expect("nondet mem engine");
    let clocks_ok: bool = nondet_engine
        .eval_as("return type(os.clock()) == 'number' and type(os.time()) == 'number' and type(os.date()) == 'string'")
        .expect("nondet clocks");
    assert!(clocks_ok);

    fs::remove_dir_all(&root).expect("cleanup");
}

struct OwnedLexCase {
    src: String,
    ns: &'static str,
}

fn assert_forbidden_msg(err_text: &str, ns: &str, ctx: &str) {
    let want = format!("access to restricted namespace `{ns}` is forbidden");
    assert!(
        err_text.contains(&want),
        "{ctx}: expected `{want}`, got `{err_text}`"
    );
}

#[test]
fn lua_lexer_string_escapes_shebang_whitespace_and_parens_fail_closed() {
    let tagged_bypasses = [
        "boajit|local _ = \"x\\z\n\"; return boajit.crc32(\"hello\")",
        "luafl|local _ = \"x\\z   \t\x0b\x0c\r\n  \"; return luafl.rand_below(1000)",
        "cit|local _ = 'x\\z\n\r'; return cit.crc32(\"world\")",
        "boajit|local _ = \"x\\\n\r\"; return boajit.crc32(\"hello\")",
        "__cit|local _ = \"x\\\r\n\"; return __cit.x",
        "gndli_emu_bridge|local _ = \"x\\\n\"; return gndli_emu_bridge.pc()",
        "boajit|#!\"\nreturn boajit.crc32(\"hello\")",
        "boajit|\u{feff}#!'\nreturn boajit.crc32(\"hello\")",
        "boajit|#!\"\\z\nreturn boajit.crc32(\"hello\")",
        "boajit|#![=[\nreturn boajit.crc32(\"hello\")",
        "boajit|#!x\rreturn boajit.crc32(\"hello\")",
        "boajit|#{boajit.crc32(\"hello\")}",
        "boajit|#\"a\" + boajit.crc32(\"hello\")",
        "boajit|\u{feff}#(boajit.crc32(\"hello\"))",
        "boajit|return boajit\x0b.crc32(\"hello\")",
        "boajit|return (boajit).crc32(\"hello\")",
        "luafl|return ((luafl)).rand_below(1000)",
        "cit|return (cit):crc32(\"world\")",
        "gndli_emu_bridge|return (gndli_emu_bridge).pc()",
        "boajit|if false then goto l (boajit).crc32(\"hello\") end ::l::",
        "luafl|local _ = {}\n(luafl).tc_set(\"pwn\", 1)",
    ];
    let mut bypasses: Vec<OwnedLexCase> = tagged_bypasses
        .iter()
        .map(|entry| {
            let (ns, src) = entry.split_once('|').expect("ns|src");
            OwnedLexCase {
                src: src.to_string(),
                ns,
            }
        })
        .collect();
    for prefix in [
        "local _ = {}\n",
        "local _ = {}",
        "local _ = \"\"\n",
        "local _ = ''\n",
        "local _ = [[]]\n",
        "local x\n",
        "local x, y\n",
        "local x <const> = {}\n",
    ] {
        bypasses.push(OwnedLexCase {
            src: format!("{prefix}(boajit).crc32(\"hello\")"),
            ns: "boajit",
        });
        bypasses.push(OwnedLexCase {
            src: format!("{prefix}((boajit)).crc32(\"hello\")"),
            ns: "boajit",
        });
    }
    let valid = [
        "ab|return \"a\\z   \t\x0b\x0c\r\n  b\"",
        "ab|return 'a\\z\n\rb'",
        "a\nb|return \"a\\\n\rb\"",
        "a\nb|return \"a\\\r\nb\"",
        "a\nb|return \"a\\\nb\"",
        "a\nb|return \"a\\\rb\"",
        "xboajit.crc32('ok')|return \"x\\z\nboajit.crc32('ok')\"",
        "x\nboajit.crc32('ok')|return \"x\\\n\rboajit.crc32('ok')\"",
        "ok|#!/usr/bin/env lua -- \"it's\nreturn 'ok'",
    ];
    for enable_jit in [false, true] {
        let engine = LuaEngine::new(LuaConfig {
            enable_jit,
            io_mode: LuaIoMode::Sandboxed,
            ..LuaConfig::default()
        })
        .expect("sandboxed engine");
        for (idx, c) in bypasses.iter().enumerate() {
            let m = format!("m{idx}");
            for err in [
                engine.eval(&c.src).expect_err(&m),
                engine.exec(&c.src).expect_err(&m),
                engine.load_module(&m, &c.src).expect_err(&m),
            ] {
                assert_forbidden_msg(&err.to_string(), c.ns, &m);
            }
        }
        for entry in valid {
            let (want, src) = entry.split_once('|').expect("want|src");
            let got: String = engine.eval_as(src).expect(src);
            assert_eq!(got, want, "{src}/{enable_jit}");
        }
        let ok: i64 = engine
            .eval_as("assert(boajit==nil); local f=function() return 7 end; local a={boajit={y=9}}; return f(boajit)+(a.boajit).y")
            .expect("safe boajit refs");
        let len_ok: i64 = engine.eval_as("#{1, 2, 3}").expect("hash length");
        assert_eq!([ok, len_ok], [16, 3]);
    }
    let dir = temp_dir("w14d_lex");
    for io_mode in [LuaIoMode::Memory, LuaIoMode::ScopedDir(dir.clone())] {
        let has_mod_dir = matches!(io_mode, LuaIoMode::ScopedDir(_));
        let eng = LuaEngine::new(LuaConfig {
            enable_jit: false,
            io_mode,
            ..LuaConfig::default()
        })
        .expect("io engine");
        for (idx, c) in bypasses.iter().enumerate() {
            let esc: String = c.src.bytes().map(|b| format!("\\{b:03}")).collect();
            let file_ok =
                !c.src.trim_start_matches('\u{feff}').starts_with('#') || c.src.contains('\n');
            let tail = if has_mod_dir {
                "..'\\0'..tostring(e4)"
            } else {
                ""
            };
            let script = if file_ok {
                format!(
                    "local p='{esc}'; local f,e1=load(p,'@m{idx}','t'); assert(f==nil)\n\
                     local fh=assert(io.open('m{idx}.lua','wb')); fh:write(p); fh:close()\n\
                     local lf,e2=loadfile('m{idx}.lua'); assert(lf==nil)\n\
                     local od,e3=pcall(dofile,'m{idx}.lua'); assert(not od)\n\
                     local oq,e4=pcall(require,'m{idx}'); assert(not oq)\n\
                     return tostring(e1)..'\\0'..tostring(e2)..'\\0'..tostring(e3){tail}"
                )
            } else {
                format!(
                    "local f,e1=load('{esc}','@m{idx}','t'); assert(f==nil); return tostring(e1)"
                )
            };
            let errs: String = eng.eval_as(&script).expect("dyn check");
            for part in errs.split('\0') {
                assert_forbidden_msg(part, c.ns, &c.src);
            }
        }
    }
    fs::remove_dir_all(&dir).expect("cleanup");
}
