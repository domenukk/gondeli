// SPDX-License-Identifier: MIT OR Apache-2.0
//! Integration tests for `--lua-script` / `--lua-fuel` CLI wiring, sandbox/symlink gates,
//! and `gndli_agent::lua_bridge` execution with zero `RWX` mappings.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_cli::args::{CliCommand, parse_args};
use gndli_cli::error::{EXIT_RUNTIME, EXIT_USAGE};
use gndli_cli::obs::DEFAULT_LUA_FUEL;
use gndli_cli::run_with_io;
use serde_json::Value;

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "gndli_lua_cli_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn lua_cli_flags_parse_and_validate() {
    assert_eq!(DEFAULT_LUA_FUEL, 1_000_000);

    match parse_args(["emu", "prog.elf", "--lua-script", "hook.lua"]).expect("parse emu default") {
        CliCommand::Emu(e) => {
            assert_eq!(e.obs.lua_script, Some(PathBuf::from("hook.lua")));
            assert_eq!(e.obs.lua_fuel, None);
            assert_eq!(e.obs.effective_lua_fuel(), DEFAULT_LUA_FUEL);
        }
        other => panic!("expected Emu, got {other:?}"),
    }

    match parse_args([
        "emu",
        "prog.elf",
        "--lua-script=hook.lua",
        "--lua-fuel",
        "250000",
    ])
    .expect("parse emu fuel")
    {
        CliCommand::Emu(e) => {
            assert_eq!(e.obs.lua_script, Some(PathBuf::from("hook.lua")));
            assert_eq!(e.obs.lua_fuel, Some(250_000));
            assert_eq!(e.obs.effective_lua_fuel(), 250_000);
        }
        other => panic!("expected Emu, got {other:?}"),
    }

    match parse_args([
        "sys",
        "riscv64_virt",
        "--lua-script",
        "periph.lua",
        "--lua-fuel=42",
    ])
    .expect("parse sys")
    {
        CliCommand::Sys(s) => {
            assert_eq!(s.obs.lua_script, Some(PathBuf::from("periph.lua")));
            assert_eq!(s.obs.lua_fuel, Some(42));
            assert_eq!(s.obs.effective_lua_fuel(), 42);
        }
        other => panic!("expected Sys, got {other:?}"),
    }

    for bad in [
        vec!["emu", "prog.elf", "--lua-fuel", "0"],
        vec!["emu", "prog.elf", "--lua-fuel=not-a-num"],
        vec!["emu", "prog.elf", "--lua-fuel"],
        vec!["emu", "prog.elf", "--lua-script"],
        vec!["emu", "prog.elf", "--lua-script="],
        vec!["sys", "riscv64_virt", "--lua-fuel", "0"],
        vec!["sys", "riscv64_virt", "--lua-script", "   "],
        vec!["emu", "prog.elf", "--lua-fuel", "100"],
        vec!["sys", "riscv64_virt", "--lua-fuel", "100"],
    ] {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with_io(bad.iter().copied(), &mut out, &mut err);
        assert_eq!(code, EXIT_USAGE, "expected usage error for {bad:?}");
    }
}

#[test]
fn lua_cli_secure_mode_policy() {
    let dir = temp_dir("secure");
    let script = dir.join("ok.lua");
    fs::write(&script, "local x = 1\n").expect("write script");
    let script_str = script.to_string_lossy().into_owned();
    let dir_str = dir.to_string_lossy().into_owned();

    // `--lua-dir` host disk access is always rejected under `--secure`.
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_io(
        [
            "emu",
            "missing.elf",
            "--secure",
            "--lua-script",
            &script_str,
            "--lua-dir",
            &dir_str,
        ],
        &mut out,
        &mut err,
    );
    assert_eq!(code, EXIT_RUNTIME);
    let err_txt = String::from_utf8(err).expect("utf8 stderr");
    assert!(err_txt.contains("sandbox violation") && err_txt.contains("--lua-dir"));

    // `--lua-script` alone under `--secure`: allowed on non-JIT `lua`, rejected on `lua-jit`.
    let mut out2 = Vec::new();
    let mut err2 = Vec::new();
    let code2 = run_with_io(
        [
            "emu",
            "missing.elf",
            "--secure",
            "--lua-script",
            &script_str,
            "--json",
        ],
        &mut out2,
        &mut err2,
    );
    assert_eq!(code2, EXIT_RUNTIME);
    let env: Value = serde_json::from_slice(&err2).expect("json error envelope");
    assert_eq!(env["ok"], false);
    let msg = env["error"].as_str().expect("error string");
    #[cfg(feature = "lua-jit")]
    assert!(msg.contains("sandbox violation") && msg.contains("--features lua"));
    #[cfg(all(feature = "lua", not(feature = "lua-jit")))]
    assert!(!msg.contains("sandbox violation"), "unexpected: {msg}");
    #[cfg(not(feature = "lua"))]
    assert!(msg.contains("--features lua"), "unexpected: {msg}");

    fs::remove_dir_all(&dir).expect("cleanup");
}

#[cfg(not(feature = "lua"))]
#[test]
fn lua_cli_rejected_when_feature_disabled() {
    let dir = temp_dir("disabled");
    let script = dir.join("ok.lua");
    fs::write(&script, "local x = 1\n").expect("write script");
    let script_str = script.to_string_lossy().into_owned();

    for argv in [
        vec!["emu", "missing.elf", "--lua-script", &script_str],
        vec!["sys", "riscv64_virt", "--lua-script", &script_str],
    ] {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with_io(argv.iter().copied(), &mut out, &mut err);
        assert_eq!(code, EXIT_RUNTIME, "argv={argv:?}");
        let err_txt = String::from_utf8(err).expect("utf8 stderr");
        assert!(
            err_txt.contains("--features lua"),
            "argv={argv:?} stderr={err_txt}"
        );
    }

    fs::remove_dir_all(&dir).expect("cleanup");
}

#[cfg(feature = "lua")]
mod lua_enabled {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use gndli_agent::gndli_emu::{Emulator, EmulatorConfig, PagePerm};
    use gndli_agent::gndli_jit::{INTERCEPT_CALLOTHER, JitConfig, JitEngine, check_no_rwx};
    use gndli_agent::gndli_sleigh::{
        ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
        SleighError, SpaceDef, UserOpId,
    };
    use gndli_agent::gndli_system::{AccessKind, BusTxn, ChipId, Peripheral, SecurityState};
    #[cfg(not(feature = "lua-jit"))]
    use gndli_agent::lua_bridge::ExecutionMode;
    use gndli_agent::lua_bridge::{
        HookRunOutcome, LoadedLuaScript, LuaConfig, LuaEngine, LuaHookRegistry, LuaUserOpHandler,
        MAX_LUA_SCRIPT_BYTES, apply_lua_transform_chain, check_lua_sandbox,
        configure_jit_for_lua_userops, load_lua_peripheral_file, load_lua_transform_file,
        lua_config_with_fuel, new_lua_engine, read_lua_script_file,
    };
    use gndli_agent::{EmuRunRequest, ProjectSession, SandboxMode, SysBootRequest};
    use gndli_cli::error::{EXIT_OK, EXIT_RUNTIME};
    use gndli_cli::run_with_io;
    use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
    use serde_json::Value;

    use super::temp_dir;

    const CONST_SP: AddressSpaceId = AddressSpaceId(0);
    const RAM_SP: AddressSpaceId = AddressSpaceId(1);
    const REG_SP: AddressSpaceId = AddressSpaceId(2);
    const CODE_BASE: u64 = 0x1000;
    const MMIO_BASE: u64 = 0x6100_0000;

    struct TinyIsa {
        info: IsaInfo,
    }

    impl TinyIsa {
        fn new() -> Self {
            let info = IsaInfo {
                language_id: "tiny-lua-cli:LE:64:default".to_string(),
                arch: ArchId::Custom(0x4c55_4132),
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
                ],
                default_space: RAM_SP,
                const_space: CONST_SP,
                register_space: REG_SP,
                unique_space: REG_SP,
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
                            name: "PC".to_string(),
                            offset: 64,
                            size: 8,
                        },
                    ],
                ),
                context_fields: Vec::new(),
                user_ops: vec!["add_magic".to_string()],
                program_counter: Some("PC".to_string()),
                stack_pointer: None,
                default_context: ContextState::ZERO,
                noflow_mask: ContextState::ZERO,
                max_inst_len: 1,
                unique_base: 0,
                unique_mask: 0,
            };
            Self { info }
        }
    }

    impl Decoder for TinyIsa {
        fn decode(
            &self,
            addr: Address,
            bytes: &[u8],
            ctx: ContextState,
        ) -> Result<DecodedInst, SleighError> {
            let Some(&op) = bytes.first() else {
                return Err(SleighError::NoMatch { addr, available: 0 });
            };
            let r0 = Varnode {
                space: REG_SP,
                offset: 0,
                size: 8,
            };
            let r1 = Varnode {
                space: REG_SP,
                offset: 8,
                size: 8,
            };
            let uid0 = Varnode {
                space: CONST_SP,
                offset: 0,
                size: 4,
            };
            struct TinyDecoded {
                mnemonic: &'static str,
                ops: Vec<PcodeInst>,
            }
            let spec = match op {
                0x00 => TinyDecoded {
                    mnemonic: "nop",
                    ops: Vec::new(),
                },
                0x01 => TinyDecoded {
                    mnemonic: "add_magic",
                    ops: vec![PcodeInst {
                        op: PcodeOp::CallOther,
                        output: Some(r0),
                        inputs: vec![uid0, r1],
                        target_space: None,
                        user_op: Some(UserOpId(0)),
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

        fn isa_info(&self) -> &IsaInfo {
            &self.info
        }

        fn spec_digest(&self) -> [u8; 32] {
            [0x7b; 32]
        }
    }

    fn minimal_x86_64_elf(code: &[u8]) -> Vec<u8> {
        let ehdr = 64usize;
        let phdr = 56usize;
        let total = ehdr + phdr + code.len();
        let mut buf = vec![0u8; total];
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2;
        buf[5] = 1;
        buf[6] = 1;
        buf[16..18].copy_from_slice(&2u16.to_le_bytes());
        buf[18..20].copy_from_slice(&62u16.to_le_bytes());
        buf[20..24].copy_from_slice(&1u32.to_le_bytes());
        let base = 0x0040_0000u64;
        let entry = base + (ehdr + phdr) as u64;
        buf[24..32].copy_from_slice(&entry.to_le_bytes());
        buf[32..40].copy_from_slice(&(ehdr as u64).to_le_bytes());
        buf[52..54].copy_from_slice(&(ehdr as u16).to_le_bytes());
        buf[54..56].copy_from_slice(&(phdr as u16).to_le_bytes());
        buf[56..58].copy_from_slice(&1u16.to_le_bytes());
        buf[ehdr..ehdr + 4].copy_from_slice(&1u32.to_le_bytes());
        buf[ehdr + 4..ehdr + 8].copy_from_slice(&5u32.to_le_bytes());
        buf[ehdr + 16..ehdr + 24].copy_from_slice(&base.to_le_bytes());
        buf[ehdr + 24..ehdr + 32].copy_from_slice(&base.to_le_bytes());
        buf[ehdr + 32..ehdr + 40].copy_from_slice(&(total as u64).to_le_bytes());
        buf[ehdr + 40..ehdr + 48].copy_from_slice(&(total as u64).to_le_bytes());
        buf[ehdr + 48..ehdr + 56].copy_from_slice(&0x1000u64.to_le_bytes());
        buf[ehdr + phdr..].copy_from_slice(code);
        buf
    }

    fn locate_sleigh_dir() -> Option<String> {
        for key in ["GONDELI_GHIDRA_SLA_DIR", "GONDELI_SLEIGH_DIR"] {
            if let Ok(val) = std::env::var(key)
                && !val.trim().is_empty()
                && PathBuf::from(&val).is_dir()
            {
                return Some(val);
            }
        }
        None
    }

    #[test]
    fn lua_bridge_rejects_untrusted_secure_symlinks_and_bad_scripts() {
        #[cfg(not(feature = "lua-jit"))]
        {
            check_lua_sandbox(SandboxMode::Secure, false)
                .expect("non-JIT interpreter allowed in Secure");
            check_lua_sandbox(SandboxMode::Secure, true).expect("trusted secure allowed");
        }
        #[cfg(feature = "lua-jit")]
        {
            let sec_err = check_lua_sandbox(SandboxMode::Secure, false).unwrap_err();
            assert_eq!(sec_err.code(), "sandbox_violation");
            let sec_trusted_err = check_lua_sandbox(SandboxMode::Secure, true).unwrap_err();
            assert_eq!(sec_trusted_err.code(), "sandbox_violation");
        }

        assert!(lua_config_with_fuel(0).is_err());

        let dir = temp_dir("guards");
        let real = dir.join("real.lua");
        fs::write(&real, "return 1\n").expect("write real");
        let periph_ok = dir.join("periph_ok.lua");
        fs::write(
            &periph_ok,
            "function on_read() return 0 end\nfunction on_write() end\n",
        )
        .expect("write periph_ok");
        let xform_ok = dir.join("xform_ok.lua");
        fs::write(&xform_ok, "function transform(b) return b end\n").expect("write xform_ok");

        #[cfg(not(feature = "lua-jit"))]
        {
            let trusted_engine =
                new_lua_engine(LuaConfig::default(), SandboxMode::Secure, true).expect("engine");
            assert!(!trusted_engine.config().enable_jit);
            assert_eq!(
                trusted_engine.execution_mode().expect("mode"),
                ExecutionMode::Interpreter
            );
            let _p = load_lua_peripheral_file(
                &periph_ok,
                "sec-p",
                MMIO_BASE,
                0x1000,
                LuaConfig::default(),
                SandboxMode::Secure,
                true,
            )
            .expect("trusted secure interpreter peripheral");
            let _t = load_lua_transform_file(
                &xform_ok,
                256,
                LuaConfig::default(),
                SandboxMode::Secure,
                true,
            )
            .expect("trusted secure interpreter transform");
        }
        #[cfg(feature = "lua-jit")]
        {
            let eng_err =
                new_lua_engine(LuaConfig::default(), SandboxMode::Secure, true).unwrap_err();
            assert_eq!(eng_err.code(), "sandbox_violation", "{eng_err}");
            let p_err = load_lua_peripheral_file(
                &periph_ok,
                "sec-p",
                MMIO_BASE,
                0x1000,
                LuaConfig::default(),
                SandboxMode::Secure,
                true,
            )
            .unwrap_err();
            assert_eq!(p_err.code(), "sandbox_violation", "{p_err}");
            let t_err = load_lua_transform_file(
                &xform_ok,
                256,
                LuaConfig::default(),
                SandboxMode::Secure,
                true,
            )
            .unwrap_err();
            assert_eq!(t_err.code(), "sandbox_violation", "{t_err}");
            let s_err = LoadedLuaScript::from_source(
                None,
                "for i = 1, 10 do end\n".to_string(),
                10_000,
                SandboxMode::Secure,
                true,
            )
            .err()
            .expect("lua-jit rejected under Secure");
            assert_eq!(s_err.code(), "sandbox_violation", "{s_err}");

            // Standard-constructed trusted script is also rejected when run on a Secure session.
            let std_trusted = LoadedLuaScript::from_source(
                None,
                "local k = 1\n".to_string(),
                10_000,
                SandboxMode::Standard,
                true,
            )
            .expect("standard load");
            let sec_sess = ProjectSession::with_paths(None, None);
            sec_sess
                .set_sandbox_mode(SandboxMode::Secure)
                .expect("set secure");
            assert_eq!(
                sec_sess
                    .emu_run_with_lua(EmuRunRequest::default(), &std_trusted)
                    .unwrap_err()
                    .code(),
                "sandbox_violation"
            );
            assert_eq!(
                sec_sess
                    .sys_boot_with_lua(SysBootRequest::default(), &std_trusted)
                    .unwrap_err()
                    .code(),
                "sandbox_violation"
            );
        }

        #[cfg(not(feature = "lua-jit"))]
        {
            let sec_read = read_lua_script_file(&real, SandboxMode::Secure, false)
                .expect("non-JIT secure read allowed for regular non-symlink file");
            assert_eq!(sec_read, "return 1\n");
        }
        #[cfg(feature = "lua-jit")]
        {
            let sec_read = read_lua_script_file(&real, SandboxMode::Secure, false).unwrap_err();
            assert_eq!(sec_read.code(), "sandbox_violation");
        }

        #[cfg(unix)]
        {
            let link = dir.join("link.lua");
            std::os::unix::fs::symlink(&real, &link).expect("symlink");
            let err = read_lua_script_file(&link, SandboxMode::Standard, false).unwrap_err();
            let err_msg = err.to_string();
            assert!(
                err_msg.contains("symlink") && !err_msg.contains("--secure"),
                "{err_msg}"
            );
            let sec_link_err = read_lua_script_file(&link, SandboxMode::Secure, true).unwrap_err();
            assert_eq!(sec_link_err.code(), "sandbox_violation", "{sec_link_err}");

            let link_str = link.to_string_lossy().into_owned();
            let mut out = Vec::new();
            let mut stderr = Vec::new();
            let code = run_with_io(
                ["emu", "missing.elf", "--lua-script", &link_str],
                &mut out,
                &mut stderr,
            );
            assert_eq!(code, EXIT_RUNTIME);
            let txt = String::from_utf8(stderr).expect("utf8");
            assert!(txt.contains("symlink"), "{txt}");
        }

        let dir_err = read_lua_script_file(&dir, SandboxMode::Standard, false).unwrap_err();
        let dir_msg = dir_err.to_string();
        assert!(
            dir_msg.contains("non-regular") && !dir_msg.contains("--secure"),
            "{dir_msg}"
        );

        let empty = dir.join("empty.lua");
        fs::write(&empty, "   \n").expect("write empty");
        assert!(read_lua_script_file(&empty, SandboxMode::Standard, false).is_err());

        let nul = dir.join("nul.lua");
        fs::write(&nul, b"local a = 1\0").expect("write nul");
        assert!(read_lua_script_file(&nul, SandboxMode::Standard, false).is_err());

        let bad_utf8 = dir.join("bad.lua");
        fs::write(&bad_utf8, [0xff, 0xfe, 0xfd]).expect("write bad utf8");
        assert!(read_lua_script_file(&bad_utf8, SandboxMode::Standard, false).is_err());

        let big = dir.join("big.lua");
        fs::write(&big, vec![b' '; MAX_LUA_SCRIPT_BYTES + 1]).expect("write big");
        let big_err = read_lua_script_file(&big, SandboxMode::Standard, false).unwrap_err();
        assert!(big_err.to_string().contains("exceeds maximum"), "{big_err}");

        let half = LoadedLuaScript::from_source(
            None,
            "function on_read(off, sz) return 0 end\n".to_string(),
            10_000,
            SandboxMode::Standard,
            false,
        );
        assert!(half.is_err());

        for mixed_src in [
            "gndli.on_userop('x', function() return 1 end)\nfunction on_read() return 0 end\nfunction on_write() end\n",
            "function on_block() end\nfunction on_read() return 0 end\nfunction on_write() end\n",
            "function on_insn() end\nfunction on_read() return 0 end\nfunction on_write() end\n",
            "function on_edge() end\nfunction on_read() return 0 end\nfunction on_write() end\n",
            "function on_syscall() end\nfunction on_read() return 0 end\nfunction on_write() end\n",
        ] {
            let mixed = LoadedLuaScript::from_source(
                None,
                mixed_src.to_string(),
                10_000,
                SandboxMode::Standard,
                false,
            );
            assert!(
                mixed.is_err(),
                "expected mixed peripheral rejection for: {mixed_src}"
            );
        }

        let real_str = real.to_string_lossy().into_owned();
        let mut out = Vec::new();
        let mut stderr = Vec::new();
        let code = run_with_io(
            [
                "emu",
                "missing.elf",
                "--gdb",
                "127.0.0.1:0",
                "--lua-script",
                &real_str,
            ],
            &mut out,
            &mut stderr,
        );
        assert_eq!(code, EXIT_RUNTIME);
        assert!(
            String::from_utf8(stderr).expect("utf8").contains("--gdb"),
            "expected --gdb rejection"
        );

        let late = LoadedLuaScript::from_source(
            None,
            "function try_late() gndli.on_userop('late', function() return 0 end) end\n"
                .to_string(),
            10_000,
            SandboxMode::Standard,
            false,
        )
        .expect("load late script");
        assert!(late.engine().call("try_late", ()).is_err());

        fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn lua_bridge_executes_userop_hook_peripheral_transform_with_zero_rwx() {
        let dir = temp_dir("bridge");
        let cfg = LuaConfig::default();

        // 1. Engine + UserOp + HookRegistry on synthetic ISA.
        let engine = Arc::new(LuaEngine::new(cfg.clone()).expect("engine"));
        let mut uops = LuaUserOpHandler::with_engine(Arc::clone(&engine)).expect("uops");
        uops.register(
            "add_magic",
            "return function(emu) return emu.arg(1) + 7 end",
        )
        .expect("register userop");

        let mut hooks = LuaHookRegistry::with_engine(Arc::clone(&engine)).expect("hooks");
        hooks
            .add_code_hook(
                CODE_BASE,
                "return function(emu, addr) emu.reg_write('R1', 35) return 'continue' end",
            )
            .expect("add code hook");
        let stop_id = hooks
            .add_code_hook(
                CODE_BASE + 2,
                "return function(emu, addr) print('r0=' .. tostring(emu.reg_read('R0'))) return 'stop' end",
            )
            .expect("add stop hook");

        let dec: Arc<dyn Decoder> = Arc::new(TinyIsa::new());
        let mut emu = Emulator::new(dec, EmulatorConfig::default());
        emu.mmu_mut()
            .map_range(
                Address::new(RAM_SP, CODE_BASE),
                0x1000,
                PagePerm::RX | PagePerm::INIT,
            )
            .expect("map code");
        emu.mmu_mut()
            .write_bytes_raw(Address::new(RAM_SP, CODE_BASE), &[0x01, 0x00, 0x00], true)
            .expect("write code");
        emu.set_pc(Address::new(RAM_SP, CODE_BASE));
        emu.set_user_op_handler(Box::new(uops));

        let outcome = hooks.run(&mut emu, 16).expect("run hooks");
        assert_eq!(
            outcome,
            HookRunOutcome::StoppedByHook {
                hook: stop_id,
                addr: Address::new(RAM_SP, CODE_BASE + 2),
            }
        );
        assert_eq!(emu.get_reg("R0").expect("R0"), 42);
        assert_eq!(engine.take_output().expect("out").trim(), "r0=42");

        // 2. JIT intercept helper sets INTERCEPT_CALLOTHER and bumps epoch.
        let mut jit = JitEngine::new(JitConfig::default()).expect("jit");
        let ep1 = configure_jit_for_lua_userops(&mut jit);
        assert_ne!(jit.intercept_mask() & INTERCEPT_CALLOTHER, 0);
        let ep2 = configure_jit_for_lua_userops(&mut jit);
        assert!(ep2 > ep1);

        // 3. Peripheral loaded from non-symlink file with IRQ and snapshot/restore.
        let periph_file = dir.join("dev.lua");
        fs::write(
            &periph_file,
            "local v = 0\n\
             function on_read(off, sz) return v + off end\n\
             function on_write(off, sz, val) v = val; raise_irq(9) end\n\
             function on_snapshot() return tostring(v) end\n\
             function on_restore(s) v = tonumber(s) end\n",
        )
        .expect("write periph");
        let last_irq = Arc::new(AtomicU32::new(0));
        let irq_sink = Arc::clone(&last_irq);
        let mut periph = load_lua_peripheral_file(
            &periph_file,
            "demo",
            MMIO_BASE,
            0x1000,
            cfg.clone(),
            SandboxMode::Standard,
            false,
        )
        .expect("load periph")
        .with_irq_callback(move |irq| irq_sink.store(irq, Ordering::Relaxed))
        .expect("irq cb");

        let wr = BusTxn::cpu(
            ChipId(0),
            MMIO_BASE,
            4,
            AccessKind::Write,
            SecurityState::NonSecure,
            1,
        );
        let rd = BusTxn::cpu(
            ChipId(0),
            MMIO_BASE + 4,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            2,
        );
        periph
            .write(0, &wr, &0x1234_0000u32.to_le_bytes())
            .expect("mmio write");
        assert_eq!(last_irq.load(Ordering::Relaxed), 9);
        let snap = periph.snapshot().expect("snapshot");
        periph.write(0, &wr, &0u32.to_le_bytes()).expect("zero");
        periph.restore(&snap).expect("restore");
        let mut buf = [0u8; 4];
        periph.read(4, &rd, &mut buf).expect("mmio read");
        assert_eq!(u32::from_le_bytes(buf), 0x1234_0004);

        // 4. Payload transform loaded from file and applied via chain.
        let xform_file = dir.join("xor.lua");
        fs::write(
            &xform_file,
            "function transform(b)\n\
               local t = {}\n\
               for i = 1, #b do t[i] = string.char(string.byte(b, i) ~ 0x5a) end\n\
               return table.concat(t)\n\
             end\n",
        )
        .expect("write xform");
        let xform = load_lua_transform_file(&xform_file, 1024, cfg, SandboxMode::Standard, false)
            .expect("load xform");
        let enc = apply_lua_transform_chain(b"gondeli", &[xform]).expect("apply");
        let expected: Vec<u8> = b"gondeli".iter().map(|b| b ^ 0x5a).collect();
        assert_eq!(enc, expected);

        assert!(check_no_rwx().is_empty(), "detected host RWX mapping");
        fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn lua_cli_executes_real_emu_and_sys_scripts_with_zero_rwx() {
        let Some(sla_dir) = locate_sleigh_dir() else {
            return;
        };
        let dir = temp_dir("e2e");

        // x86_64 ELF: nop; nop; nop; nop
        let elf_path = dir.join("nops.elf");
        fs::write(&elf_path, minimal_x86_64_elf(&[0x90, 0x90, 0x90, 0x90])).expect("write elf");

        let hook_path = dir.join("hook.lua");
        let entry = 0x0040_0000u64 + 120;
        fs::write(
            &hook_path,
            format!(
                "gndli.on_userop('nop_custom', function(emu) return 0 end)\n\
                 gndli.hook_addr({entry}, function(emu, addr)\n\
                   emu.reg_write('RAX', 0x1337)\n\
                   print('hit_entry')\n\
                   return 'continue'\n\
                 end)\n\
                 gndli.hook_addr({stop}, function(emu, addr)\n\
                   print('hit_stop')\n\
                   return 'stop'\n\
                 end)\n",
                stop = entry + 2,
            ),
        )
        .expect("write hook");

        let elf_str = elf_path.to_string_lossy().into_owned();
        let hook_str = hook_path.to_string_lossy().into_owned();
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with_io(
            [
                "emu",
                &elf_str,
                "--sleigh-dir",
                &sla_dir,
                "--max-insns",
                "8",
                "--lua-script",
                &hook_str,
                "--lua-fuel",
                "500000",
                "--json",
            ],
            &mut out,
            &mut err,
        );
        let out_txt = String::from_utf8(out).expect("utf8 stdout");
        let err_txt = String::from_utf8(err).expect("utf8 stderr");
        assert_eq!(code, EXIT_OK, "stdout={out_txt} stderr={err_txt}");
        let emu_json: Value = serde_json::from_str(&out_txt).expect("parse emu json");
        assert_eq!(emu_json["regs"]["RAX"], "0x1337", "{emu_json}");
        assert_eq!(
            emu_json["lua"]["userops"],
            serde_json::json!(["nop_custom"])
        );
        assert_eq!(emu_json["lua"]["hooks"], 2);
        assert!(
            emu_json["lua"]["output"]
                .as_str()
                .expect("lua output")
                .contains("hit_entry\nhit_stop"),
            "{emu_json}"
        );
        assert!(emu_json["lua"]["stopped_by_hook"].is_object(), "{emu_json}");

        // Peripheral script rejected on `emu`, accepted on `sys`.
        let periph_path = dir.join("mmio.lua");
        fs::write(
            &periph_path,
            "periph_name = 'smoke-lua-dev'\n\
             periph_base = 0x61000000\n\
             periph_size = 0x1000\n\
             local reg = 0x55aa\n\
             function on_read(off, sz) return reg end\n\
             function on_write(off, sz, val) reg = val; print('wr=' .. tostring(val)) end\n",
        )
        .expect("write periph");
        let periph_str = periph_path.to_string_lossy().into_owned();

        let mut out = Vec::new();
        let mut err = Vec::new();
        let bad_emu = run_with_io(
            [
                "emu",
                &elf_str,
                "--sleigh-dir",
                &sla_dir,
                "--lua-script",
                &periph_str,
            ],
            &mut out,
            &mut err,
        );
        assert_eq!(bad_emu, EXIT_RUNTIME);

        // Hook script rejected on `sys`.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let bad_sys = run_with_io(
            [
                "sys",
                "riscv64_virt",
                "--sleigh-dir",
                &sla_dir,
                "--lua-script",
                &hook_str,
            ],
            &mut out,
            &mut err,
        );
        assert_eq!(bad_sys, EXIT_RUNTIME);

        // RV64 image: lui t0, 0x61000; addi t1, x0, 99; sw t1, 0(t0); j 0
        let rv_code: [u32; 4] = [
            0x6100_02b7, // lui t0, 0x61000
            0x0630_0313, // addi t1, x0, 99
            0x0062_a023, // sw t1, 0(t0)
            0x0000_006f, // j .
        ];
        let mut rv_bytes = Vec::with_capacity(16);
        for word in rv_code {
            rv_bytes.extend_from_slice(&word.to_le_bytes());
        }
        let img_path = dir.join("rv_mmio.bin");
        fs::write(&img_path, &rv_bytes).expect("write rv img");
        let img_str = img_path.to_string_lossy().into_owned();

        let mut out = Vec::new();
        let mut err = Vec::new();
        let sys_code = run_with_io(
            [
                "sys",
                "riscv64_virt",
                "--sleigh-dir",
                &sla_dir,
                "--image",
                &img_str,
                "--quanta",
                "1",
                "--lua-script",
                &periph_str,
                "--json",
            ],
            &mut out,
            &mut err,
        );
        let out_txt = String::from_utf8(out).expect("utf8 stdout");
        let err_txt = String::from_utf8(err).expect("utf8 stderr");
        assert_eq!(sys_code, EXIT_OK, "stdout={out_txt} stderr={err_txt}");
        let sys_json: Value = serde_json::from_str(&out_txt).expect("parse sys json");
        assert_eq!(
            sys_json["lua"]["peripheral"], "smoke-lua-dev@0x61000000",
            "{sys_json}"
        );
        assert!(
            sys_json["lua"]["output"]
                .as_str()
                .expect("lua output")
                .contains("wr=99"),
            "{sys_json}"
        );
        assert!(
            sys_json["lua"]["telemetry"]["calls"].as_u64().unwrap_or(0) >= 2,
            "{sys_json}"
        );

        // MAJOR-2: `sys --jit` with `on_insn` drops to Tier-0 so `on_insn` is not bypassed.
        let insn_path = dir.join("insn.lua");
        fs::write(
            &insn_path,
            "local seen = 0\n\
             function on_insn(addr, mnem, len, ic)\n\
               seen = seen + 1\n\
               if seen == 1 then print('sys_insn=' .. mnem) end\n\
             end\n",
        )
        .expect("write insn");
        let insn_str = insn_path.to_string_lossy().into_owned();
        let mut out = Vec::new();
        let mut err = Vec::new();
        let sys_jit_code = run_with_io(
            [
                "sys",
                "riscv64_virt",
                "--sleigh-dir",
                &sla_dir,
                "--image",
                &img_str,
                "--quanta",
                "1",
                "--jit",
                "--lua-script",
                &insn_str,
                "--json",
            ],
            &mut out,
            &mut err,
        );
        let out_txt = String::from_utf8(out).expect("utf8 stdout");
        let err_txt = String::from_utf8(err).expect("utf8 stderr");
        assert_eq!(sys_jit_code, EXIT_OK, "stdout={out_txt} stderr={err_txt}");
        let sys_jit_json: Value = serde_json::from_str(&out_txt).expect("parse sys jit json");
        assert_eq!(sys_jit_json["jit_used"], false, "{sys_jit_json}");
        assert!(
            sys_jit_json["lua"]["output"]
                .as_str()
                .expect("lua output")
                .contains("sys_insn="),
            "{sys_jit_json}"
        );

        // MINOR-3: `emu_run_with_lua` detaches Lua handlers so a follow-up `reset = false` run is clean.
        let trace_script = LoadedLuaScript::from_source(
            None,
            "hits = 0\nfunction on_insn() hits = hits + 1 end\n".to_string(),
            100_000,
            SandboxMode::Standard,
            false,
        )
        .expect("load trace script");
        let sess = ProjectSession::with_paths(Some(PathBuf::from(&sla_dir)), None);
        let _r1 = sess
            .emu_run_with_lua(
                EmuRunRequest {
                    raw_bytes: Some(vec![0x90, 0x90, 0x90, 0x90]),
                    arch: Some(ArchId::X86_64),
                    max_insns: 2,
                    reset: true,
                    ..EmuRunRequest::default()
                },
                &trace_script,
            )
            .expect("first emu_run_with_lua");
        let hits_after_first = trace_script
            .engine()
            .get_global::<i64>("hits")
            .expect("hits");
        assert_eq!(hits_after_first, 2);
        let r2 = sess
            .emu_run(EmuRunRequest {
                arch: Some(ArchId::X86_64),
                max_insns: 2,
                reset: false,
                ..EmuRunRequest::default()
            })
            .expect("follow-up emu_run");
        assert_eq!(r2.icount, 4);
        let hits_after_second = trace_script
            .engine()
            .get_global::<i64>("hits")
            .expect("hits");
        assert_eq!(hits_after_second, 2);

        // Session-level defense-in-depth: Secure session rejects `lua-jit` and `ScopedDir`,
        // while allowing non-JIT interpreter `Sandboxed` scripts.
        let loaded = LoadedLuaScript::from_source(
            None,
            "local k = 1\n".to_string(),
            1000,
            SandboxMode::Standard,
            false,
        )
        .expect("load");
        let sec_sess = ProjectSession::with_paths(Some(PathBuf::from(&sla_dir)), None);
        sec_sess
            .set_sandbox_mode(SandboxMode::Secure)
            .expect("set secure");
        #[cfg(feature = "lua-jit")]
        {
            assert_eq!(
                sec_sess
                    .emu_run_with_lua(EmuRunRequest::default(), &loaded)
                    .unwrap_err()
                    .code(),
                "sandbox_violation"
            );
            assert_eq!(
                sec_sess
                    .sys_boot_with_lua(SysBootRequest::default(), &loaded)
                    .unwrap_err()
                    .code(),
                "sandbox_violation"
            );
        }
        #[cfg(not(feature = "lua-jit"))]
        {
            let scoped = LoadedLuaScript::from_source_with_io(
                None,
                "local k = 1\n".to_string(),
                1000,
                gndli_agent::lua_bridge::LuaIoMode::ScopedDir(dir.clone()),
                SandboxMode::Standard,
                false,
            )
            .expect("standard scoped load");
            assert_eq!(
                sec_sess
                    .emu_run_with_lua(EmuRunRequest::default(), &scoped)
                    .unwrap_err()
                    .code(),
                "sandbox_violation"
            );
            assert_eq!(
                sec_sess
                    .sys_boot_with_lua(SysBootRequest::default(), &scoped)
                    .unwrap_err()
                    .code(),
                "sandbox_violation"
            );
            let _ok_sys = sec_sess
                .sys_boot_with_lua(
                    SysBootRequest {
                        board: "riscv64_virt".to_string(),
                        quanta: 1,
                        ..SysBootRequest::default()
                    },
                    &loaded,
                )
                .expect("non-JIT sandboxed script allowed on Secure session");
        }

        assert!(check_no_rwx().is_empty(), "detected host RWX mapping");
        fs::remove_dir_all(&dir).expect("cleanup");
    }
}
