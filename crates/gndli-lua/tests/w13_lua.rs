// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-13 regression tests for `gndli-lua`: default no-JIT feature, embedded NUL rejection,
//! `userop.rs` `FlushIcache`/`pc_modified` on `Int`/`Bool` returns, 128-bit `reg_read_bytes` /
//! `reg_write_bytes` / `arg_bytes`, and `emu.call_arg` / `emu.return_from_hook`.

#![forbid(unsafe_code)]

use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{
    CpuState, EmuExit, Emulator, EmulatorConfig, FidelityTracker, PAGE_SIZE, PacKey, PagePerm,
    SoftMmu, UserOpContext, UserOpHandler, UserOpOutcome, Value, pacia,
};
use gndli_lua::{
    ExecutionMode, HookRunOutcome, LuaConfig, LuaEngine, LuaError, LuaHookRegistry,
    LuaUserOpHandler,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);

const CODE_BASE: u64 = 0x1000;
const DATA_BASE: u64 = 0x4000;

fn make_isa(arch: ArchId, regs: &[(&str, u32)], user_ops: &[&str]) -> IsaInfo {
    let mut defs = Vec::new();
    let mut off = 0u64;
    for &(name, size) in regs {
        defs.push(RegisterDef {
            name: name.to_string(),
            offset: off,
            size,
        });
        off += u64::from(size);
    }
    IsaInfo {
        language_id: format!("w13-lua:{arch:?}:LE:64"),
        arch,
        endian: Endianness::Little,
        addr_bits: 64,
        spaces: vec![
            SpaceDef {
                id: CONST_SP,
                name: "const".into(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                big_endian: false,
                is_default: false,
            },
            SpaceDef {
                id: RAM_SP,
                name: "ram".into(),
                kind: AddressSpaceKind::Ram,
                addr_bytes: 8,
                wordsize: 1,
                big_endian: false,
                is_default: true,
            },
            SpaceDef {
                id: REG_SP,
                name: "register".into(),
                kind: AddressSpaceKind::Register,
                addr_bytes: 4,
                wordsize: 1,
                big_endian: false,
                is_default: false,
            },
            SpaceDef {
                id: UNIQ_SP,
                name: "unique".into(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                big_endian: false,
                is_default: false,
            },
        ],
        default_space: RAM_SP,
        const_space: CONST_SP,
        register_space: REG_SP,
        unique_space: UNIQ_SP,
        registers: RegisterMap::new(REG_SP, defs),
        context_fields: Vec::new(),
        user_ops: user_ops.iter().map(|s| (*s).to_string()).collect(),
        program_counter: regs.first().map(|&(n, _)| n.to_string()),
        stack_pointer: None,
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        max_inst_len: 4,
        unique_base: 0,
        unique_mask: 0,
    }
}

struct MiniLuaDecoder {
    info: IsaInfo,
    digest: [u8; 32],
}

impl Decoder for MiniLuaDecoder {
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
        let op = *bytes
            .first()
            .ok_or(SleighError::NoMatch { addr, available: 0 })?;
        let ops = match op {
            // 0x01: CallOther #0 writing 8-byte output into RAX (reg offset 8)
            0x01 => vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: Some(Varnode {
                    space: REG_SP,
                    offset: 8,
                    size: 8,
                }),
                inputs: vec![Varnode {
                    space: CONST_SP,
                    offset: 0,
                    size: 4,
                }],
                target_space: None,
                user_op: Some(UserOpId(0)),
            }],
            _ => Vec::new(),
        };
        Ok(DecodedInst {
            addr,
            len: 1,
            mnemonic: "OP".to_string(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

#[test]
fn default_feature_mode_and_embedded_nul_rejection() {
    let engine = LuaEngine::with_defaults().expect("engine");
    let mode = engine.execution_mode().expect("mode");
    #[cfg(not(feature = "jit"))]
    assert_eq!(mode, ExecutionMode::Interpreter);
    #[cfg(all(feature = "jit", not(target_family = "wasm")))]
    assert_eq!(mode, ExecutionMode::NativeJit);

    // Embedded NUL bytes must fail loudly across every source entry point.
    assert!(matches!(
        engine.exec("local x = 1\0return x"),
        Err(LuaError::InvalidConfig(_))
    ));
    assert!(matches!(
        engine.eval("return 1\0"),
        Err(LuaError::InvalidConfig(_))
    ));
    assert!(matches!(
        engine.load_module("nul_mod", "return 1\0"),
        Err(LuaError::InvalidConfig(_))
    ));
    let mut uops = LuaUserOpHandler::new(LuaConfig::default()).expect("uops");
    assert!(matches!(
        uops.register("bad", "return function(e) return 1 end\0"),
        Err(LuaError::InvalidConfig(_))
    ));
    let mut hooks = LuaHookRegistry::new(LuaConfig::default()).expect("hooks");
    assert!(matches!(
        hooks.add_code_hook(CODE_BASE, "return function(e)\0 end"),
        Err(LuaError::InvalidConfig(_))
    ));
}

#[test]
fn userop_preserves_flush_icache_and_pc_modified_on_int_and_bool_returns() {
    let isa = make_isa(
        ArchId::X86_64,
        &[("RIP", 8), ("RAX", 8), ("Q0", 16)],
        &["op_int_mem", "op_bool_mem", "op_bool_pc", "op_int_pc_out"],
    );
    let mut uops = LuaUserOpHandler::new(LuaConfig::default()).expect("uops");
    uops.register(
        "op_int_mem",
        "return function(e) e.mem_write(0x4000, 'AB'); return 7 end",
    )
    .expect("reg1");
    uops.register(
        "op_bool_mem",
        "return function(e) e.mem_write(0x4002, 'CD'); return true end",
    )
    .expect("reg2");
    uops.register(
        "op_bool_pc",
        "return function(e) e.set_pc(0x2222); return true end",
    )
    .expect("reg3");
    uops.register(
        "op_int_pc_out",
        "return function(e) e.set_pc(0x1005); return 99 end",
    )
    .expect("reg4");

    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    mmu.map_range(
        Address::new(RAM_SP, DATA_BASE),
        PAGE_SIZE as u64,
        PagePerm::RW | PagePerm::INIT,
    )
    .expect("map");
    let mut fid = FidelityTracker::default();
    let mut ctx = UserOpContext {
        cpu: &mut cpu,
        mmu: &mut mmu,
        isa: &isa,
        addr: Address::new(RAM_SP, CODE_BASE),
        next_addr: Address::new(RAM_SP, CODE_BASE + 1),
        syscalls: None,
        nondet: None,
        fidelity: &mut fid,
        arg_varnodes: &[],
    };

    assert_eq!(
        uops.handle(UserOpId(0), "op_int_mem", &[], None, &mut ctx)
            .expect("int mem"),
        UserOpOutcome::FlushIcache
    );
    assert_eq!(
        uops.handle(UserOpId(1), "op_bool_mem", &[], None, &mut ctx)
            .expect("bool mem"),
        UserOpOutcome::FlushIcache
    );
    assert_eq!(
        uops.handle(UserOpId(2), "op_bool_pc", &[], None, &mut ctx)
            .expect("bool pc"),
        UserOpOutcome::BranchTo(Address::new(RAM_SP, 0x2222))
    );

    // Live Emulator with `out_size = Some(8)` writes output AND honors `emu.set_pc`.
    let dec = Arc::new(MiniLuaDecoder {
        info: make_isa(
            ArchId::X86_64,
            &[("RIP", 8), ("RAX", 8)],
            &["op_int_pc_out"],
        ),
        digest: [0x33; 32],
    });
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, CODE_BASE),
            PAGE_SIZE as u64,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .write_bytes(
            Address::new(RAM_SP, CODE_BASE),
            &[0x01, 0x00, 0x00, 0x00, 0x00, 0x00],
        )
        .expect("code");
    emu.set_user_op_handler(Box::new(uops));
    emu.set_pc(Address::new(RAM_SP, CODE_BASE));
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("RAX").expect("rax"), 99);
    assert_eq!(emu.pc(), Address::new(RAM_SP, 0x1005));
}

#[test]
fn wide_128bit_reg_and_arg_bytes_preserve_upper_bits() {
    let isa = make_isa(ArchId::X86_64, &[("RIP", 8), ("XMM0", 16)], &["simd_copy"]);
    let mut uops = LuaUserOpHandler::new(LuaConfig::default()).expect("uops");
    uops.register(
        "simd_copy",
        r#"return function(e)
            local ab = e.arg_bytes(1)
            assert(#ab == 16, "expected 16-byte arg")
            e.reg_write_bytes("XMM0", ab)
            local rb = e.reg_read_bytes("XMM0")
            assert(rb == ab, "roundtrip mismatch")
            return string.byte(rb, 16)
        end"#,
    )
    .expect("reg");

    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    let mut fid = FidelityTracker::default();
    let arg_raw: [u8; 16] = [
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0xef,
    ];
    let wide = Value::from_le_bytes(&arg_raw).expect("val");
    let mut ctx = UserOpContext {
        cpu: &mut cpu,
        mmu: &mut mmu,
        isa: &isa,
        addr: Address::new(RAM_SP, CODE_BASE),
        next_addr: Address::new(RAM_SP, CODE_BASE + 1),
        syscalls: None,
        nondet: None,
        fidelity: &mut fid,
        arg_varnodes: &[],
    };
    let out = uops
        .handle(UserOpId(0), "simd_copy", &[wide], Some(8), &mut ctx)
        .expect("handle");
    assert_eq!(out, UserOpOutcome::Continue(Some(Value::from_u64(0xef, 8))));
    let xmm0_vn = isa.registers.varnode_by_name("XMM0").expect("xmm0");
    let stored = cpu.read_varnode(xmm0_vn).expect("read xmm0");
    assert_eq!(stored.as_le_bytes(), &arg_raw);
}

#[test]
fn lua_bridge_call_arg_and_return_from_hook_work_on_x86_64_and_aarch64_pac() {
    // 1. x86_64 hook reads RDI/RSI via `emu.call_arg(0)/(1)` and returns `arg0 + arg1` via
    //    `emu.return_from_hook`, popping the caller return address off RSP.
    let x64_dec = Arc::new(MiniLuaDecoder {
        info: make_isa(
            ArchId::X86_64,
            &[("RIP", 8), ("RAX", 8), ("RDI", 8), ("RSI", 8), ("RSP", 8)],
            &[],
        ),
        digest: [0x44; 32],
    });
    let mut emu = Emulator::new(x64_dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, CODE_BASE),
            PAGE_SIZE as u64,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("code");
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, DATA_BASE),
            PAGE_SIZE as u64,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("stack");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, CODE_BASE), &[0x00; 32])
        .expect("nops");
    let sp = DATA_BASE + 0x100;
    emu.mmu_mut()
        .write_int(
            Address::new(RAM_SP, sp),
            u128::from(CODE_BASE + 0x10),
            8,
            Endianness::Little,
        )
        .expect("ret addr");
    emu.set_reg("RSP", u128::from(sp)).expect("rsp");
    emu.set_reg("RDI", 19).expect("rdi");
    emu.set_reg("RSI", 23).expect("rsi");
    emu.set_pc(Address::new(RAM_SP, CODE_BASE));

    let mut hooks = LuaHookRegistry::new(LuaConfig::default()).expect("hooks");
    let _hid = hooks
        .add_code_hook(
            CODE_BASE,
            r#"return function(e)
                local a = e.call_arg(0)
                local b = e.call_arg(1)
                local ret_pc = e.return_from_hook(a + b)
                assert(ret_pc == 0x1010)
                return 'stop'
            end"#,
        )
        .expect("hook");
    assert!(matches!(
        hooks.run(&mut emu, 4).expect("run"),
        HookRunOutcome::StoppedByHook { .. }
    ));
    assert_eq!(emu.get_reg("RAX").expect("rax"), 42);
    assert_eq!(emu.get_reg("RSP").expect("rsp"), u128::from(sp + 8));
    assert_eq!(emu.pc(), Address::new(RAM_SP, CODE_BASE + 0x10));

    // 2. AArch64 hook strips PAC from `x30` in `emu.return_from_hook`.
    let a64_dec = Arc::new(MiniLuaDecoder {
        info: make_isa(
            ArchId::Aarch64,
            &[("pc", 8), ("x0", 8), ("x1", 8), ("x30", 8), ("sp", 8)],
            &[],
        ),
        digest: [0x55; 32],
    });
    let mut aemu = Emulator::new(a64_dec, EmulatorConfig::default());
    aemu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, CODE_BASE),
            PAGE_SIZE as u64,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("code");
    aemu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, CODE_BASE), &[0x00; 32])
        .expect("nops");
    aemu.cpu_mut().pac.keys.apia = PacKey::new(0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210);
    let signed_lr = pacia(CODE_BASE + 0x18, 0x42, &aemu.cpu().pac);
    aemu.set_reg("x0", 100).expect("x0");
    aemu.set_reg("x1", 55).expect("x1");
    aemu.set_reg("x30", u128::from(signed_lr)).expect("x30");
    aemu.set_pc(Address::new(RAM_SP, CODE_BASE));

    let mut ahooks = LuaHookRegistry::new(LuaConfig::default()).expect("ahooks");
    let _ahid = ahooks
        .add_code_hook(
            CODE_BASE,
            r#"return function(e)
                e.return_from_hook(e.call_arg(0) - e.call_arg(1))
                return 'stop'
            end"#,
        )
        .expect("ahook");
    assert!(matches!(
        ahooks.run(&mut aemu, 4).expect("arun"),
        HookRunOutcome::StoppedByHook { .. }
    ));
    assert_eq!(aemu.get_reg("x0").expect("x0"), 45);
    assert_eq!(aemu.pc(), Address::new(RAM_SP, CODE_BASE + 0x18));
}

#[test]
fn userop_with_output_propagates_icache_epoch_and_bridge_has_no_pointer_aba() {
    // M1: Value-returning userop (`out_size = Some(8)`) performing `emu.mem_write` on a
    // non-IN_CODE_CACHE page AND `emu.set_pc` must bump `SoftMmu::tlb_epoch()`, write output,
    // and redirect PC cleanly.
    let dec = Arc::new(MiniLuaDecoder {
        info: make_isa(
            ArchId::X86_64,
            &[("RIP", 8), ("RAX", 8)],
            &["write_and_jump"],
        ),
        digest: [0x66; 32],
    });
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, CODE_BASE),
            PAGE_SIZE as u64,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("code");
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, DATA_BASE),
            PAGE_SIZE as u64,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("data");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, CODE_BASE), &[0x01, 0x00, 0x00, 0x00])
        .expect("ops");

    let mut uops = LuaUserOpHandler::new(LuaConfig::default()).expect("uops");
    uops.register(
        "write_and_jump",
        "return function(e) e.mem_write(0x4000, 'XY'); e.set_pc(0x1002); return 77 end",
    )
    .expect("reg");
    emu.set_user_op_handler(Box::new(uops));
    emu.set_pc(Address::new(RAM_SP, CODE_BASE));
    let epoch_before = emu.mmu().tlb_epoch();
    assert_eq!(emu.run(1), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("RAX").expect("rax"), 77);
    assert_eq!(emu.pc(), Address::new(RAM_SP, 0x1002));
    assert_ne!(
        emu.mmu().tlb_epoch(),
        epoch_before,
        "mem_write in value-returning userop must bump icache/tlb epoch even without IN_CODE_CACHE"
    );

    // M3: Mutating `IsaInfo` in place at the exact same address/counts must NOT serve stale
    // cached register offsets (no pointer ABA in `enter_parts`).
    let mut isa = make_isa(
        ArchId::X86_64,
        &[("RIP", 8), ("R_A", 8), ("R_B", 8)],
        &["rd"],
    );
    let mut uops2 = LuaUserOpHandler::new(LuaConfig::default()).expect("uops2");
    uops2
        .register("rd", "return function(e) return e.reg_read('R_A') end")
        .expect("reg rd");
    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    let mut fid = FidelityTracker::default();
    cpu.set_reg(&isa, "R_A", 0x1111).expect("ra");
    cpu.set_reg(&isa, "R_B", 0x2222).expect("rb");
    {
        let mut ctx = UserOpContext {
            cpu: &mut cpu,
            mmu: &mut mmu,
            isa: &isa,
            addr: Address::new(RAM_SP, CODE_BASE),
            next_addr: Address::new(RAM_SP, CODE_BASE + 1),
            syscalls: None,
            nondet: None,
            fidelity: &mut fid,
            arg_varnodes: &[],
        };
        assert_eq!(
            uops2
                .handle(UserOpId(0), "rd", &[], Some(8), &mut ctx)
                .expect("first"),
            UserOpOutcome::Continue(Some(Value::from_u64(0x1111, 8)))
        );
    }
    // Swap `R_A` and `R_B` offsets in place (same stack address, same counts, same language_id).
    isa.registers = RegisterMap::new(
        REG_SP,
        vec![
            RegisterDef {
                name: "RIP".to_string(),
                offset: 0,
                size: 8,
            },
            RegisterDef {
                name: "R_A".to_string(),
                offset: 16,
                size: 8,
            },
            RegisterDef {
                name: "R_B".to_string(),
                offset: 8,
                size: 8,
            },
        ],
    );
    let mut ctx2 = UserOpContext {
        cpu: &mut cpu,
        mmu: &mut mmu,
        isa: &isa,
        addr: Address::new(RAM_SP, CODE_BASE),
        next_addr: Address::new(RAM_SP, CODE_BASE + 1),
        syscalls: None,
        nondet: None,
        fidelity: &mut fid,
        arg_varnodes: &[],
    };
    assert_eq!(
        uops2
            .handle(UserOpId(0), "rd", &[], Some(8), &mut ctx2)
            .expect("second"),
        UserOpOutcome::Continue(Some(Value::from_u64(0x2222, 8))),
        "in-place IsaInfo register layout change must invalidate CachedIsa"
    );
}
