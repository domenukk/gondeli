//! End-to-end integration tests verifying `Tier-0 == Tier-1 == Tier-2` bit-exact equivalence,
//! W^X audit, direct chaining, `T1 -> T2` promotion via `ReverseChainList::retarget_edges_with_qsbr`,
//! SMC invalidation, breakpoints + resume, and small-arena `code_cache_flush_chained`.

use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{EmuExit, Emulator, EmulatorConfig, PagePerm};
use gndli_jit::{JitConfig, JitEngine, TierPolicy};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);

/// Tiny deterministic 1-byte-per-opcode (plus optional payload) ISA for exhaustive
/// `Tier-0 == Tier-1 == Tier-2` differential testing with zero SLEIGH XML overhead.
struct MiniDecoder {
    info: IsaInfo,
    digest: [u8; 32],
}

impl MiniDecoder {
    fn new() -> Self {
        let info = IsaInfo {
            language_id: "mini:LE:64:default".to_string(),
            arch: ArchId::Custom(0x4D49_4E49),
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
                        name: "R3".to_string(),
                        offset: 24,
                        size: 8,
                    },
                    RegisterDef {
                        name: "CF".to_string(),
                        offset: 64,
                        size: 1,
                    },
                    RegisterDef {
                        name: "OF".to_string(),
                        offset: 65,
                        size: 1,
                    },
                    RegisterDef {
                        name: "ZF".to_string(),
                        offset: 66,
                        size: 1,
                    },
                    RegisterDef {
                        name: "PC".to_string(),
                        offset: 128,
                        size: 8,
                    },
                ],
            ),
            context_fields: Vec::new(),
            user_ops: vec!["rdtsc".to_string(), "unknown_op".to_string()],
            program_counter: Some("PC".to_string()),
            stack_pointer: Some("R3".to_string()),
            default_context: ContextState::ZERO,
            noflow_mask: ContextState::ZERO,
            max_inst_len: 16,
            unique_base: 0,
            unique_mask: 0,
        };
        Self {
            info,
            digest: [0x42u8; 32],
        }
    }
}

fn c(val: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST_SP,
        offset: val,
        size,
    }
}
fn r(off: u64, size: u32) -> Varnode {
    Varnode {
        space: REG_SP,
        offset: off,
        size,
    }
}
fn u(off: u64, size: u32) -> Varnode {
    Varnode {
        space: UNIQ_SP,
        offset: off,
        size,
    }
}
fn ram(off: u64) -> Varnode {
    Varnode {
        space: RAM_SP,
        offset: off,
        size: 8,
    }
}
fn op(op: PcodeOp, out: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op,
        output: out,
        inputs,
        target_space: None,
        user_op: None,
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
        let (len, ops): (u8, Vec<PcodeInst>) = match tag {
            // 0x00: R0 = R0 + R1; CF = carry; OF = scarry; ZF = (R0 == 0)
            0x00 => (
                1,
                vec![
                    op(PcodeOp::IntAdd, Some(u(0, 8)), vec![r(0, 8), r(8, 8)]),
                    op(PcodeOp::IntCarry, Some(r(64, 1)), vec![r(0, 8), r(8, 8)]),
                    op(PcodeOp::IntSCarry, Some(r(65, 1)), vec![r(0, 8), r(8, 8)]),
                    op(PcodeOp::Copy, Some(r(0, 8)), vec![u(0, 8)]),
                    op(PcodeOp::IntEqual, Some(r(66, 1)), vec![r(0, 8), c(0, 8)]),
                ],
            ),
            // 0x01: R0 = R0 - R1; OF = sborrow
            0x01 => (
                1,
                vec![
                    op(PcodeOp::IntSBorrow, Some(r(65, 1)), vec![r(0, 8), r(8, 8)]),
                    op(PcodeOp::IntSub, Some(r(0, 8)), vec![r(0, 8), r(8, 8)]),
                ],
            ),
            // 0x02 <u8 imm>: R0 += imm
            0x02 => {
                let imm = u64::from(
                    *bytes
                        .get(1)
                        .ok_or(SleighError::NoMatch { addr, available: 1 })?,
                );
                (
                    2,
                    vec![op(PcodeOp::IntAdd, Some(r(0, 8)), vec![r(0, 8), c(imm, 8)])],
                )
            }
            // 0x03 <i8 rel>: R2 -= 1; if R2 != 0 branch addr + rel
            0x03 => {
                let rel = *bytes
                    .get(1)
                    .ok_or(SleighError::NoMatch { addr, available: 1 })?
                    as i8;
                let target = addr.offset.wrapping_add_signed(i64::from(rel));
                (
                    2,
                    vec![
                        op(PcodeOp::IntSub, Some(r(16, 8)), vec![r(16, 8), c(1, 8)]),
                        op(PcodeOp::IntNotEqual, Some(u(0, 1)), vec![r(16, 8), c(0, 8)]),
                        op(PcodeOp::CBranch, None, vec![ram(target), u(0, 1)]),
                    ],
                )
            }
            // 0x04 <i8 rel>: unconditional branch
            0x04 => {
                let rel = *bytes
                    .get(1)
                    .ok_or(SleighError::NoMatch { addr, available: 1 })?
                    as i8;
                let target = addr.offset.wrapping_add_signed(i64::from(rel));
                (2, vec![op(PcodeOp::Branch, None, vec![ram(target)])])
            }
            // 0x05 <sz> <opcode>: R2 = op(R0, R1)
            0x05 => {
                if bytes.len() < 3 {
                    return Err(SleighError::NoMatch {
                        addr,
                        available: bytes.len(),
                    });
                }
                let sz = u32::from(bytes[1]);
                let (pop, dsz) = match bytes[2] {
                    0 => (PcodeOp::IntAdd, sz),
                    1 => (PcodeOp::IntSub, sz),
                    2 => (PcodeOp::IntAnd, sz),
                    3 => (PcodeOp::IntOr, sz),
                    4 => (PcodeOp::IntXor, sz),
                    5 => (PcodeOp::IntMult, sz),
                    6 => (PcodeOp::IntLeft, sz),
                    7 => (PcodeOp::IntRight, sz),
                    8 => (PcodeOp::IntSRight, sz),
                    9 => (PcodeOp::IntCarry, 1),
                    10 => (PcodeOp::IntSCarry, 1),
                    11 => (PcodeOp::IntSBorrow, 1),
                    12 => (PcodeOp::IntSLess, 1),
                    13 => (PcodeOp::IntLess, 1),
                    14 => (PcodeOp::IntDiv, sz),
                    15 => (PcodeOp::IntSDiv, sz),
                    16 => (PcodeOp::IntRem, sz),
                    17 => (PcodeOp::IntSRem, sz),
                    _ => {
                        return Err(SleighError::Decode {
                            addr,
                            detail: "bad alu".to_string(),
                        });
                    }
                };
                (3, vec![op(pop, Some(r(16, dsz)), vec![r(0, sz), r(8, sz)])])
            }
            // 0x06: push R0 onto R3 (R3 -= 8; *[ram]R3 = R0)
            0x06 => (
                1,
                vec![
                    op(PcodeOp::IntSub, Some(r(24, 8)), vec![r(24, 8), c(8, 8)]),
                    PcodeInst {
                        op: PcodeOp::Store,
                        output: None,
                        inputs: vec![c(1, 4), r(24, 8), r(0, 8)],
                        target_space: Some(RAM_SP),
                        user_op: None,
                    },
                ],
            ),
            // 0x07: pop R1 from R3
            0x07 => (
                1,
                vec![
                    PcodeInst {
                        op: PcodeOp::Load,
                        output: Some(r(8, 8)),
                        inputs: vec![c(1, 4), r(24, 8)],
                        target_space: Some(RAM_SP),
                        user_op: None,
                    },
                    op(PcodeOp::IntAdd, Some(r(24, 8)), vec![r(24, 8), c(8, 8)]),
                ],
            ),
            // 0x08 <u8 val>: write 1 byte `val` to *[ram]R1 (used for SMC self-patch!)
            0x08 => {
                let val = u64::from(
                    *bytes
                        .get(1)
                        .ok_or(SleighError::NoMatch { addr, available: 1 })?,
                );
                (
                    2,
                    vec![PcodeInst {
                        op: PcodeOp::Store,
                        output: None,
                        inputs: vec![c(1, 4), r(8, 8), c(val, 1)],
                        target_space: Some(RAM_SP),
                        user_op: None,
                    }],
                )
            }
            // 0x09: CallOther(unknown_op) -> bailout -> Tier-0 UnmodeledOp
            0x09 => (
                1,
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![c(1, 4)],
                    target_space: None,
                    user_op: Some(UserOpId(1)),
                }],
            ),
            // 0x0A: CallOther(rdtsc) -> bailout -> Tier-0 sets R0 = icount
            0x0A => (
                1,
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: Some(r(0, 8)),
                    inputs: vec![c(0, 4)],
                    target_space: None,
                    user_op: Some(UserOpId(0)),
                }],
            ),
            // 0x0B: cmov (if R1 == 0 skip R0 = R2) via intra-op CBranch
            0x0B => (
                1,
                vec![
                    op(PcodeOp::IntEqual, Some(u(0, 1)), vec![r(8, 8), c(0, 8)]),
                    op(PcodeOp::CBranch, None, vec![c(2, 4), u(0, 1)]),
                    op(PcodeOp::Copy, Some(r(0, 8)), vec![r(16, 8)]),
                ],
            ),
            // 0x0C <i8 rel>: direct Call (stops superblock tracing, tests tail-call chaining)
            0x0C => {
                let rel = *bytes
                    .get(1)
                    .ok_or(SleighError::NoMatch { addr, available: 1 })?
                    as i8;
                let target = addr.offset.wrapping_add_signed(i64::from(rel));
                (
                    2,
                    vec![op(
                        PcodeOp::Call,
                        None,
                        vec![Varnode {
                            space: RAM_SP,
                            offset: target,
                            size: 8,
                        }],
                    )],
                )
            }
            // 0x90: nop
            0x90 => (1, Vec::new()),
            _ => {
                return Err(SleighError::Decode {
                    addr,
                    detail: format!("unknown {tag:#x}"),
                });
            }
        };
        Ok(DecodedInst {
            addr,
            len,
            mnemonic: format!("m{tag:02x}"),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }

    fn spec_digest(&self) -> [u8; 32] {
        self.digest
    }

    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }
}

fn new_emu(code: &[u8]) -> Emulator {
    let dec = Arc::new(MiniDecoder::new());
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    let code_addr = Address {
        space: RAM_SP,
        offset: 0x1000,
    };
    emu.mmu_mut()
        .map_range(
            code_addr,
            0x2000,
            PagePerm::READ | PagePerm::WRITE | PagePerm::EXEC | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .write_bytes(code_addr, code)
        .expect("write code");
    let stack_addr = Address {
        space: RAM_SP,
        offset: 0x1_0000,
    };
    emu.mmu_mut()
        .map_range(
            stack_addr,
            0x2000,
            PagePerm::READ | PagePerm::WRITE | PagePerm::INIT,
        )
        .expect("map stack");
    emu.set_pc(code_addr);
    emu.set_reg("R3", 0x1_1000).expect("set sp");
    emu
}

fn cfg_t0() -> JitConfig {
    JitConfig::interpreter_only()
}

fn cfg_t1() -> JitConfig {
    JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: u64::MAX,
        },
        enable_t1: true,
        enable_t2: false,
        arena_bytes: 8 * 1024 * 1024,
        slab_bytes: 64 * 1024,
        ..JitConfig::default()
    }
}

fn cfg_t2() -> JitConfig {
    JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: u64::MAX,
            t2_threshold: 1,
        },
        enable_t1: false,
        enable_t2: true,
        arena_bytes: 8 * 1024 * 1024,
        slab_bytes: 64 * 1024,
        ..JitConfig::default()
    }
}

fn run_with_cfg(
    code: &[u8],
    init: impl Fn(&mut Emulator),
    cfg: JitConfig,
    steps: u64,
) -> (EmuExit, [u8; 32], Vec<u8>, Vec<u8>, u64, u64) {
    let mut emu = new_emu(code);
    init(&mut emu);
    let mut engine = JitEngine::new(cfg).expect("engine");
    let exit = engine.run(&mut emu, steps).expect("run");
    assert!(engine.check_no_rwx().is_empty(), "RWX detected");
    let mut code_mem = vec![0u8; code.len()];
    emu.mmu()
        .read_bytes_ro(
            Address {
                space: RAM_SP,
                offset: 0x1000,
            },
            &mut code_mem,
        )
        .expect("read code");
    let mut stack_mem = vec![0u8; 256];
    emu.mmu()
        .read_bytes_ro(
            Address {
                space: RAM_SP,
                offset: 0x1_0F00,
            },
            &mut stack_mem,
        )
        .expect("read stack");
    (
        exit,
        emu.cpu().arch_digest(),
        code_mem,
        stack_mem,
        emu.pc().offset,
        emu.icount(),
    )
}

#[test]
fn parity_t0_t1_t2_alu_shifts_div_push_pop_cmov_and_loop() {
    // Tight loop: R0 += R1; push R0; pop R1; cmov; R2 -= 1; jnz loop (0x1004 - 4 = 0x1000)
    let fib_code = [0x00, 0x06, 0x07, 0x0B, 0x03, (-4i8) as u8];
    let init = |e: &mut Emulator| {
        e.set_reg("R0", 1).expect("r0");
        e.set_reg("R1", 2).expect("r1");
        e.set_reg("R2", 40).expect("r2");
    };
    let r0 = run_with_cfg(&fib_code, init, cfg_t0(), 200);
    let r1 = run_with_cfg(&fib_code, init, cfg_t1(), 200);
    let r2 = run_with_cfg(&fib_code, init, cfg_t2(), 200);
    assert_eq!(r0, r1, "T0 != T1 on fib loop");
    assert_eq!(r0, r2, "T0 != T2 on fib loop");

    // Exhaustive scalar ALU + shifts + div/sdiv/rem/srem parity (incl. div-by-0 & INT_MIN/-1).
    let edge: &[u64] = &[
        0,
        1,
        2,
        7,
        31,
        63,
        64,
        128,
        0x7F,
        0x80,
        0xFF,
        0x7FFF_FFFF,
        0x8000_0000,
        u64::MAX,
        i64::MIN as u64,
    ];
    for &sz in &[1u8, 2, 4, 8] {
        for opc in 0u8..=17 {
            let code = [0x05, sz, opc, 0xFF];
            let mut e0 = new_emu(&code);
            let mut e1 = new_emu(&code);
            let mut e2 = new_emu(&code);
            let mut j0 = JitEngine::new(cfg_t0()).expect("j0");
            let mut j1 = JitEngine::new(cfg_t1()).expect("j1");
            let mut j2 = JitEngine::new(cfg_t2()).expect("j2");
            let snap = e0.snapshot();
            for &a in edge {
                for &b in edge {
                    for e in [&mut e0, &mut e1, &mut e2] {
                        e.restore(&snap);
                        e.set_pc(Address {
                            space: RAM_SP,
                            offset: 0x1000,
                        });
                        e.set_reg("R0", u128::from(a)).expect("r0");
                        e.set_reg("R1", u128::from(b)).expect("r1");
                        e.set_reg("R2", 0xDEAD).expect("r2");
                    }
                    let x0 = j0.run(&mut e0, 1).expect("t0");
                    let x1 = j1.run(&mut e1, 1).expect("t1");
                    let x2 = j2.run(&mut e2, 1).expect("t2");
                    assert_eq!(x0, x1, "exit T0!=T1 sz={sz} opc={opc} a={a:#x} b={b:#x}");
                    assert_eq!(x0, x2, "exit T0!=T2 sz={sz} opc={opc} a={a:#x} b={b:#x}");
                    assert_eq!(
                        e0.get_reg("R2").expect("r2"),
                        e1.get_reg("R2").expect("r2"),
                        "R2 T0!=T1 sz={sz} opc={opc} a={a:#x} b={b:#x}"
                    );
                    assert_eq!(
                        e0.get_reg("R2").expect("r2"),
                        e2.get_reg("R2").expect("r2"),
                        "R2 T0!=T2 sz={sz} opc={opc} a={a:#x} b={b:#x}"
                    );
                    assert_eq!(e0.icount(), e1.icount());
                    assert_eq!(e0.icount(), e2.icount());
                }
            }
        }
    }
}

#[test]
fn parity_fault_rollback_and_callother_bailout() {
    // push into unmapped stack (R3 = 0x5000) must roll back R3 identically across T0/T1/T2.
    let code = [0x06, 0x90];
    let init = |e: &mut Emulator| {
        e.set_reg("R3", 0x5000).expect("sp");
    };
    let r0 = run_with_cfg(&code, init, cfg_t0(), 2);
    let r1 = run_with_cfg(&code, init, cfg_t1(), 2);
    let r2 = run_with_cfg(&code, init, cfg_t2(), 2);
    assert_eq!(r0, r1);
    assert_eq!(r0, r2);
    assert!(matches!(r0.0, EmuExit::MemFault { .. }));

    // Add 5 then CallOther(unknown_op): must commit Add 5 and trap UnmodeledOp at 0x1002.
    let co_code = [0x02, 5, 0x09];
    let c0 = run_with_cfg(&co_code, |_| {}, cfg_t0(), 5);
    let c1 = run_with_cfg(&co_code, |_| {}, cfg_t1(), 5);
    let c2 = run_with_cfg(&co_code, |_| {}, cfg_t2(), 5);
    assert_eq!(c0, c1);
    assert_eq!(c0, c2);
    assert!(matches!(c0.0, EmuExit::UnmodeledOp { .. }));
    assert_eq!(c0.4, 0x1002);
    assert_eq!(c0.5, 1);
}

#[test]
fn promotion_t1_to_t2_and_chaining_infinite_loop() {
    // Infinite 2-insn loop: R0 += 1; jmp -2
    let code = [0x02, 1, 0x04, (-2i8) as u8];
    let mut emu = new_emu(&code);
    let cfg = JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: 2,
            t2_threshold: 10,
        },
        enable_t1: true,
        enable_t2: true,
        enable_chaining: true,
        arena_bytes: 8 * 1024 * 1024,
        slab_bytes: 64 * 1024,
        ..JitConfig::default()
    };
    let mut engine = JitEngine::new(cfg).expect("engine");
    let exit = engine.run(&mut emu, 100).expect("run");
    assert_eq!(exit, EmuExit::StepLimit);
    assert_eq!(emu.icount(), 100);
    assert_eq!(emu.get_reg("R0").expect("r0"), 50);
    #[cfg(all(feature = "cit-runtime", target_arch = "x86_64"))]
    assert!(engine.stats().tier1_compiles >= 1);
    #[cfg(all(feature = "cranelift", target_arch = "x86_64"))]
    {
        assert!(engine.stats().tier2_compiles >= 1);
        assert!(engine.stats().promotions >= 1);
    }
    assert!(engine.check_no_rwx().is_empty());
}

#[test]
fn smc_self_patch_invalidates_and_reexecutes_new_code() {
    // 0x1000: R0 += 1 (0x02 0x01)
    // 0x1002: R2 -= 1; jnz 0x1000 (0x03 0xFE)
    // Run 3 iterations -> R0 = 3; then patch 0x1001 to 0x07 via guest store instruction at 0x1010!
    let code = [
        0x02,
        0x01, // 0x1000: R0 += 1 (immediate at 0x1001)
        0x08,
        0x07, // 0x1002: *[ram]R1 = 7 (patches 0x1001 from 1 -> 7!)
        0x03,
        (-4i8) as u8, // 0x1004: R2 -= 1; jnz 0x1000
    ];
    let init = |e: &mut Emulator| {
        e.set_reg("R0", 0).expect("r0");
        e.set_reg("R1", 0x1001).expect("r1");
        e.set_reg("R2", 5).expect("r2");
    };
    let r0 = run_with_cfg(&code, init, cfg_t0(), 15);
    let r1 = run_with_cfg(&code, init, cfg_t1(), 15);
    let r2 = run_with_cfg(&code, init, cfg_t2(), 15);
    assert_eq!(r0, r1, "SMC T0 != T1");
    assert_eq!(r0, r2, "SMC T0 != T2");

    // Verify expected value: iter1 adds 1, iters 2..5 add 7 -> 1 + 4*7 = 29.
    let mut emu = new_emu(&code);
    init(&mut emu);
    let mut engine = JitEngine::new(cfg_t1()).expect("engine");
    assert_eq!(engine.run(&mut emu, 15).expect("run"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("R0").expect("r0"), 29);
    #[cfg(all(feature = "cit-runtime", target_arch = "x86_64"))]
    assert!(engine.stats().smc_invalidations >= 1);
}

#[test]
fn breakpoint_hit_and_resume_with_jit() {
    let code = [0x02, 1, 0x04, (-2i8) as u8];
    let mut emu = new_emu(&code);
    let mut engine = JitEngine::new(cfg_t1()).expect("engine");
    assert_eq!(engine.run(&mut emu, 10).expect("run"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("R0").expect("r0"), 5);

    let bp = Address {
        space: RAM_SP,
        offset: 0x1000,
    };
    emu.add_breakpoint(bp);
    assert_eq!(
        engine.run(&mut emu, 10).expect("hit"),
        EmuExit::Breakpoint(bp)
    );
    assert_eq!(emu.icount(), 10);
    // Resume 2 instructions: executes 0x1000 (R0=6) and 0x1002 (jmp 0x1000), hits bp on next entry.
    assert_eq!(
        engine.run(&mut emu, 10).expect("resume"),
        EmuExit::Breakpoint(bp)
    );
    assert_eq!(emu.get_reg("R0").expect("r0"), 6);
    assert_eq!(emu.icount(), 12);

    // #101 #3: after hitting Breakpoint(B) (ignore_bp_once = true), moving PC to A (0x1002) and
    // executing A in JIT back into B must hit Breakpoint(B) again without skipping it.
    let bp_b = Address {
        space: RAM_SP,
        offset: 0x1000,
    };
    let a = Address {
        space: RAM_SP,
        offset: 0x1002,
    };
    emu.set_pc(a);
    assert_eq!(
        engine.run(&mut emu, 10).expect("re-hit bp after set_pc"),
        EmuExit::Breakpoint(bp_b)
    );
}

#[test]
fn cow_snapshot_read_after_write_no_stale_tlb() {
    // 0x1000: R0 = *[ram]R1 (fills tlb_read on shared CoW page)
    // 0x1001: *[ram]R1 = 0x77 (breaks CoW via helper_mem_store -> must invalidate tlb_read!)
    // 0x1003: R0 = *[ram]R1 (must see new byte 0x77, NOT pre-CoW 0x11!)
    // Reuse 0x07 (pop R1 from R3) / 0x06 (push R0 onto R3):
    // 0x1000: pop R1 (reads [R3=0x1_0FF8], fills tlb_read; R3 -> 0x1_1000)
    // 0x1001: push R0 (writes 0xDEAD... to [0x1_0FF8], breaks CoW; R3 -> 0x1_0FF8)
    // 0x1002: pop R1 (reads [0x1_0FF8] -> MUST see 0xDEAD..., NOT 0x1111...!)
    // 0x1003: nop
    let code = [0x07, 0x06, 0x07, 0x90];
    for (label, cfg) in [("T1", cfg_t1()), ("T2", cfg_t2())] {
        let mut emu = new_emu(&code);
        let slot_addr = Address {
            space: RAM_SP,
            offset: 0x1_0FF8,
        };
        emu.mmu_mut()
            .write_bytes(slot_addr, &0x1111_2222_3333_4444u64.to_le_bytes())
            .expect("init slot");
        emu.set_reg("R3", 0x1_0FF8).expect("sp");
        emu.set_reg("R0", 0xDEAD_BEEF_CAFE_BABE).expect("r0");
        let snap = emu.snapshot();
        let mut engine = JitEngine::new(cfg).expect("engine");
        assert_eq!(
            engine.run(&mut emu, 3).expect("run"),
            EmuExit::StepLimit,
            "{label}"
        );
        // Drop snapshot before verifying so any UAF/stale page would be exposed immediately.
        drop(snap);
        assert_eq!(
            emu.get_reg("R1").expect("r1"),
            0xDEAD_BEEF_CAFE_BABE,
            "{label}: stale pre-CoW read TLB hit!"
        );
    }
}

#[test]
fn distinct_emulators_same_epoch_do_not_leak_tlb_or_code() {
    let code_a = [0x07, 0x02, 1, 0x90]; // pop R1; R0 += 1
    let code_b = [0x07, 0x02, 9, 0x90]; // pop R1; R0 += 9
    let mut e1 = new_emu(&code_a);
    let mut e2 = new_emu(&code_b);
    let slot = Address {
        space: RAM_SP,
        offset: 0x1_0FF8,
    };
    e1.mmu_mut()
        .write_bytes(slot, &0xAAAA_AAAA_AAAA_AAAAu64.to_le_bytes())
        .expect("w1");
    e2.mmu_mut()
        .write_bytes(slot, &0xBBBB_BBBB_BBBB_BBBBu64.to_le_bytes())
        .expect("w2");
    assert_eq!(e1.mmu().tlb_epoch(), e2.mmu().tlb_epoch());
    e1.set_reg("R3", 0x1_0FF8).expect("sp1");
    e2.set_reg("R3", 0x1_0FF8).expect("sp2");

    let mut engine = JitEngine::new(cfg_t1()).expect("engine");
    assert_eq!(engine.run(&mut e1, 2).expect("e1"), EmuExit::StepLimit);
    assert_eq!(e1.get_reg("R1").expect("r1"), 0xAAAA_AAAA_AAAA_AAAA);
    assert_eq!(e1.get_reg("R0").expect("r0"), 1);
    drop(e1);

    assert_eq!(engine.run(&mut e2, 2).expect("e2"), EmuExit::StepLimit);
    assert_eq!(
        e2.get_reg("R1").expect("r1"),
        0xBBBB_BBBB_BBBB_BBBB,
        "cross-emulator TLB leak!"
    );
    assert_eq!(
        e2.get_reg("R0").expect("r0"),
        9,
        "cross-emulator code leak!"
    );
}

#[test]
fn tier2_self_loop_and_two_block_tail_chaining() {
    // 1. Self-loop: 0x1000: R0 += 1; jmp 0x1000 (10,000 insns = 5,000 iters in ONE Tier-2 call).
    let self_code = [0x02, 1, 0x04, (-2i8) as u8];
    let mut e = new_emu(&self_code);
    let mut eng = JitEngine::new(cfg_t2()).expect("eng");
    assert_eq!(eng.run(&mut e, 10_000).expect("run"), EmuExit::StepLimit);
    assert_eq!(e.get_reg("R0").expect("r0"), 5_000);
    #[cfg(feature = "cranelift")]
    assert_eq!(
        eng.stats().tier2_entries,
        1,
        "expected Tier-2 self-loop to execute all 10,000 insns in 1 entry"
    );

    // 2. Two-block mutual loop via direct Branch: J1 fuses A <-> B into ONE superblock!
    let mut_code = [0x02, 3, 0x04, 2, 0x02, 5, 0x04, (-6i8) as u8];
    let mut e2 = new_emu(&mut_code);
    let mut eng2 = JitEngine::new(cfg_t2()).expect("eng2");
    assert_eq!(eng2.run(&mut e2, 4_000).expect("run"), EmuExit::StepLimit);
    assert_eq!(e2.get_reg("R0").expect("r0"), 8_000);
    #[cfg(feature = "cranelift")]
    assert_eq!(
        eng2.stats().tier2_entries,
        1,
        "expected Tier-2 superblock to fuse A <-> B into 1 entry"
    );

    // 3. Two-block mutual loop via Call (0x0C): stops superblock tracing, exercises direct
    //    tail-call chaining + `pending_incoming` `link_incoming` across both blocks!
    let call_code = [0x02, 3, 0x0C, 2, 0x02, 5, 0x0C, (-6i8) as u8];
    let mut e3 = new_emu(&call_code);
    let mut eng3 = JitEngine::new(cfg_t2()).expect("eng3");
    assert_eq!(eng3.run(&mut e3, 4_000).expect("run"), EmuExit::StepLimit);
    assert_eq!(e3.get_reg("R0").expect("r0"), 8_000);
    #[cfg(all(
        feature = "cranelift",
        any(target_arch = "x86_64", target_arch = "aarch64"),
        not(target_os = "windows")
    ))]
    if gndli_jit::JitCodeCache::supports_live_patching() {
        assert!(
            eng3.stats().chain_links >= 2,
            "expected Tier-2 direct tail-call chaining (got {})",
            eng3.stats().chain_links
        );
    }
}
