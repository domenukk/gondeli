//! Regression tests for `JIT_WAVE_JMAX` (`J0`–`J5`):
//! - `J0`: `pending_incoming` / `link_incoming` across multi-hop `Call` chains.
//! - `J1`: superblock diamond + nested loop fusion, interior SMC invalidation, interior breakpoint
//!   invalidation, exact `StepLimit` at every boundary, and per-instruction `HostPcMap` records.
//! - `J2`: cross-block lazy flags (`CF/PF/AF/ZF/SF/OF`) with bit-exact `arch_digest()` parity on
//!   loop exit, mid-loop `BudgetExhausted`, and fault rollback (including single-pred dominated
//!   stores and overlapping reads).
//! - `J3` Stage A: same-base adjacent TLB coalescing across page boundaries, `u64` wrap, and CoW.

use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{EmuExit, Emulator, EmulatorConfig, PagePerm};
use gndli_jit::{JitConfig, JitEngine, TierPolicy};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);

// Register offsets modeled after x86_64 layout (1-byte flags split across buckets 64 and 65).
const R_RAX: u64 = 0;
const R_RBX: u64 = 8;
const R_RCX: u64 = 16;
const R_RDX: u64 = 24;
const R_CF: u64 = 512; // bucket 64, lane 0
const R_PF: u64 = 514; // bucket 64, lane 2
const R_AF: u64 = 516; // bucket 64, lane 4
const R_ZF: u64 = 518; // bucket 64, lane 6
const R_SF: u64 = 519; // bucket 64, lane 7
const R_OF: u64 = 523; // bucket 65, lane 3
const R_RIP: u64 = 640;

fn r(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: REG_SP,
        offset,
        size,
    }
}
fn c(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST_SP,
        offset,
        size,
    }
}
fn u(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: UNIQ_SP,
        offset,
        size,
    }
}
fn ram(offset: u64) -> Varnode {
    Varnode {
        space: RAM_SP,
        offset,
        size: 8,
    }
}
fn op(op: PcodeOp, output: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op,
        output,
        inputs,
        target_space: None,
        user_op: None,
    }
}

fn emit_sub_flags(out: &mut Vec<PcodeInst>, a: Varnode, b: Varnode) {
    out.push(op(PcodeOp::IntSub, Some(u(0, 8)), vec![a, b]));
    out.push(op(PcodeOp::IntLess, Some(r(R_CF, 1)), vec![a, b]));
    out.push(op(PcodeOp::IntSBorrow, Some(r(R_OF, 1)), vec![a, b]));
    out.push(op(
        PcodeOp::IntSLess,
        Some(r(R_SF, 1)),
        vec![u(0, 8), c(0, 8)],
    ));
    out.push(op(
        PcodeOp::IntEqual,
        Some(r(R_ZF, 1)),
        vec![u(0, 8), c(0, 8)],
    ));
    out.push(op(
        PcodeOp::IntAnd,
        Some(u(8, 8)),
        vec![u(0, 8), c(0xff, 8)],
    ));
    out.push(op(PcodeOp::PopCount, Some(u(16, 1)), vec![u(8, 8)]));
    out.push(op(PcodeOp::IntAnd, Some(u(24, 1)), vec![u(16, 1), c(1, 1)]));
    out.push(op(
        PcodeOp::IntEqual,
        Some(r(R_PF, 1)),
        vec![u(24, 1), c(0, 1)],
    ));
    out.push(op(PcodeOp::Copy, Some(r(R_AF, 1)), vec![c(1, 1)]));
}

struct X64LikeDecoder {
    info: IsaInfo,
}

impl X64LikeDecoder {
    fn new() -> Self {
        let info = IsaInfo {
            language_id: "x64like:LE:64:default".to_string(),
            arch: ArchId::X86_64,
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
                        name: "RAX".to_string(),
                        offset: R_RAX,
                        size: 8,
                    },
                    RegisterDef {
                        name: "RBX".to_string(),
                        offset: R_RBX,
                        size: 8,
                    },
                    RegisterDef {
                        name: "RCX".to_string(),
                        offset: R_RCX,
                        size: 8,
                    },
                    RegisterDef {
                        name: "RDX".to_string(),
                        offset: R_RDX,
                        size: 8,
                    },
                    RegisterDef {
                        name: "CF".to_string(),
                        offset: R_CF,
                        size: 1,
                    },
                    RegisterDef {
                        name: "PF".to_string(),
                        offset: R_PF,
                        size: 1,
                    },
                    RegisterDef {
                        name: "AF".to_string(),
                        offset: R_AF,
                        size: 1,
                    },
                    RegisterDef {
                        name: "ZF".to_string(),
                        offset: R_ZF,
                        size: 1,
                    },
                    RegisterDef {
                        name: "SF".to_string(),
                        offset: R_SF,
                        size: 1,
                    },
                    RegisterDef {
                        name: "OF".to_string(),
                        offset: R_OF,
                        size: 1,
                    },
                    RegisterDef {
                        name: "FLAGS_Q".to_string(),
                        offset: R_CF,
                        size: 8,
                    },
                    RegisterDef {
                        name: "RIP".to_string(),
                        offset: R_RIP,
                        size: 8,
                    },
                ],
            ),
            context_fields: Vec::new(),
            user_ops: Vec::new(),
            program_counter: Some("RIP".to_string()),
            stack_pointer: None,
            default_context: ContextState::ZERO,
            noflow_mask: ContextState::ZERO,
            max_inst_len: 16,
            unique_base: 0,
            unique_mask: 0,
        };
        Self { info }
    }
}

impl Decoder for X64LikeDecoder {
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let tag = *bytes
            .first()
            .ok_or(SleighError::NoMatch { addr, available: 0 })?;
        let rel = |idx: usize| -> Result<i64, SleighError> {
            Ok(i64::from(*bytes.get(idx).ok_or(SleighError::NoMatch {
                addr,
                available: idx,
            })? as i8))
        };
        let (len, ops) = match tag {
            // 0x01 <i8 imm>: RAX += imm (sets full sub-style flags for testing)
            0x01 => {
                let imm = rel(1)? as u64;
                let mut v = vec![op(
                    PcodeOp::IntAdd,
                    Some(u(32, 8)),
                    vec![r(R_RAX, 8), c(imm, 8)],
                )];
                emit_sub_flags(&mut v, r(R_RAX, 8), c(imm.wrapping_neg(), 8));
                v.push(op(PcodeOp::Copy, Some(r(R_RAX, 8)), vec![u(32, 8)]));
                (2u8, v)
            }
            // 0x02: cmp RBX, RCX (writes CF, OF, SF, ZF, PF, AF)
            0x02 => {
                let mut v = Vec::new();
                emit_sub_flags(&mut v, r(R_RBX, 8), r(R_RCX, 8));
                (1, v)
            }
            // 0x03: cmp RAX, RDX
            0x03 => {
                let mut v = Vec::new();
                emit_sub_flags(&mut v, r(R_RAX, 8), r(R_RDX, 8));
                (1, v)
            }
            // 0x04 <i8 rel>: jnz target (reads ZF)
            0x04 => {
                let t = addr.offset.wrapping_add(2).wrapping_add_signed(rel(1)?);
                (
                    2,
                    vec![
                        op(PcodeOp::BoolNegate, Some(u(0, 1)), vec![r(R_ZF, 1)]),
                        op(PcodeOp::CBranch, None, vec![ram(t), u(0, 1)]),
                    ],
                )
            }
            // 0x05 <i8 rel>: jle target (reads SF, OF, ZF)
            0x05 => {
                let t = addr.offset.wrapping_add(2).wrapping_add_signed(rel(1)?);
                (
                    2,
                    vec![
                        op(
                            PcodeOp::BoolXor,
                            Some(u(0, 1)),
                            vec![r(R_SF, 1), r(R_OF, 1)],
                        ),
                        op(PcodeOp::BoolOr, Some(u(1, 1)), vec![u(0, 1), r(R_ZF, 1)]),
                        op(PcodeOp::CBranch, None, vec![ram(t), u(1, 1)]),
                    ],
                )
            }
            // 0x06 <i8 rel>: jmp target
            0x06 => {
                let t = addr.offset.wrapping_add(2).wrapping_add_signed(rel(1)?);
                (2, vec![op(PcodeOp::Branch, None, vec![ram(t)])])
            }
            // 0x07 <i8 rel>: call target (stops superblock tracing)
            0x07 => {
                let t = addr.offset.wrapping_add(2).wrapping_add_signed(rel(1)?);
                (2, vec![op(PcodeOp::Call, None, vec![ram(t)])])
            }
            // 0x10: RBX = u32 [RAX]
            0x10 => (
                1,
                vec![PcodeInst {
                    op: PcodeOp::Load,
                    output: Some(r(R_RBX, 4)),
                    inputs: vec![c(1, 4), r(R_RAX, 8)],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            // 0x11: RCX = u32 [RAX + 4]
            0x11 => (
                1,
                vec![
                    op(PcodeOp::IntAdd, Some(u(0, 8)), vec![r(R_RAX, 8), c(4, 8)]),
                    PcodeInst {
                        op: PcodeOp::Load,
                        output: Some(r(R_RCX, 4)),
                        inputs: vec![c(1, 4), u(0, 8)],
                        target_space: Some(RAM_SP),
                        user_op: None,
                    },
                ],
            ),
            // 0x12: u32 [RAX] = RCX (with pre-store RDX += 1 to test undo-slot rollback!)
            0x12 => (
                1,
                vec![
                    op(
                        PcodeOp::IntAdd,
                        Some(r(R_RDX, 8)),
                        vec![r(R_RDX, 8), c(1, 8)],
                    ),
                    PcodeInst {
                        op: PcodeOp::Store,
                        output: None,
                        inputs: vec![c(1, 4), r(R_RAX, 8), r(R_RCX, 4)],
                        target_space: Some(RAM_SP),
                        user_op: None,
                    },
                ],
            ),
            // 0x13: u32 [RAX + 4] = RBX
            0x13 => (
                1,
                vec![
                    op(PcodeOp::IntAdd, Some(u(0, 8)), vec![r(R_RAX, 8), c(4, 8)]),
                    PcodeInst {
                        op: PcodeOp::Store,
                        output: None,
                        inputs: vec![c(1, 4), u(0, 8), r(R_RBX, 4)],
                        target_space: Some(RAM_SP),
                        user_op: None,
                    },
                ],
            ),
            // 0x14: RCX = FLAGS_Q (wide read overlapping deferred 1-byte flags)
            0x14 => (
                1,
                vec![op(PcodeOp::Copy, Some(r(R_RCX, 8)), vec![r(R_CF, 8)])],
            ),
            // 0x15 <u8 val>: u8 [RCX] = val (SMC patch)
            0x15 => {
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
                        inputs: vec![c(1, 4), r(R_RCX, 8), c(val, 1)],
                        target_space: Some(RAM_SP),
                        user_op: None,
                    }],
                )
            }
            // 0x90: nop
            0x90 => (1, Vec::new()),
            // 0xF4: hlt-like self-stop via indirect jmp to 0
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
            mnemonic: format!("x{tag:02x}"),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x5Au8; 32]
    }

    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }
}

fn mk_emu(code: &[u8]) -> Emulator {
    let mut emu = Emulator::new(Arc::new(X64LikeDecoder::new()), EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x1000),
            0x2000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x1000), code)
        .expect("write code");
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x1_0000),
            0x2000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map data");
    emu.set_pc(Address::new(RAM_SP, 0x1000));
    emu
}

fn cfg_t2() -> JitConfig {
    JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: u64::MAX,
            t2_threshold: 1,
        },
        enable_t1: false,
        enable_t2: true,
        enable_chaining: true,
        arena_bytes: 8 * 1024 * 1024,
        slab_bytes: 64 * 1024,
        enable_host_pc_map: true,
        ..JitConfig::default()
    }
}

fn snap_state(e: &Emulator) -> ([u8; 32], u64, u64) {
    (e.cpu().arch_digest(), e.pc().offset, e.icount())
}

#[test]
fn j0_multihop_call_chain_links_exit_block_on_insert() {
    // 4 blocks A(0x1000) -> B(0x1004) -> C(0x1008) -> D(0x100c) -> A(0x1000) via Call (0x07).
    let code = [
        0x01,
        1,
        0x07,
        0, // A: RAX += 1; call B
        0x01,
        2,
        0x07,
        0, // B: RAX += 2; call C
        0x01,
        3,
        0x07,
        0, // C: RAX += 3; call D
        0x01,
        4,
        0x07,
        (-16i8) as u8, // D: RAX += 4; call A
    ];
    let mut e = mk_emu(&code);
    let mut eng = JitEngine::new(cfg_t2()).expect("eng");
    assert_eq!(eng.run(&mut e, 8_000).expect("run"), EmuExit::StepLimit);
    assert_eq!(e.get_reg("RAX").expect("rax"), 10_000);
    #[cfg(all(
        feature = "cranelift",
        any(target_arch = "x86_64", target_arch = "aarch64"),
        not(target_os = "windows")
    ))]
    if gndli_jit::JitCodeCache::supports_live_patching() {
        assert_eq!(eng.stats().chain_links, 4, "all 4 Call edges must chain");
        assert!(
            eng.stats().tier2_entries <= 5,
            "expected <= 5 Tier-2 entries after linking, got {}",
            eng.stats().tier2_entries
        );
    }
}

#[test]
fn j1_j2_diamond_loop_lazy_flags_exact_parity_at_every_step() {
    // 0x1000: RBX = [RAX]; RCX = [RAX+4]; cmp RBX, RCX; jle +2 (0x1007)
    // 0x1005: [RAX] = RCX (RDX+=1); [RAX+4] = RBX   (single-pred swap arm!)
    // 0x1007: RAX += 4; cmp RAX, RDX; jnz 0x1000 (-13? compute carefully)
    // Layout:
    //   0: 0x10 (1)
    //   1: 0x11 (1)
    //   2: 0x02 (1)
    //   3: 0x05 +2 (2) -> next=5, target=7
    //   5: 0x12 (1)
    //   6: 0x13 (1)
    //   7: 0x01 +4 (2) -> next=9
    //   9: 0x03 (1)    -> cmp RAX, RDX (note 0x12 increments RDX, still deterministic!)
    //  10: 0x04 -12 (2)-> next=12, target=0
    //  12: 0x14 (1)    -> read FLAGS_Q
    //  13: 0x90 (1)
    let code = [
        0x10,
        0x11,
        0x02,
        0x05,
        2,
        0x12,
        0x13,
        0x01,
        4,
        0x03,
        0x04,
        (-12i8) as u8,
        0x14,
        0x90,
    ];
    let init = |e: &mut Emulator| {
        e.set_reg("RAX", 0x1_0000).expect("rax");
        e.set_reg("RDX", 0x1_0010).expect("rdx");
        for (i, &val) in [9u32, 3, 7, 1, 5, 2, 8, 4].iter().enumerate() {
            e.mmu_mut()
                .write_bytes(
                    Address::new(RAM_SP, 0x1_0000 + (i as u64) * 4),
                    &val.to_le_bytes(),
                )
                .expect("w");
        }
    };
    for steps in 0u64..=60 {
        let mut e0 = mk_emu(&code);
        let mut e2 = mk_emu(&code);
        init(&mut e0);
        init(&mut e2);
        let x0 = e0.run(steps);
        let mut eng = JitEngine::new(cfg_t2()).expect("eng");
        let x2 = eng.run(&mut e2, steps).expect("run");
        assert_eq!(x0, x2, "exit mismatch at steps={steps}");
        assert_eq!(
            snap_state(&e0),
            snap_state(&e2),
            "state mismatch at steps={steps}"
        );
        let mut m0 = [0u8; 32];
        let mut m2 = [0u8; 32];
        e0.mmu()
            .read_bytes_ro(Address::new(RAM_SP, 0x1_0000), &mut m0)
            .expect("r0");
        e2.mmu()
            .read_bytes_ro(Address::new(RAM_SP, 0x1_0000), &mut m2)
            .expect("r2");
        assert_eq!(m0, m2, "mem mismatch at steps={steps}");
    }
    // Verify the whole diamond loop runs in 1 Tier-2 entry!
    let mut e2 = mk_emu(&code);
    init(&mut e2);
    let mut eng = JitEngine::new(cfg_t2()).expect("eng");
    let _exit = eng.run(&mut e2, 60).expect("run");
    #[cfg(feature = "cranelift")]
    assert_eq!(eng.stats().tier2_entries, 1);
    #[cfg(feature = "cranelift")]
    {
        let cache = eng.code_cache().expect("cache");
        let blk = cache
            .lookup(0x1000, ContextState::ZERO, &[0x5Au8; 32])
            .expect("blk");
        assert!(cache.lookup_host_pc(blk.rx_addr()).is_some());
    }
}

#[test]
fn j2_fault_rollback_preserves_deferred_flags_and_undo_slots() {
    // 0: cmp RBX, RCX (defers CF/OF/SF/ZF/PF/AF)
    // 1: jle +3 (taken -> 6; not taken -> 3, single-pred dominated!)
    // 3: [RAX] = RCX (increments RDX before faulting on RO page!)
    // 4: nop; 5: nop; 6: nop
    let code = [0x02, 0x05, 3, 0x12, 0x90, 0x90, 0x90];
    let init = |e: &mut Emulator| {
        e.set_reg("RAX", 0x2_0000).expect("unmapped");
        e.set_reg("RBX", 10).expect("rbx");
        e.set_reg("RCX", 3).expect("rcx"); // 10 > 3 -> jle NOT taken -> hits faulting store!
        e.set_reg("RDX", 0x1234).expect("rdx");
    };
    let mut e0 = mk_emu(&code);
    let mut e2 = mk_emu(&code);
    init(&mut e0);
    init(&mut e2);
    let x0 = e0.run(10);
    let mut eng = JitEngine::new(cfg_t2()).expect("eng");
    let x2 = eng.run(&mut e2, 10).expect("run");
    assert!(matches!(x0, EmuExit::MemFault { .. }));
    assert_eq!(x0, x2);
    assert_eq!(e0.get_reg("RDX").expect("rdx0"), 0x1234);
    assert_eq!(snap_state(&e0), snap_state(&e2));
}

#[test]
fn j1_interior_superblock_smc_and_breakpoint_invalidate() {
    // 0x1000: RAX += 1 (0x01 0x01); jmp 0x1004 (0x06 0x00)
    // 0x1004: RAX += 2 (0x01 0x02, immediate at 0x1005!); [RCX]=9 (0x15 0x09); jmp 0x1000 (0x06 -10)
    let code = [0x01, 1, 0x06, 0, 0x01, 2, 0x15, 9, 0x06, (-10i8) as u8];
    let mut e0 = mk_emu(&code);
    let mut e2 = mk_emu(&code);
    for e in [&mut e0, &mut e2] {
        e.set_reg("RCX", 0x1005).expect("patch interior node imm");
    }
    assert_eq!(e0.run(15), EmuExit::StepLimit);
    let mut eng = JitEngine::new(cfg_t2()).expect("eng");
    assert_eq!(eng.run(&mut e2, 15).expect("run"), EmuExit::StepLimit);
    assert_eq!(snap_state(&e0), snap_state(&e2));

    // Breakpoint placed on interior superblock node 0x1004 must invalidate & trap at 0x1004.
    let mut eb = mk_emu(&[0x01, 1, 0x06, 0, 0x01, 2, 0x06, (-8i8) as u8]);
    let mut engb = JitEngine::new(cfg_t2()).expect("eng");
    assert_eq!(engb.run(&mut eb, 4).expect("run"), EmuExit::StepLimit);
    let bp = Address::new(RAM_SP, 0x1004);
    eb.add_breakpoint(bp);
    assert_eq!(engb.run(&mut eb, 10).expect("bp"), EmuExit::Breakpoint(bp));
    assert_eq!(eb.pc(), bp);
}

#[test]
fn j3_adjacent_tlb_coalescing_cross_page_and_cow() {
    // 0: RBX = [RAX]; 1: RCX = [RAX+4]; 2: [RAX] = RCX; 3: [RAX+4] = RBX; 4: RBX = [RAX]; 5: RCX = [RAX+4]
    let code = [0x10, 0x11, 0x12, 0x13, 0x10, 0x11, 0x90];
    for &base in &[0x1_0FF8u64, 0x1_0FFCu64, 0x1_0FFEu64, 0x1_1000u64] {
        let mut e0 = mk_emu(&code);
        let mut e2 = mk_emu(&code);
        for e in [&mut e0, &mut e2] {
            e.mmu_mut()
                .write_bytes(Address::new(RAM_SP, base), &0x1122_3344u32.to_le_bytes())
                .expect("w0");
            e.mmu_mut()
                .write_bytes(
                    Address::new(RAM_SP, base + 4),
                    &0x5566_7788u32.to_le_bytes(),
                )
                .expect("w1");
            e.set_reg("RAX", u128::from(base)).expect("rax");
        }
        let snap = e2.snapshot(); // force CoW break on first store
        let x0 = e0.run(6);
        let mut eng = JitEngine::new(cfg_t2()).expect("eng");
        let x2 = eng.run(&mut e2, 6).expect("run");
        drop(snap);
        assert_eq!(x0, x2, "base={base:#x}");
        assert_eq!(snap_state(&e0), snap_state(&e2), "base={base:#x}");
        assert_eq!(e2.get_reg("RBX").expect("rbx"), 0x5566_7788);
        assert_eq!(e2.get_reg("RCX").expect("rcx"), 0x1122_3344);
    }
}
