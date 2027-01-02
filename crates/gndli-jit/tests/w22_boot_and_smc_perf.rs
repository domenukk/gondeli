// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 22 performance & soundness regression tests:
//! - ARM SMC cooldown preventing compile storms on self-patching code while preserving bit-exact state.
//! - 32-bit LE `LoadRam` coalescing, `stmdb` `IntSub` chain folding, algebraic simplification, and
//!   32-bit wraparound (`0xffff_fffc`) Tier-0 replay.
//! - ARM/Thumb-2 single-vCPU paired `ldrex*` .. `[it <cc>;] strex*` (taken, skipped with
//!   `ExclusiveMonitor` + `IT` context restore, faulting store rollback, `!single_vcpu` fallback).
//! - Compile-time outgoing pre-linking, batched deferred Tier-1 incoming chaining, and immediate
//!   Tier-2 incoming chaining on promotion (`#1836`).
//! - Provably-no-op `PrivCheck` elision at EL1/EL2 vs EL0 trap and `explicit_mmu_mode` guard, plus
//!   `helper_call_other_inline` CoW `tlb_epoch` data-TLB invalidation.
//! - `CodePageTracker` 4 KiB `exec_tlb` vs hugepage `bypass_tlb` revalidation.
//! - `wasm_jit` shared epilogue, 4->8 zext fusion, fused cmp-branch, and 2-block latch loop.

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, MmuMode, Varnode};
use gndli_emu::{
    EmuExit, Emulator, EmulatorConfig, MemFaultKind, PagePerm, PhysReadCallback, PhysWriteCallback,
    UserOpContext, UserOpHandler, UserOpOutcome, VaAccess, VaTranslation, VaTranslator, Value,
};
use gndli_jit::{
    BranchTarget, JitConfig, JitEngine, OptBlock, OptDest, OptInst, OptInstKind, OptOp, OptOperand,
    TierPolicy, WasmCompileOptions, check_no_rwx, compile_opt_superblock_to_wasm,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);

const R0: u64 = 0;
const R1: u64 = 4;
const R2: u64 = 8;
const R3: u64 = 12;
const R4: u64 = 16;
const R5: u64 = 20;
const R6: u64 = 24;
const R7: u64 = 28;
const SP: u64 = 32;
const LR: u64 = 36;
const PC: u64 = 40;
const TMP_NG: u64 = 44;
const TMP_ZR: u64 = 45;
const TMP_CY: u64 = 46;
const TMP_OV: u64 = 47;
const SHIFT_CARRY: u64 = 48;
const NG: u64 = 49;
const ZR: u64 = 50;
const CY: u64 = 51;
const OV: u64 = 52;
const MULT_ADDR: u64 = 56;

const UOP_EXCL_ACCESS: u32 = 0;
const UOP_HAS_EXCL: u32 = 1;
const UOP_A64_PRIV: u32 = 2;
const UOP_COW_TRIGGER: u32 = 3;

const fn r(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: REG_SP,
        offset,
        size,
    }
}
const fn c(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST_SP,
        offset,
        size,
    }
}
const fn u(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: UNIQ_SP,
        offset,
        size,
    }
}
const fn ram4(offset: u64) -> Varnode {
    Varnode {
        space: RAM_SP,
        offset,
        size: 4,
    }
}
fn p(op: PcodeOp, output: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op,
        output,
        inputs,
        target_space: None,
        user_op: None,
    }
}
fn load_ram(dst: Varnode, ptr: Varnode) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::Load,
        output: Some(dst),
        inputs: vec![c(u64::from(RAM_SP.0), 4), ptr],
        target_space: Some(RAM_SP),
        user_op: None,
    }
}
fn store_ram(ptr: Varnode, val: Varnode) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::Store,
        output: None,
        inputs: vec![c(u64::from(RAM_SP.0), 4), ptr, val],
        target_space: Some(RAM_SP),
        user_op: None,
    }
}
fn uop_call(id: u32, out: Option<Varnode>, extra: Vec<Varnode>) -> PcodeInst {
    let mut inputs = vec![c(u64::from(id), 4)];
    inputs.extend(extra);
    PcodeInst {
        op: PcodeOp::CallOther,
        output: out,
        inputs,
        target_space: None,
        user_op: Some(UserOpId(id)),
    }
}

fn arm_isa() -> IsaInfo {
    let defs: Vec<RegisterDef> = [
        ("r0", R0, 4),
        ("r1", R1, 4),
        ("r2", R2, 4),
        ("r3", R3, 4),
        ("r4", R4, 4),
        ("r5", R5, 4),
        ("r6", R6, 4),
        ("r7", R7, 4),
        ("sp", SP, 4),
        ("lr", LR, 4),
        ("pc", PC, 4),
        ("tmpNG", TMP_NG, 1),
        ("tmpZR", TMP_ZR, 1),
        ("tmpCY", TMP_CY, 1),
        ("tmpOV", TMP_OV, 1),
        ("shift_carry", SHIFT_CARRY, 1),
        ("NG", NG, 1),
        ("ZR", ZR, 1),
        ("CY", CY, 1),
        ("OV", OV, 1),
        ("mult_addr", MULT_ADDR, 4),
    ]
    .into_iter()
    .map(|(name, offset, size)| RegisterDef {
        name: name.to_string(),
        offset,
        size,
    })
    .collect();
    let sp_def = |id, name: &str, kind, is_default| SpaceDef {
        id,
        name: name.to_string(),
        kind,
        addr_bytes: 4,
        wordsize: 1,
        is_default,
        big_endian: false,
    };
    IsaInfo {
        language_id: "w22-synth-arm:LE:32:v7".to_string(),
        arch: ArchId::Arm,
        endian: Endianness::Little,
        addr_bits: 32,
        spaces: vec![
            sp_def(CONST_SP, "const", AddressSpaceKind::Constant, false),
            sp_def(RAM_SP, "ram", AddressSpaceKind::Ram, true),
            sp_def(REG_SP, "register", AddressSpaceKind::Register, false),
            sp_def(UNIQ_SP, "unique", AddressSpaceKind::Unique, false),
        ],
        default_space: RAM_SP,
        const_space: CONST_SP,
        register_space: REG_SP,
        unique_space: UNIQ_SP,
        registers: RegisterMap::new(REG_SP, defs),
        context_fields: Vec::new(),
        user_ops: vec![
            "ExclusiveAccess".to_string(),
            "hasExclusiveAccess".to_string(),
            "__gndli_a64_priv_check".to_string(),
            "w22_cow_trigger".to_string(),
        ],
        program_counter: Some("pc".to_string()),
        stack_pointer: Some("sp".to_string()),
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        max_inst_len: 4,
        unique_base: 0x1000,
        unique_mask: 0,
    }
}

struct MiniArmDecoder {
    isa: IsaInfo,
}

impl Decoder for MiniArmDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.isa
    }
    fn spec_digest(&self) -> [u8; 32] {
        [0x22; 32]
    }
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        if bytes.len() < 4 {
            return Err(SleighError::NoMatch {
                addr,
                available: bytes.len(),
            });
        }
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let tag = (word >> 24) as u8;
        let a = ((word >> 16) & 0xff) as u64;
        let b = (word & 0xffff) as u64;
        let next_pc = addr.offset.wrapping_add(4);
        let mut next_context = ctx;
        let (mnemonic, ops) = match tag {
            0x01 => (
                "mov",
                vec![
                    p(PcodeOp::BoolAnd, Some(u(16, 1)), vec![c(1, 1), r(CY, 1)]),
                    p(
                        PcodeOp::BoolOr,
                        Some(r(SHIFT_CARRY, 1)),
                        vec![u(16, 1), c(0, 1)],
                    ),
                    p(PcodeOp::Copy, Some(r(a * 4, 4)), vec![c(b, 4)]),
                    p(
                        PcodeOp::IntSLess,
                        Some(r(TMP_NG, 1)),
                        vec![r(a * 4, 4), c(0, 4)],
                    ),
                    p(
                        PcodeOp::IntEqual,
                        Some(r(TMP_ZR, 1)),
                        vec![r(a * 4, 4), c(0, 4)],
                    ),
                    p(PcodeOp::Copy, Some(r(TMP_CY, 1)), vec![r(SHIFT_CARRY, 1)]),
                    p(PcodeOp::Copy, Some(r(TMP_OV, 1)), vec![r(OV, 1)]),
                ],
            ),
            0x02 => {
                let mut ops = vec![p(
                    PcodeOp::IntSub,
                    Some(r(MULT_ADDR, 4)),
                    vec![r(SP, 4), c(4, 4)],
                )];
                for reg_i in (0..6u64).rev() {
                    if reg_i < 5 {
                        ops.push(p(
                            PcodeOp::IntSub,
                            Some(r(MULT_ADDR, 4)),
                            vec![r(MULT_ADDR, 4), c(4, 4)],
                        ));
                    }
                    ops.push(p(PcodeOp::Copy, Some(u(0, 4)), vec![r(MULT_ADDR, 4)]));
                    ops.push(store_ram(u(0, 4), r(reg_i * 4, 4)));
                }
                ops.push(p(PcodeOp::Copy, Some(r(SP, 4)), vec![r(MULT_ADDR, 4)]));
                ("stmdb", ops)
            }
            0x03 => {
                let mut ops = vec![p(PcodeOp::Copy, Some(r(MULT_ADDR, 4)), vec![r(SP, 4)])];
                for reg_i in 0..6u64 {
                    ops.push(load_ram(r(reg_i * 4, 4), r(MULT_ADDR, 4)));
                    ops.push(p(
                        PcodeOp::IntAdd,
                        Some(r(MULT_ADDR, 4)),
                        vec![r(MULT_ADDR, 4), c(4, 4)],
                    ));
                }
                ops.push(p(PcodeOp::Copy, Some(r(SP, 4)), vec![r(MULT_ADDR, 4)]));
                ("ldmia", ops)
            }
            0x04 => (
                "cmp",
                vec![
                    p(PcodeOp::BoolAnd, Some(u(16, 1)), vec![c(1, 1), r(CY, 1)]),
                    p(
                        PcodeOp::BoolOr,
                        Some(r(SHIFT_CARRY, 1)),
                        vec![u(16, 1), c(0, 1)],
                    ),
                    p(
                        PcodeOp::IntLessEqual,
                        Some(r(TMP_CY, 1)),
                        vec![c(0, 4), r(a * 4, 4)],
                    ),
                    p(
                        PcodeOp::IntSBorrow,
                        Some(r(TMP_OV, 1)),
                        vec![r(a * 4, 4), c(0, 4)],
                    ),
                    p(PcodeOp::IntSub, Some(u(48, 4)), vec![r(a * 4, 4), c(0, 4)]),
                    p(
                        PcodeOp::IntSLess,
                        Some(r(TMP_NG, 1)),
                        vec![u(48, 4), c(0, 4)],
                    ),
                    p(
                        PcodeOp::IntEqual,
                        Some(r(TMP_ZR, 1)),
                        vec![u(48, 4), c(0, 4)],
                    ),
                    p(PcodeOp::Copy, Some(r(CY, 1)), vec![r(TMP_CY, 1)]),
                    p(PcodeOp::Copy, Some(r(ZR, 1)), vec![r(TMP_ZR, 1)]),
                    p(PcodeOp::Copy, Some(r(NG, 1)), vec![r(TMP_NG, 1)]),
                    p(PcodeOp::Copy, Some(r(OV, 1)), vec![r(TMP_OV, 1)]),
                ],
            ),
            0x05 => (
                "ldrex",
                vec![
                    p(PcodeOp::Copy, Some(u(0, 4)), vec![r(R0, 4)]),
                    uop_call(UOP_EXCL_ACCESS, None, vec![u(0, 4)]),
                    load_ram(r(R1, 4), u(0, 4)),
                ],
            ),
            0x06 => {
                next_context.words[0] = ctx.words[0] | 0x10;
                ("it", Vec::new())
            }
            0x07 => {
                next_context.words[0] = ctx.words[0] & !0x10;
                (
                    "strex.eq",
                    vec![
                        p(PcodeOp::BoolNegate, Some(u(4, 1)), vec![r(ZR, 1)]),
                        p(PcodeOp::CBranch, None, vec![ram4(next_pc), u(4, 1)]),
                        p(PcodeOp::Copy, Some(u(0, 4)), vec![r(R0, 4)]),
                        uop_call(UOP_HAS_EXCL, Some(u(8, 1)), vec![u(0, 4)]),
                        p(PcodeOp::Copy, Some(r(R3, 4)), vec![c(1, 4)]),
                        p(PcodeOp::BoolNegate, Some(u(12, 1)), vec![u(8, 1)]),
                        p(PcodeOp::CBranch, None, vec![ram4(next_pc), u(12, 1)]),
                        store_ram(u(0, 4), r(R4, 4)),
                        p(PcodeOp::Copy, Some(r(R3, 4)), vec![c(0, 4)]),
                    ],
                )
            }
            0x08 => (
                "adds",
                vec![
                    p(
                        PcodeOp::IntAdd,
                        Some(r(a * 4, 4)),
                        vec![r(a * 4, 4), c(b, 4)],
                    ),
                    p(
                        PcodeOp::IntEqual,
                        Some(r(ZR, 1)),
                        vec![r(a * 4, 4), c(0, 4)],
                    ),
                ],
            ),
            0x09 => (
                "subs",
                vec![
                    p(
                        PcodeOp::IntSub,
                        Some(r(a * 4, 4)),
                        vec![r(a * 4, 4), c(1, 4)],
                    ),
                    p(
                        PcodeOp::IntEqual,
                        Some(r(ZR, 1)),
                        vec![r(a * 4, 4), c(0, 4)],
                    ),
                ],
            ),
            0x0a => (
                "bne",
                vec![
                    p(PcodeOp::BoolNegate, Some(u(0, 1)), vec![r(ZR, 1)]),
                    p(PcodeOp::CBranch, None, vec![ram4(b), u(0, 1)]),
                ],
            ),
            0x0b => (
                "str",
                vec![
                    p(PcodeOp::IntAdd, Some(u(0, 4)), vec![r(R6, 4), c(0, 4)]),
                    store_ram(u(0, 4), r(a * 4, 4)),
                ],
            ),
            0x0c => (
                "bl",
                vec![
                    p(PcodeOp::Copy, Some(r(LR, 4)), vec![c(next_pc, 4)]),
                    p(PcodeOp::Branch, None, vec![ram4(b)]),
                ],
            ),
            0x0d => ("bx", vec![p(PcodeOp::BranchInd, None, vec![r(LR, 4)])]),
            0x0e => (
                "add",
                vec![p(
                    PcodeOp::IntAdd,
                    Some(r(a * 4, 4)),
                    vec![r(a * 4, 4), r(R0, 4)],
                )],
            ),
            0x0f => (
                "orr",
                vec![p(
                    PcodeOp::IntOr,
                    Some(r(a * 4, 4)),
                    vec![r(R7, 4), r(R5, 4)],
                )],
            ),
            0x10 => (
                "sys_priv",
                vec![
                    uop_call(UOP_A64_PRIV, None, vec![c(b, 8)]),
                    p(PcodeOp::IntAdd, Some(r(R0, 4)), vec![r(R0, 4), c(1, 4)]),
                ],
            ),
            0x11 => (
                "cow_trig",
                vec![uop_call(UOP_COW_TRIGGER, None, Vec::new())],
            ),
            0x12 => ("ldr", vec![load_ram(r(a * 4, 4), r(R6, 4))]),
            0x13 => (
                "cmp_r",
                vec![
                    p(PcodeOp::IntSub, Some(u(0, 4)), vec![r(R1, 4), r(R2, 4)]),
                    p(PcodeOp::IntEqual, Some(r(ZR, 1)), vec![u(0, 4), c(0, 4)]),
                ],
            ),
            0x14 => (
                "ldm2",
                vec![
                    p(PcodeOp::Copy, Some(r(MULT_ADDR, 4)), vec![r(R6, 4)]),
                    load_ram(r(R0, 4), r(MULT_ADDR, 4)),
                    p(
                        PcodeOp::IntAdd,
                        Some(r(MULT_ADDR, 4)),
                        vec![r(MULT_ADDR, 4), c(4, 4)],
                    ),
                    load_ram(r(R1, 4), r(MULT_ADDR, 4)),
                ],
            ),
            0x15 => ("b", vec![p(PcodeOp::Branch, None, vec![ram4(b)])]),
            // 0x16: Op u0 -> Copy u4, u0 -> LoadRam [u4] (Unique-chain fusion liveness regression)
            0x16 => (
                "ldr_uchain",
                vec![
                    p(PcodeOp::IntAdd, Some(u(0, 4)), vec![r(R6, 4), c(4, 4)]),
                    p(PcodeOp::Copy, Some(u(4, 4)), vec![u(0, 4)]),
                    load_ram(r(R0, 4), u(4, 4)),
                ],
            ),
            _ => ("halt", Vec::new()),
        };
        Ok(DecodedInst {
            addr,
            len: 4,
            mnemonic: mnemonic.to_string(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            context_commits: Vec::new(),
            next_context,
        })
    }
}

fn enc(tag: u8, a: u8, b: u16) -> u32 {
    (u32::from(tag) << 24) | (u32::from(a) << 16) | u32::from(b)
}

fn make_emu(code_base: u64, words: &[u32]) -> Emulator {
    let mut emu = Emulator::new(
        Arc::new(MiniArmDecoder { isa: arm_isa() }),
        EmulatorConfig::default(),
    );
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, code_base),
            0x4000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x2_0000),
            0x2000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map data");
    for (i, &w) in words.iter().enumerate() {
        emu.mmu_mut()
            .write_bytes(
                Address::new(RAM_SP, code_base + (i as u64) * 4),
                &w.to_le_bytes(),
            )
            .expect("write insn");
    }
    emu.set_pc(Address::new(RAM_SP, code_base));
    emu
}

fn read_u32_reg(emu: &Emulator, off: u64) -> u32 {
    let mut buf = [0u8; 4];
    emu.cpu().reg_file.read_raw(REG_SP, off, &mut buf);
    u32::from_le_bytes(buf)
}

fn write_u32_reg(emu: &mut Emulator, off: u64, val: u32) {
    emu.cpu_mut()
        .reg_file
        .write_raw(REG_SP, off, &val.to_le_bytes());
}

fn at_zero_word(emu: &mut Emulator) -> bool {
    let pc = emu.pc();
    let mut w = [0u8; 4];
    emu.mmu_mut().read_bytes(pc, &mut w).is_ok() && u32::from_le_bytes(w) == 0
}

fn run_tier0(emu: &mut Emulator, limit: u64) -> EmuExit {
    for _ in 0..limit {
        if at_zero_word(emu) {
            return EmuExit::Halted;
        }
        let ex = emu.step_insn();
        if !matches!(ex, EmuExit::StepLimit) {
            return ex;
        }
    }
    EmuExit::StepLimit
}

#[test]
fn arm_smc_cooldown_and_bitexact_self_patch() {
    let base = 0x1000u64;
    let prog = [
        enc(0x01, 4, 0),
        enc(0x01, 5, 300),
        enc(0x0f, 3, 0),
        enc(0x0b, 3, 0),
        enc(0x0c, 0, 0x2000),
        enc(0x0e, 4, 0),
        enc(0x09, 5, 0),
        enc(0x0a, 0, 0x1008),
        0u32,
    ];
    let smc_stub = [enc(0x01, 0, 1), enc(0x0d, 0, 0)];
    let setup = || {
        let mut emu = make_emu(base, &prog);
        for (i, &w) in smc_stub.iter().enumerate() {
            emu.mmu_mut()
                .write_bytes(
                    Address::new(RAM_SP, 0x2000 + (i as u64) * 4),
                    &w.to_le_bytes(),
                )
                .expect("write smc");
        }
        write_u32_reg(&mut emu, R6, 0x2000);
        write_u32_reg(&mut emu, R7, enc(0x01, 0, 0));
        emu
    };

    let mut emu0 = setup();
    assert_eq!(run_tier0(&mut emu0, 10_000), EmuExit::Halted);

    let mut emu_jit = setup();
    let cfg = JitConfig {
        enable_t1: false,
        enable_t2: cfg!(feature = "cranelift"),
        policy: TierPolicy::Deterministic {
            t1_threshold: u64::MAX,
            t2_threshold: 0,
        },
        ..JitConfig::default()
    };
    let mut eng = JitEngine::new(cfg).expect("jit");
    assert_eq!(
        eng.run(&mut emu_jit, emu0.icount()).expect("run"),
        EmuExit::StepLimit
    );
    assert_eq!(read_u32_reg(&emu_jit, R4), (1..=300u32).sum::<u32>());
    assert_eq!(emu_jit.icount(), emu0.icount());
    assert_eq!(emu_jit.cpu().arch_digest(), emu0.cpu().arch_digest());
    assert!(
        eng.stats().tier2_compiles < 20,
        "SMC cooldown failed: {}",
        eng.stats().tier2_compiles
    );
    assert!(check_no_rwx().is_empty());
}

#[test]
fn arm_push_pop_32bit_le_coalescing_algebra_and_u32_wrap_bitexact() {
    let base = 0x1000u64;
    let prog = [
        enc(0x01, 0, 0x1111),
        enc(0x01, 1, 0x2222),
        enc(0x01, 2, 0x3333),
        enc(0x01, 3, 0x4444),
        enc(0x01, 4, 0x5555),
        enc(0x01, 5, 0x6666),
        enc(0x02, 0, 0),
        enc(0x01, 0, 0),
        enc(0x01, 1, 0),
        enc(0x01, 2, 0),
        enc(0x01, 3, 0),
        enc(0x01, 4, 0),
        enc(0x01, 5, 0),
        enc(0x04, 0, 0),
        enc(0x03, 0, 0),
        enc(0x16, 0, 0),
        0u32,
    ];
    let init = || {
        let mut emu = make_emu(base, &prog);
        write_u32_reg(&mut emu, SP, 0x2_1000);
        write_u32_reg(&mut emu, R6, 0x2_0ff0);
        emu.mmu_mut()
            .write_bytes(
                Address::new(RAM_SP, 0x2_0ff4),
                &0x1357_2468u32.to_le_bytes(),
            )
            .expect("wr uchain");
        emu
    };
    let mut emu0 = init();
    assert_eq!(run_tier0(&mut emu0, 100), EmuExit::Halted);

    for (enable_t1, enable_t2) in [(true, false), (false, cfg!(feature = "cranelift"))] {
        if !enable_t1 && !enable_t2 {
            continue;
        }
        let mut emu = init();
        let cfg = JitConfig {
            enable_t1,
            enable_t2,
            policy: TierPolicy::Deterministic {
                t1_threshold: if enable_t1 { 0 } else { u64::MAX },
                t2_threshold: if enable_t2 { 0 } else { u64::MAX },
            },
            ..JitConfig::default()
        };
        let mut eng = JitEngine::new(cfg).expect("jit");
        eng.run(&mut emu, emu0.icount()).expect("run");
        assert_eq!(emu.cpu().arch_digest(), emu0.cpu().arch_digest());
        assert_eq!(read_u32_reg(&emu, R5), 0x6666);
        assert_eq!(read_u32_reg(&emu, SP), 0x2_1000);
    }

    let wrap_prog = [enc(0x14, 0, 0), 0u32];
    let setup_wrap = || {
        let mut emu = make_emu(base, &wrap_prog);
        emu.mmu_mut()
            .map_range(
                Address::new(RAM_SP, 0xffff_f000),
                0x1000,
                PagePerm::RW | PagePerm::INIT,
            )
            .expect("map top");
        emu.mmu_mut()
            .map_range(
                Address::new(RAM_SP, 0),
                0x1000,
                PagePerm::RW | PagePerm::INIT,
            )
            .expect("map zero");
        emu.mmu_mut()
            .write_bytes(
                Address::new(RAM_SP, 0xffff_fffc),
                &0xdead_beefu32.to_le_bytes(),
            )
            .expect("wr top");
        emu.mmu_mut()
            .write_bytes(Address::new(RAM_SP, 0), &0xcafe_babeu32.to_le_bytes())
            .expect("wr zero");
        write_u32_reg(&mut emu, R6, 0xffff_fffc);
        emu
    };
    let mut w0 = setup_wrap();
    assert_eq!(run_tier0(&mut w0, 10), EmuExit::Halted);
    let mut wj = setup_wrap();
    let cfg = JitConfig {
        enable_t1: true,
        enable_t2: false,
        policy: TierPolicy::Deterministic {
            t1_threshold: 0,
            t2_threshold: u64::MAX,
        },
        ..JitConfig::default()
    };
    let mut eng = JitEngine::new(cfg).expect("jit");
    eng.run(&mut wj, w0.icount()).expect("run wrap");
    assert_eq!(read_u32_reg(&wj, R0), 0xdead_beef);
    assert_eq!(read_u32_reg(&wj, R1), 0xcafe_babe);
    assert_eq!(wj.cpu().arch_digest(), w0.cpu().arch_digest());
}

#[test]
fn arm_thumb2_paired_ldrex_it_strex_bitexact() {
    let base = 0x1000u64;
    let prog = [
        enc(0x05, 0, 0),
        enc(0x13, 0, 0),
        enc(0x06, 0, 0),
        enc(0x07, 0, 0),
        enc(0x08, 5, 1),
        0u32,
    ];
    let make_case = |mem_val: u32, cmp_val: u32, ro_page: bool| {
        let mut emu = make_emu(base, &prog);
        emu.mmu_mut()
            .map_range(
                Address::new(RAM_SP, 0x3_0000),
                0x1000,
                PagePerm::RW | PagePerm::INIT,
            )
            .expect("map excl");
        emu.mmu_mut()
            .write_bytes(Address::new(RAM_SP, 0x3_0000), &mem_val.to_le_bytes())
            .expect("init excl");
        if ro_page {
            emu.mmu_mut()
                .protect_range(
                    Address::new(RAM_SP, 0x3_0000),
                    0x1000,
                    PagePerm::R | PagePerm::INIT,
                )
                .expect("protect ro");
        }
        write_u32_reg(&mut emu, R0, 0x3_0000);
        write_u32_reg(&mut emu, R2, cmp_val);
        write_u32_reg(&mut emu, R3, 0x77);
        write_u32_reg(&mut emu, R4, 0xabcd_1234);
        write_u32_reg(&mut emu, R5, 10);
        emu
    };

    for (mem_val, cmp_val, ro_page, single_vcpu) in [
        (42, 42, false, true),
        (42, 99, false, true),
        (42, 42, true, true),
        (42, 42, false, false),
    ] {
        let mut e0 = make_case(mem_val, cmp_val, ro_page);
        let ex0 = run_tier0(&mut e0, 20);
        let mut ej = make_case(mem_val, cmp_val, ro_page);
        let cfg = JitConfig {
            enable_t1: true,
            enable_t2: false,
            single_vcpu,
            policy: TierPolicy::Deterministic {
                t1_threshold: 0,
                t2_threshold: u64::MAX,
            },
            ..JitConfig::default()
        };
        let mut eng = JitEngine::new(cfg).expect("jit");
        let exj = if ro_page {
            eng.run(&mut ej, 20).expect("jit fault")
        } else {
            assert_eq!(
                eng.run(&mut ej, e0.icount()).expect("jit ok"),
                EmuExit::StepLimit
            );
            EmuExit::Halted
        };
        assert_eq!(
            exj, ex0,
            "case ({mem_val},{cmp_val},{ro_page},{single_vcpu})"
        );
        assert_eq!(ej.pc(), e0.pc());
        assert_eq!(ej.context(), e0.context());
        assert_eq!(ej.cpu().exclusive, e0.cpu().exclusive);
        assert_eq!(ej.cpu().arch_digest(), e0.cpu().arch_digest());
    }
}

#[test]
fn prelink_deferred_incoming_t2_promotion_and_t1_fast_tlb_bitexact() {
    let base = 0x1000u64;
    let prog = [
        enc(0x01, 5, 80),
        enc(0x01, 4, 0),
        enc(0x0b, 5, 0),
        enc(0x12, 0, 0),
        enc(0x0e, 4, 0),
        enc(0x15, 0, 0x1018),
        enc(0x09, 5, 0),
        enc(0x0a, 0, 0x1008),
        0u32,
    ];
    let init = || {
        let mut emu = make_emu(base, &prog);
        write_u32_reg(&mut emu, R6, 0x2_0100);
        emu
    };
    let mut e0 = init();
    assert_eq!(run_tier0(&mut e0, 2_000), EmuExit::Halted);

    let mut ej = init();
    let cfg = JitConfig {
        enable_t1: true,
        enable_t2: cfg!(feature = "cranelift"),
        enable_chaining: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: 0,
            t2_threshold: 32,
        },
        ..JitConfig::default()
    };
    let mut eng = JitEngine::new(cfg).expect("jit");
    eng.run(&mut ej, e0.icount()).expect("run");
    assert_eq!(ej.cpu().arch_digest(), e0.cpu().arch_digest());
    assert_eq!(read_u32_reg(&ej, R4), (1..=80u32).sum::<u32>());
    if cfg!(feature = "cranelift") {
        assert!(eng.stats().tier2_compiles >= 1);
    }
    assert!(check_no_rwx().is_empty());
}

struct PrivAndCowHandler {
    priv_calls: Arc<AtomicU64>,
    cow_page_va: u64,
}

impl UserOpHandler for PrivAndCowHandler {
    fn handle(
        &mut self,
        user_op: UserOpId,
        _name: &str,
        args: &[Value],
        _out_size: Option<u8>,
        ctx: &mut UserOpContext<'_>,
    ) -> Result<UserOpOutcome, EmuExit> {
        match user_op.0 {
            UOP_A64_PRIV => {
                self.priv_calls.fetch_add(1, Ordering::Relaxed);
                let min_el = args.first().map_or(0, |v| (v.as_u64() & 0xff) as u8);
                if ctx.mmu.current_mmu_mode().raw() < min_el {
                    return Err(EmuExit::HostTrap("el0_priv_trap".to_string()));
                }
                Ok(UserOpOutcome::Continue(None))
            }
            UOP_COW_TRIGGER => {
                ctx.mmu
                    .write_bytes(
                        Address::new(RAM_SP, self.cow_page_va),
                        &0x55aa_1234u32.to_le_bytes(),
                    )
                    .map_err(|e| EmuExit::HostTrap(format!("{e:?}")))?;
                ctx.mmu.flush_all_tlbs();
                Ok(UserOpOutcome::Continue(None))
            }
            _ => Ok(UserOpOutcome::Continue(None)),
        }
    }
}

#[test]
fn priv_check_elision_and_callother_cow_tlb_invalidation() {
    let base = 0x1000u64;
    let meta_el1 = 1u16 | (1u16 << 8);
    let priv_prog = [
        enc(0x10, 0, meta_el1),
        enc(0x10, 0, meta_el1),
        enc(0x0d, 0, 0),
        0u32,
    ];

    let run_priv = |mmu_mode: MmuMode, explicit_set: bool| {
        let calls = Arc::new(AtomicU64::new(0));
        let mut emu = make_emu(base, &priv_prog);
        write_u32_reg(&mut emu, LR, 0x100c);
        emu.set_mmu_mode(mmu_mode);
        emu.set_user_op_handler(Box::new(PrivAndCowHandler {
            priv_calls: Arc::clone(&calls),
            cow_page_va: 0x2_0000,
        }));
        let cfg = JitConfig {
            enable_t1: true,
            enable_t2: false,
            policy: TierPolicy::Deterministic {
                t1_threshold: 0,
                t2_threshold: u64::MAX,
            },
            ..JitConfig::default()
        };
        let mut eng = JitEngine::new(cfg).expect("jit");
        if explicit_set {
            eng.set_mmu_mode(mmu_mode);
        }
        let ex = eng.run(&mut emu, 3).expect("jit priv run");
        (ex, calls.load(Ordering::Relaxed), read_u32_reg(&emu, R0))
    };

    let (ex_el1, calls_el1, r0_el1) = run_priv(MmuMode::KERNEL, false);
    assert_eq!(ex_el1, EmuExit::StepLimit);
    assert_eq!(r0_el1, 2);
    assert_eq!(calls_el1, 0, "EL1-safe priv check must be elided on Tier-1");

    let (ex_el0, calls_el0, _) = run_priv(MmuMode::USER, false);
    assert!(matches!(ex_el0, EmuExit::HostTrap(ref s) if s == "el0_priv_trap"));
    assert_eq!(calls_el0, 1);

    let (ex_exp, calls_exp, r0_exp) = run_priv(MmuMode::KERNEL, true);
    assert_eq!(ex_exp, EmuExit::StepLimit);
    assert_eq!(r0_exp, 2);
    assert_eq!(
        calls_exp, 2,
        "explicit_mmu_mode must disable priv-check elision"
    );

    let cow_prog = [enc(0x12, 0, 0), enc(0x11, 0, 0), enc(0x12, 1, 0), 0u32];
    let mut emu = make_emu(base, &cow_prog);
    emu.mmu_mut()
        .write_bytes(
            Address::new(RAM_SP, 0x2_0000),
            &0x1111_2222u32.to_le_bytes(),
        )
        .expect("init cow");
    write_u32_reg(&mut emu, R6, 0x2_0000);
    emu.set_user_op_handler(Box::new(PrivAndCowHandler {
        priv_calls: Arc::new(AtomicU64::new(0)),
        cow_page_va: 0x2_0000,
    }));
    let cfg = JitConfig {
        enable_t1: true,
        enable_t2: false,
        policy: TierPolicy::Deterministic {
            t1_threshold: 0,
            t2_threshold: u64::MAX,
        },
        ..JitConfig::default()
    };
    let mut eng = JitEngine::new(cfg).expect("jit");
    eng.run(&mut emu, 3).expect("cow run");
    assert_eq!(read_u32_reg(&emu, R0), 0x1111_2222);
    assert_eq!(read_u32_reg(&emu, R1), 0x55aa_1234);
}

struct FlipHugeTranslator {
    remap_second: Arc<AtomicBool>,
    huge_mode: bool,
    phys_a: u64,
    phys_b: u64,
    va_base: u64,
}

impl VaTranslator for FlipHugeTranslator {
    fn is_enabled(&self) -> bool {
        true
    }
    fn translate(
        &self,
        _space: AddressSpaceId,
        va: u64,
        _access: VaAccess,
        _read_phys: PhysReadCallback<'_>,
        _write_phys: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        let page_size = if self.huge_mode {
            2 * 1024 * 1024
        } else {
            4096
        };
        let mask = page_size - 1;
        if (va & !mask) != (self.va_base & !mask) {
            return Err(MemFaultKind::Unmapped);
        }
        let pa_base = if self.remap_second.load(Ordering::Acquire) {
            self.phys_b
        } else {
            self.phys_a
        };
        Ok(VaTranslation {
            paddr: pa_base + (va & mask),
            writable: true,
            executable: true,
            page_size,
        })
    }
}

#[test]
fn code_paging_4kib_and_hugepage_revalidation() {
    for huge_mode in [false, true] {
        let va_base = 0x20_0000u64;
        let phys_a = 0x40_0000u64;
        let phys_b = 0x60_0000u64;
        let remap = Arc::new(AtomicBool::new(false));
        let mut emu = Emulator::new(
            Arc::new(MiniArmDecoder { isa: arm_isa() }),
            EmulatorConfig::default(),
        );
        for (pa, imm_v) in [(phys_a, 11u16), (phys_b, 99u16)] {
            emu.mmu_mut()
                .map_range(
                    Address::new(RAM_SP, pa),
                    0x1000,
                    PagePerm::RWX | PagePerm::INIT,
                )
                .expect("map phys");
            for (i, &w) in [enc(0x01, 0, imm_v), enc(0x15, 0, 0), 0u32]
                .iter()
                .enumerate()
            {
                emu.mmu_mut()
                    .write_bytes(Address::new(RAM_SP, pa + (i as u64) * 4), &w.to_le_bytes())
                    .expect("wr");
            }
        }
        emu.mmu_mut()
            .set_translator(Some(Arc::new(FlipHugeTranslator {
                remap_second: Arc::clone(&remap),
                huge_mode,
                phys_a,
                phys_b,
                va_base,
            })));
        emu.mmu_mut().set_paging_enabled(true);

        let cfg = JitConfig {
            enable_t1: true,
            enable_t2: false,
            policy: TierPolicy::Deterministic {
                t1_threshold: 0,
                t2_threshold: u64::MAX,
            },
            ..JitConfig::default()
        };
        let mut eng = JitEngine::new(cfg).expect("jit");

        emu.set_pc(Address::new(RAM_SP, va_base));
        eng.run(&mut emu, 1).expect("run 1");
        assert_eq!(read_u32_reg(&emu, R0), 11);

        emu.mmu_mut().flush_all_tlbs();
        assert_eq!(eng.flush_data_tlbs(&emu).expect("reval unchanged"), 0);

        remap.store(true, Ordering::Release);
        emu.mmu_mut().flush_all_tlbs();
        assert!(eng.flush_data_tlbs(&emu).expect("reval remapped") >= 1);
        emu.set_pc(Address::new(RAM_SP, va_base));
        eng.run(&mut emu, 1).expect("run 2");
        assert_eq!(read_u32_reg(&emu, R0), 99);
    }
}

#[test]
fn wasm_jit_shared_epilogue_and_latch_loop_compact_valid() {
    let mk_inst = |pc: u64, idx: u16, ops: Vec<OptOp>| OptInst {
        pc,
        fallthrough_pc: pc + 4,
        next_ctx_w0: 0,
        insn_index: idx,
        kind: OptInstKind::Ops {
            ops,
            undo_slots: Vec::new(),
            has_store: false,
            may_fault: false,
        },
    };
    let b0 = OptBlock {
        entry_pc: 0x1000,
        entry_ctx: ContextState::default(),
        fallthrough_pc: 0x1008,
        fallthrough_ctx_w0: 0,
        byte_len: 8,
        insts: vec![
            mk_inst(
                0x1000,
                0,
                vec![
                    OptOp::Alu {
                        op: PcodeOp::IntAdd,
                        dst: OptDest::Reg { offset: 0, size: 4 },
                        lhs: OptOperand::Reg { offset: 0, size: 4 },
                        rhs: Some(OptOperand::Const { value: 1, size: 4 }),
                    },
                    OptOp::Alu {
                        op: PcodeOp::IntZExt,
                        dst: OptDest::Reg { offset: 0, size: 8 },
                        lhs: OptOperand::Reg { offset: 0, size: 4 },
                        rhs: None,
                    },
                ],
            ),
            mk_inst(
                0x1004,
                1,
                vec![OptOp::Branch {
                    target: BranchTarget::ExternalPc(0x1008),
                }],
            ),
        ],
        direct_targets: vec![0x1008],
        has_compilable_prefix: true,
        min_regs_bytes: 64,
        min_unique_bytes: 32,
        raw_op_count: 3,
        opt_op_count: 3,
        addr_mask: u64::MAX,
    };
    let b1 = OptBlock {
        entry_pc: 0x1008,
        entry_ctx: ContextState::default(),
        fallthrough_pc: 0x1010,
        fallthrough_ctx_w0: 0,
        byte_len: 8,
        insts: vec![
            mk_inst(
                0x1008,
                0,
                vec![OptOp::Alu {
                    op: PcodeOp::IntSub,
                    dst: OptDest::Reg { offset: 8, size: 8 },
                    lhs: OptOperand::Reg { offset: 8, size: 8 },
                    rhs: Some(OptOperand::Const { value: 1, size: 8 }),
                }],
            ),
            mk_inst(
                0x100c,
                1,
                vec![
                    OptOp::Alu {
                        op: PcodeOp::IntNotEqual,
                        dst: OptDest::Unique { offset: 0, size: 1 },
                        lhs: OptOperand::Reg { offset: 8, size: 8 },
                        rhs: Some(OptOperand::Const { value: 0, size: 8 }),
                    },
                    OptOp::CBranch {
                        target: BranchTarget::ExternalPc(0x1000),
                        cond: OptOperand::Unique { offset: 0, size: 1 },
                    },
                ],
            ),
        ],
        direct_targets: vec![0x1000, 0x1010],
        has_compilable_prefix: true,
        min_regs_bytes: 64,
        min_unique_bytes: 32,
        raw_op_count: 3,
        opt_op_count: 3,
        addr_mask: u64::MAX,
    };
    let unit = compile_opt_superblock_to_wasm(&[b0, b1], WasmCompileOptions::fast())
        .expect("compile wasm superblock");
    assert!(unit.wasm_bytes.starts_with(b"\0asm\x01\0\0\0"));
    assert!(
        unit.wasm_bytes.len() < 4096,
        "compact wasm_jit output expected <4 KiB (got {} B)",
        unit.wasm_bytes.len()
    );
}
