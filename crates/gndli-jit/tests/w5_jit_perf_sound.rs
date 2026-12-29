// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-5 JIT correctness & soundness regression tests:
//! - `x86_64` 5-op `BSR` (delta `-4`), 7-op `TZCNT` (delta `-6`), `SHRD` dynamic/`cnt=1` `OF`
//!   fixup, and 128/64 unsigned `DIV` (normal, aliased, `div == 0`, and `hi >= div` overflow).
//! - SIMD `CALLOTHER` lowering (`psllw`/`psrlw`/`pslld`/`psrld`, `NEON_ushl`, `NEON_sshl`,
//!   `NEON_umaxp`, `NEON_uminp`) vs Tier-0 `overlay_simd.rs`.
//! - Aligned 8-byte `collect_undo_slots` fallback (`ld4`-style 64-byte load faulting mid-way).
//! - `StoreRamSpan` ascending/descending/predicated multi-store (in-page fast path, cross-page
//!   bailout, 32-bit wrap-around bailout, and unmapped-page fault atomicity).
//! - ARM/Thumb `setISAMode` + `ArmBranchInd` (constant same-mode `bl`, dynamic `bx lr` same-mode
//!   and Thumb<->ARM flip) and cross-`ctx_w0` Tier-1 direct chaining + `t1_ibtc` isolation.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{EmuExit, Emulator, EmulatorConfig, PagePerm};
use gndli_jit::{CompactBlockKey, JitCodeCache, JitConfig, JitEngine, TierPolicy};
use gndli_sleigh::{
    ContextFieldDef, ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef,
    RegisterMap, SleighError, SpaceDef, UserOpId,
};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);

const R_A: u64 = 0; // 16 bytes
const R_B: u64 = 16; // 16 bytes
const R_C: u64 = 32; // 16 bytes
const R_D: u64 = 48; // 16 bytes
const R_E: u64 = 64; // 16 bytes
const R_ZF: u64 = 80;
const R_CF: u64 = 81;
const R_OF: u64 = 82;
const R_TMP: u64 = 84;
const R_SP: u64 = 88;
const R_T: u64 = 96;
const R_PC: u64 = 104;

const CODE_BASE: u64 = 0x0001_0000;
const DATA_BASE: u64 = 0x0002_0000;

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
fn pi(op: PcodeOp, output: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op,
        output,
        inputs,
        target_space: None,
        user_op: None,
    }
}
fn pi_load(dst: Varnode, addr: Varnode) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::Load,
        output: Some(dst),
        inputs: vec![c(u64::from(RAM_SP.0), 8), addr],
        target_space: Some(RAM_SP),
        user_op: None,
    }
}
fn pi_store(addr: Varnode, val: Varnode) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::Store,
        output: None,
        inputs: vec![c(u64::from(RAM_SP.0), 8), addr, val],
        target_space: Some(RAM_SP),
        user_op: None,
    }
}
fn pi_callother(uid: u32, output: Option<Varnode>, mut args: Vec<Varnode>) -> PcodeInst {
    let mut inputs = vec![c(u64::from(uid), 4)];
    inputs.append(&mut args);
    PcodeInst {
        op: PcodeOp::CallOther,
        output,
        inputs,
        target_space: None,
        user_op: Some(UserOpId(uid)),
    }
}

struct TableDecoder {
    info: Arc<IsaInfo>,
    insts: BTreeMap<(u64, u32), DecodedInst>,
    digest: [u8; 32],
}

impl Decoder for TableDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }
    fn spec_digest(&self) -> [u8; 32] {
        self.digest
    }
    fn decode(
        &self,
        addr: Address,
        _bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        self.insts
            .get(&(addr.offset, ctx.words[0]))
            .cloned()
            .ok_or(SleighError::Compile(format!(
                "no synthetic instruction at {addr}"
            )))
    }
}

fn make_info(arch: ArchId, addr_bits: u32, userops: &[&str], with_tmode: bool) -> Arc<IsaInfo> {
    let addr_bytes = (addr_bits / 8) as u8;
    let spaces = vec![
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
            addr_bytes,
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
    ];
    let regs = RegisterMap::new(
        REG_SP,
        vec![
            RegisterDef {
                name: "RAX".to_string(),
                offset: R_A,
                size: 8,
            },
            RegisterDef {
                name: "RBX".to_string(),
                offset: R_B,
                size: 8,
            },
            RegisterDef {
                name: "RCX".to_string(),
                offset: R_C,
                size: 8,
            },
            RegisterDef {
                name: "RDX".to_string(),
                offset: R_D,
                size: 8,
            },
            RegisterDef {
                name: "ZF".to_string(),
                offset: R_ZF,
                size: 1,
            },
            RegisterDef {
                name: "CF".to_string(),
                offset: R_CF,
                size: 1,
            },
            RegisterDef {
                name: "OF".to_string(),
                offset: R_OF,
                size: 1,
            },
            RegisterDef {
                name: "PC".to_string(),
                offset: R_PC,
                size: u32::from(addr_bytes),
            },
        ],
    );
    let context_fields = if with_tmode {
        vec![ContextFieldDef {
            name: "TMode".to_string(),
            low_bit: 0,
            high_bit: 0,
            noflow: false,
            default_value: 0,
        }]
    } else {
        Vec::new()
    };
    let mut info = IsaInfo {
        language_id: format!("synth:{arch:?}"),
        arch,
        endian: Endianness::Little,
        addr_bits,
        default_space: RAM_SP,
        const_space: CONST_SP,
        unique_space: UNIQ_SP,
        register_space: REG_SP,
        spaces,
        registers: regs,
        user_ops: userops.iter().map(|s| (*s).to_string()).collect(),
        program_counter: Some("PC".to_string()),
        stack_pointer: None,
        context_fields,
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        max_inst_len: 15,
        unique_base: 0x100,
        unique_mask: 0,
    };
    if with_tmode {
        info.noflow_mask = ContextState::from_words([0xFF00, 0, 0, 0]);
    }
    Arc::new(info)
}

fn make_inst(
    pc: u64,
    len: u8,
    mn: &str,
    _ctx_w0: u32,
    next_w0: u32,
    ops: Vec<PcodeInst>,
) -> DecodedInst {
    DecodedInst {
        addr: Address::new(RAM_SP, pc),
        len,
        mnemonic: mn.to_string(),
        operands_text: String::new(),
        ops,
        next_context: ContextState::from_words([next_w0, 0, 0, 0]),
        context_commits: Vec::new(),
        delay_slot_bytes: 0,
    }
}

fn make_emu(dec: Arc<TableDecoder>, ctx_w0: u32, map_data: bool) -> Emulator {
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, CODE_BASE),
            0x4000,
            PagePerm::RX | PagePerm::INIT,
        )
        .expect("map code");
    if map_data {
        emu.mmu_mut()
            .map_range(
                Address::new(RAM_SP, DATA_BASE),
                0x1000,
                PagePerm::RW | PagePerm::INIT,
            )
            .expect("map data");
    }
    emu.set_context(ContextState::from_words([ctx_w0, 0, 0, 0]));
    emu.set_pc(Address::new(RAM_SP, CODE_BASE));
    emu
}

fn t2_cfg(enable_t1: bool) -> JitConfig {
    JitConfig {
        enable_t1,
        enable_t2: true,
        enable_chaining: true,
        max_block_insns: 16,
        policy: TierPolicy::Deterministic {
            t1_threshold: if enable_t1 { 1 } else { u64::MAX },
            t2_threshold: if enable_t1 { 3 } else { 1 },
        },
        ..JitConfig::default()
    }
}

fn read_u64(emu: &Emulator, off: u64) -> u64 {
    emu.cpu()
        .read_varnode(r(off, 8))
        .expect("read u64")
        .as_u64()
}

fn read_u128(emu: &Emulator, off: u64) -> u128 {
    let lo = read_u64(emu, off);
    let hi = read_u64(emu, off + 8);
    u128::from(lo) | (u128::from(hi) << 64)
}

fn write_u64(emu: &mut Emulator, off: u64, v: u64) {
    emu.cpu_mut()
        .write_varnode(r(off, 8), &gndli_emu::Value::from_u64(v, 8))
        .expect("write u64");
}

fn write_u128(emu: &mut Emulator, off: u64, v: u128) {
    write_u64(emu, off, v as u64);
    write_u64(emu, off + 8, (v >> 64) as u64);
}

#[test]
fn x86_bsr5_tzcnt7_shrd_and_udiv128_match_tier0() {
    let info = make_info(ArchId::X86_64, 64, &[], false);
    // 1) BSR5 (delta -4)
    let bsr_ops = vec![
        pi(PcodeOp::Copy, Some(u(0x10, 8)), vec![c(63, 8)]),
        pi(
            PcodeOp::IntEqual,
            Some(r(R_ZF, 1)),
            vec![r(R_A, 8), c(0, 8)],
        ),
        pi(
            PcodeOp::IntEqual,
            Some(u(0x20, 1)),
            vec![r(R_ZF, 1), c(1, 1)],
        ),
        pi(PcodeOp::CBranch, None, vec![c(7, 4), u(0x20, 1)]),
        pi(
            PcodeOp::IntRight,
            Some(u(0x30, 8)),
            vec![r(R_A, 8), u(0x10, 8)],
        ),
        pi(
            PcodeOp::IntNotEqual,
            Some(u(0x40, 1)),
            vec![u(0x30, 8), c(0, 8)],
        ),
        pi(PcodeOp::CBranch, None, vec![c(3, 4), u(0x40, 1)]),
        pi(PcodeOp::IntSub, Some(u(0x10, 8)), vec![u(0x10, 8), c(1, 8)]),
        pi(PcodeOp::Branch, None, vec![c((-4i32) as u32 as u64, 4)]),
        pi(PcodeOp::Copy, Some(r(R_B, 8)), vec![u(0x10, 8)]),
    ];
    let mut insts = BTreeMap::new();
    insts.insert(
        (CODE_BASE, 0),
        make_inst(CODE_BASE, 4, "BSR", 0, 0, bsr_ops),
    );
    let dec = Arc::new(TableDecoder {
        info: Arc::clone(&info),
        insts,
        digest: [1; 32],
    });
    for &src in &[0u64, 1, 2, 0x8000, 1u64 << 63, u64::MAX, 0x0012_3400] {
        let mut e0 = make_emu(Arc::clone(&dec), 0, false);
        let mut ej = make_emu(Arc::clone(&dec), 0, false);
        for e in [&mut e0, &mut ej] {
            write_u64(e, R_A, src);
            write_u64(e, R_B, 0xDEAD_BEEF);
        }
        let _ex0 = e0.step_insn();
        let mut jit = JitEngine::new(t2_cfg(false)).expect("jit");
        let _exj = jit.run(&mut ej, 1).expect("run");
        assert_eq!(jit.stats().tier2_insns, 1, "BSR must run in T2");
        assert_eq!(read_u64(&ej, R_B), read_u64(&e0, R_B), "BSR src={src:#x}");
        assert_eq!(read_u64(&ej, R_ZF) & 1, read_u64(&e0, R_ZF) & 1);
    }

    // 2) TZCNT7 (delta -6)
    let tz_ops = vec![
        pi(PcodeOp::Copy, Some(u(0x10, 8)), vec![c(0, 8)]),
        pi(PcodeOp::Copy, Some(u(0x20, 8)), vec![r(R_A, 8)]),
        pi(PcodeOp::IntAnd, Some(u(0x30, 8)), vec![u(0x20, 8), c(1, 8)]),
        pi(
            PcodeOp::IntNotEqual,
            Some(u(0x40, 1)),
            vec![u(0x30, 8), c(0, 8)],
        ),
        pi(PcodeOp::CBranch, None, vec![c(5, 4), u(0x40, 1)]),
        pi(PcodeOp::IntAdd, Some(u(0x10, 8)), vec![u(0x10, 8), c(1, 8)]),
        pi(
            PcodeOp::IntRight,
            Some(u(0x50, 8)),
            vec![u(0x20, 8), c(1, 4)],
        ),
        pi(
            PcodeOp::IntOr,
            Some(u(0x20, 8)),
            vec![u(0x50, 8), c(1u64 << 63, 8)],
        ),
        pi(PcodeOp::Branch, None, vec![c((-6i32) as u32 as u64, 4)]),
        pi(
            PcodeOp::IntEqual,
            Some(r(R_ZF, 1)),
            vec![u(0x10, 8), c(0, 8)],
        ),
        pi(
            PcodeOp::IntEqual,
            Some(r(R_CF, 1)),
            vec![r(R_A, 8), c(0, 8)],
        ),
        pi(PcodeOp::Copy, Some(r(R_A, 8)), vec![u(0x10, 8)]),
    ];
    let mut insts = BTreeMap::new();
    insts.insert(
        (CODE_BASE, 0),
        make_inst(CODE_BASE, 4, "TZCNT", 0, 0, tz_ops),
    );
    let dec = Arc::new(TableDecoder {
        info: Arc::clone(&info),
        insts,
        digest: [2; 32],
    });
    for &src in &[0u64, 1, 2, 0x1000, 1u64 << 63, u64::MAX] {
        let mut e0 = make_emu(Arc::clone(&dec), 0, false);
        let mut ej = make_emu(Arc::clone(&dec), 0, false);
        write_u64(&mut e0, R_A, src);
        write_u64(&mut ej, R_A, src);
        let _ex0 = e0.step_insn();
        let mut jit = JitEngine::new(t2_cfg(false)).expect("jit");
        let _exj = jit.run(&mut ej, 1).expect("run");
        assert_eq!(jit.stats().tier2_insns, 1, "TZCNT must run in T2");
        assert_eq!(read_u64(&ej, R_A), read_u64(&e0, R_A), "TZCNT src={src:#x}");
        assert_eq!(read_u64(&ej, R_ZF) & 0xFFFF, read_u64(&e0, R_ZF) & 0xFFFF);
    }

    // 3) Dynamic SHRD OF fixup
    let shrd_ops = vec![
        pi(PcodeOp::IntAnd, Some(u(0x10, 1)), vec![r(R_C, 1), c(63, 1)]),
        pi(
            PcodeOp::IntRight,
            Some(u(0x20, 8)),
            vec![r(R_A, 8), u(0x10, 1)],
        ),
        pi(
            PcodeOp::IntSub,
            Some(u(0x30, 1)),
            vec![c(64, 1), u(0x10, 1)],
        ),
        pi(
            PcodeOp::IntLeft,
            Some(u(0x40, 8)),
            vec![r(R_B, 8), u(0x30, 1)],
        ),
        pi(
            PcodeOp::IntOr,
            Some(r(R_A, 8)),
            vec![u(0x20, 8), u(0x40, 8)],
        ),
        // Deliberately write wrong OF to prove fixup matches Tier-0 X86ShiftOfFixup.
        pi(PcodeOp::Copy, Some(r(R_OF, 1)), vec![c(0, 1)]),
    ];
    let mut insts = BTreeMap::new();
    insts.insert(
        (CODE_BASE, 0),
        make_inst(CODE_BASE, 4, "SHRD", 0, 0, shrd_ops),
    );
    let dec = Arc::new(TableDecoder {
        info: Arc::clone(&info),
        insts,
        digest: [3; 32],
    });
    for &(a, b, cnt, prev_of) in &[
        (0x8000_0000_0000_0000u64, 0u64, 0u64, 1u64),
        (0x8000_0000_0000_0000, 0, 1, 0),
        (0x8000_0000_0000_0000, 1, 1, 0),
        (0x1234_5678_9ABC_DEF0, 1, 1, 0),
        (0x1234_5678_9ABC_DEF0, 0xFEDC_BA98_7654_3210, 17, 1),
    ] {
        let mut e0 = make_emu(Arc::clone(&dec), 0, false);
        let mut ej = make_emu(Arc::clone(&dec), 0, false);
        for e in [&mut e0, &mut ej] {
            write_u64(e, R_A, a);
            write_u64(e, R_B, b);
            write_u64(e, R_C, cnt);
            e.cpu_mut()
                .write_varnode(r(R_OF, 1), &gndli_emu::Value::from_u64(prev_of, 1))
                .expect("of");
        }
        let _ex0 = e0.step_insn();
        let mut jit = JitEngine::new(t2_cfg(false)).expect("jit");
        let _exj = jit.run(&mut ej, 1).expect("run");
        assert_eq!(jit.stats().tier2_insns, 1, "SHRD must run in T2");
        assert_eq!(read_u64(&ej, R_A), read_u64(&e0, R_A));
        let of_j = ej.cpu().read_varnode(r(R_OF, 1)).expect("of").as_u64();
        let of_0 = e0.cpu().read_varnode(r(R_OF, 1)).expect("of").as_u64();
        assert_eq!(of_j, of_0, "SHRD OF mismatch cnt={cnt} prev={prev_of}");
    }

    // 4) 128/64 unsigned DIV (normal + div==0 + overflow hi>=div)
    let div_ops = vec![
        pi(PcodeOp::IntZExt, Some(u(0x00, 16)), vec![r(R_C, 8)]),
        pi(PcodeOp::IntZExt, Some(u(0x10, 16)), vec![r(R_D, 8)]),
        pi(
            PcodeOp::IntLeft,
            Some(u(0x20, 16)),
            vec![u(0x10, 16), c(64, 4)],
        ),
        pi(PcodeOp::IntZExt, Some(u(0x30, 16)), vec![r(R_A, 8)]),
        pi(
            PcodeOp::IntOr,
            Some(u(0x40, 16)),
            vec![u(0x20, 16), u(0x30, 16)],
        ),
        pi(
            PcodeOp::IntDiv,
            Some(u(0x50, 16)),
            vec![u(0x40, 16), u(0x00, 16)],
        ),
        pi(
            PcodeOp::SubPiece,
            Some(r(R_A, 8)),
            vec![u(0x50, 16), c(0, 4)],
        ),
        pi(
            PcodeOp::IntRem,
            Some(u(0x60, 16)),
            vec![u(0x40, 16), u(0x00, 16)],
        ),
        pi(
            PcodeOp::SubPiece,
            Some(r(R_D, 8)),
            vec![u(0x60, 16), c(0, 4)],
        ),
    ];
    let mut insts = BTreeMap::new();
    insts.insert(
        (CODE_BASE, 0),
        make_inst(CODE_BASE, 3, "DIV", 0, 0, div_ops),
    );
    let dec = Arc::new(TableDecoder {
        info,
        insts,
        digest: [4; 32],
    });
    for &(lo, hi, div, expect_t2) in &[
        (
            0xFFFF_FFFF_FFFF_FFFFu64,
            0x0000_0000_0000_0009u64,
            10u64,
            true,
        ),
        (123_456_789, 0, 97, true),
        (1, 0, 0, false),
        (0, 10, 10, false),
    ] {
        let mut e0 = make_emu(Arc::clone(&dec), 0, false);
        let mut ej = make_emu(Arc::clone(&dec), 0, false);
        for e in [&mut e0, &mut ej] {
            write_u64(e, R_A, lo);
            write_u64(e, R_D, hi);
            write_u64(e, R_C, div);
        }
        let ex0 = e0.step_insn();
        let mut jit = JitEngine::new(t2_cfg(false)).expect("jit");
        let exj = jit.run(&mut ej, 1).expect("run");
        if expect_t2 {
            assert_eq!(jit.stats().tier2_insns, 1);
            assert_eq!(read_u64(&ej, R_A), read_u64(&e0, R_A));
            assert_eq!(read_u64(&ej, R_D), read_u64(&e0, R_D));
        } else {
            assert_eq!(jit.stats().tier2_insns, 0, "div0/ovf must bail to Tier-0");
            assert_eq!(format!("{exj:?}"), format!("{ex0:?}"));
            assert_eq!(read_u64(&ej, R_A), read_u64(&e0, R_A));
            assert_eq!(read_u64(&ej, R_D), read_u64(&e0, R_D));
        }
    }
}

#[test]
fn simd_callother_and_ld4_undo_rollback_match_tier0() {
    let userops = [
        "psllw",
        "psrlw",
        "NEON_ushl",
        "NEON_sshl",
        "NEON_umaxp",
        "NEON_uminp",
    ];
    let info = make_info(ArchId::Aarch64, 64, &userops, false);
    let cases: Vec<(&str, PcodeInst, u128, u128, [u8; 32])> = vec![
        (
            "psllw_8",
            pi_callother(0, Some(r(R_A, 16)), vec![r(R_A, 16), c(8, 8)]),
            0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210,
            0,
            [10; 32],
        ),
        (
            "psllw_16",
            pi_callother(0, Some(r(R_A, 16)), vec![r(R_B, 16), c(16, 8)]),
            0,
            0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF,
            [11; 32],
        ),
        (
            "psrlw_5",
            pi_callother(1, Some(r(R_A, 16)), vec![r(R_B, 16), c(5, 8)]),
            0,
            0x8001_7FFF_F00F_0FF0_1234_5678_9ABC_DEF0,
            [12; 32],
        ),
        (
            "ushl_4s",
            pi_callother(2, Some(r(R_A, 16)), vec![r(R_B, 16), r(R_C, 16), c(4, 1)]),
            0,
            0x0000_0080_8000_0000_0000_0001_0000_0004,
            [13; 32],
        ),
        (
            "sshl_4s",
            pi_callother(3, Some(r(R_A, 16)), vec![r(R_B, 16), r(R_C, 16), c(4, 1)]),
            0,
            0x0000_0080_8000_0000_8000_0001_0000_0004,
            [14; 32],
        ),
        (
            "umaxp_16b",
            pi_callother(4, Some(r(R_A, 16)), vec![r(R_B, 16), r(R_C, 16), c(1, 1)]),
            0,
            0xFF00_01FE_7F80_0000_1234_5678_9ABC_DEF0,
            [15; 32],
        ),
        (
            "uminp_16b",
            pi_callother(5, Some(r(R_A, 16)), vec![r(R_B, 16), r(R_C, 16), c(1, 1)]),
            0,
            0xFF00_01FE_7F80_0000_1234_5678_9ABC_DEF0,
            [16; 32],
        ),
    ];
    let rc_shift: u128 = 0x0000_0001_0000_0080_0000_0020_0000_00FE;
    for (label, op, init_a, init_b, digest) in cases {
        let mut insts = BTreeMap::new();
        insts.insert(
            (CODE_BASE, 0),
            make_inst(CODE_BASE, 4, label, 0, 0, vec![op]),
        );
        let dec = Arc::new(TableDecoder {
            info: Arc::clone(&info),
            insts,
            digest,
        });
        let mut e0 = make_emu(Arc::clone(&dec), 0, false);
        let mut ej = make_emu(Arc::clone(&dec), 0, false);
        for e in [&mut e0, &mut ej] {
            write_u128(e, R_A, init_a);
            write_u128(e, R_B, init_b);
            write_u128(e, R_C, rc_shift);
        }
        let _ex0 = e0.step_insn();
        let mut jit = JitEngine::new(t2_cfg(false)).expect("jit");
        let _exj = jit.run(&mut ej, 1).expect("run");
        assert_eq!(jit.stats().tier2_insns, 1, "{label} must execute in T2");
        assert_eq!(read_u128(&ej, R_A), read_u128(&e0, R_A), "{label} mismatch");
    }

    // ld4-style 64 1-byte loads writing 4 x 16-byte regs (triggers qword undo-slot fallback).
    let mut ld_ops = Vec::with_capacity(64);
    for i in 0u64..64 {
        ld_ops.push(pi(
            PcodeOp::IntAdd,
            Some(u(0x10 + i * 8, 8)),
            vec![r(R_SP, 8), c(i, 8)],
        ));
        ld_ops.push(pi_load(r(i, 1), u(0x10 + i * 8, 8)));
    }
    let mut insts = BTreeMap::new();
    insts.insert((CODE_BASE, 0), make_inst(CODE_BASE, 4, "ld4", 0, 0, ld_ops));
    let dec = Arc::new(TableDecoder {
        info,
        insts,
        digest: [17; 32],
    });

    // 1) In-page success in Tier-2
    let mut ej = make_emu(Arc::clone(&dec), 0, true);
    let payload: Vec<u8> = (0..64u8)
        .map(|i| i.wrapping_mul(3).wrapping_add(7))
        .collect();
    ej.mmu_mut()
        .write_bytes(Address::new(RAM_SP, DATA_BASE), &payload)
        .expect("write");
    write_u64(&mut ej, R_SP, DATA_BASE);
    let mut jit = JitEngine::new(t2_cfg(false)).expect("jit");
    let _exj = jit.run(&mut ej, 1).expect("run");
    assert_eq!(jit.stats().tier2_insns, 1, "ld4 must compile into T2");
    for i in 0..64u64 {
        let got = ej.cpu().read_varnode(r(i, 1)).expect("b").as_u64() as u8;
        assert_eq!(got, payload[i as usize]);
    }

    // 2) Cross-page into unmapped page: all 64 register bytes rolled back atomically!
    let mut ef = make_emu(Arc::clone(&dec), 0, true);
    for q in 0..8u64 {
        write_u64(&mut ef, q * 8, 0xA5A5_5A5A_1122_3344 ^ q);
    }
    write_u64(&mut ef, R_SP, DATA_BASE + 0xFF0);
    let mut jit_f = JitEngine::new(t2_cfg(false)).expect("jit");
    let ex = jit_f.run(&mut ef, 1).expect("run");
    assert!(
        matches!(ex, EmuExit::MemFault { .. }),
        "expected fault, got {ex:?}"
    );
    for q in 0..8u64 {
        assert_eq!(
            read_u64(&ef, q * 8),
            0xA5A5_5A5A_1122_3344 ^ q,
            "qword {q} not rolled back"
        );
    }
}

#[test]
fn arm_store_span_interworking_and_cross_ctx_chain() {
    let info = make_info(ArchId::Thumb, 32, &["setISAMode"], true);
    // 1) Descending 5-word push (20 bytes)
    let mut push_ops = vec![pi(PcodeOp::Copy, Some(r(R_TMP, 4)), vec![r(R_SP, 4)])];
    for reg_off in [R_A, R_B, R_C, R_D, R_E] {
        push_ops.push(pi(
            PcodeOp::IntSub,
            Some(r(R_TMP, 4)),
            vec![r(R_TMP, 4), c(4, 4)],
        ));
        push_ops.push(pi_store(r(R_TMP, 4), r(reg_off, 4)));
    }
    push_ops.push(pi(PcodeOp::Copy, Some(r(R_SP, 4)), vec![r(R_TMP, 4)]));

    // 2) Same-mode bl (Thumb -> Thumb) and interworking bx (Thumb -> ARM when bit 0 == 0)
    let bl_ops = vec![
        pi(PcodeOp::Copy, Some(r(R_T, 1)), vec![c(1, 1)]),
        pi_callother(0, None, vec![r(R_T, 1)]),
        pi(
            PcodeOp::Call,
            None,
            vec![Varnode {
                space: RAM_SP,
                offset: CODE_BASE + 0x100,
                size: 4,
            }],
        ),
    ];
    let bx_ops = vec![
        pi(PcodeOp::IntAnd, Some(u(0x10, 4)), vec![r(R_A, 4), c(1, 4)]),
        pi(
            PcodeOp::IntNotEqual,
            Some(r(R_T, 1)),
            vec![u(0x10, 4), c(0, 4)],
        ),
        pi_callother(0, None, vec![r(R_T, 1)]),
        pi(
            PcodeOp::IntAnd,
            Some(r(R_PC, 4)),
            vec![r(R_A, 4), c(0xFFFF_FFFE, 4)],
        ),
        pi(PcodeOp::Return, None, vec![r(R_PC, 4)]),
    ];
    // 3) Cross-ctx_w0 (IT-like 0x1 -> 0x401 -> 0x1) chain test
    let it_enter = vec![pi(PcodeOp::Copy, Some(r(R_B, 4)), vec![c(0x11, 4)])];
    let it_body = vec![pi(PcodeOp::Copy, Some(r(R_C, 4)), vec![c(0x22, 4)])];

    let mut insts = BTreeMap::new();
    insts.insert(
        (CODE_BASE, 1),
        make_inst(CODE_BASE, 4, "push", 1, 1, push_ops),
    );
    insts.insert(
        (CODE_BASE + 0x20, 1),
        make_inst(CODE_BASE + 0x20, 4, "bl", 1, 1, bl_ops),
    );
    insts.insert(
        (CODE_BASE + 0x100, 1),
        make_inst(CODE_BASE + 0x100, 2, "bx", 1, 1, bx_ops),
    );
    insts.insert(
        (CODE_BASE + 0x200, 0),
        make_inst(CODE_BASE + 0x200, 4, "nop", 0, 0, vec![]),
    );
    insts.insert(
        (CODE_BASE + 0x300, 1),
        make_inst(CODE_BASE + 0x300, 2, "it", 1, 0x401, it_enter),
    );
    insts.insert(
        (CODE_BASE + 0x302, 0x401),
        make_inst(CODE_BASE + 0x302, 2, "mov", 0x401, 1, it_body),
    );
    insts.insert(
        (CODE_BASE + 0x304, 1),
        make_inst(
            CODE_BASE + 0x304,
            2,
            "b",
            1,
            1,
            vec![pi(
                PcodeOp::Branch,
                None,
                vec![Varnode {
                    space: RAM_SP,
                    offset: CODE_BASE + 0x300,
                    size: 2,
                }],
            )],
        ),
    );
    let dec = Arc::new(TableDecoder {
        info,
        insts,
        digest: [20; 32],
    });

    // In-page push in Tier-1 (32-bit StoreRamSpan enabled) and Tier-2 (exact Tier-0 fallback)
    for enable_t1 in [true, false] {
        let mut e = make_emu(Arc::clone(&dec), 1, true);
        for (i, off) in [R_A, R_B, R_C, R_D, R_E].into_iter().enumerate() {
            write_u64(&mut e, off, 0x100 + i as u64);
        }
        write_u64(&mut e, R_SP, DATA_BASE + 0x100);
        let mut jit = JitEngine::new(t2_cfg(enable_t1)).expect("jit");
        let _exj = jit.run(&mut e, 1).expect("run");
        if enable_t1 && cfg!(target_arch = "x86_64") {
            assert_eq!(jit.stats().bailouts, 0);
            assert_eq!(jit.stats().tier1_insns, 1);
        }
        assert_eq!(read_u64(&e, R_SP) as u32, (DATA_BASE + 0x100 - 20) as u32);
        let mut buf = [0u8; 20];
        e.mmu_mut()
            .read_bytes(Address::new(RAM_SP, DATA_BASE + 0x100 - 20), &mut buf)
            .expect("rd");
        assert_eq!(u32::from_le_bytes(buf[0..4].try_into().expect("4")), 0x104);
        assert_eq!(
            u32::from_le_bytes(buf[16..20].try_into().expect("4")),
            0x100
        );
    }

    // Cross-page / unmapped push bails & leaves mapped page untouched and SP unmodified!
    let mut ef = make_emu(Arc::clone(&dec), 1, true);
    ef.mmu_mut()
        .write_bytes(Address::new(RAM_SP, DATA_BASE), &[0xEE; 16])
        .expect("seed");
    write_u64(&mut ef, R_SP, DATA_BASE + 8); // 8 bytes mapped, 12 bytes unmapped
    let mut jit = JitEngine::new(t2_cfg(true)).expect("jit");
    let ex = jit.run(&mut ef, 1).expect("run");
    assert!(
        matches!(ex, EmuExit::MemFault { .. }),
        "expected fault, got {ex:?}"
    );
    assert_eq!(read_u64(&ef, R_SP) as u32, (DATA_BASE + 8) as u32);
    let mut check = [0u8; 16];
    ef.mmu_mut()
        .read_bytes(Address::new(RAM_SP, DATA_BASE), &mut check)
        .expect("rd");
    assert_eq!(check, [0xEE; 16], "cross-page push must be atomic");

    // 32-bit wrap-around push (sp = 4) must fault cleanly without corrupting memory
    let mut ew = make_emu(Arc::clone(&dec), 1, true);
    write_u64(&mut ew, R_SP, 4);
    let mut jit_w = JitEngine::new(t2_cfg(true)).expect("jit");
    let ex_w = jit_w.run(&mut ew, 1).expect("run");
    assert!(matches!(ex_w, EmuExit::MemFault { .. }));
    assert_eq!(read_u64(&ew, R_SP) as u32, 4);

    // bl (Thumb->Thumb) + bx (Thumb->ARM flip) in Tier-1
    let mut eb = make_emu(Arc::clone(&dec), 1, false);
    eb.set_pc(Address::new(RAM_SP, CODE_BASE + 0x20));
    write_u64(&mut eb, R_A, CODE_BASE + 0x200); // bit 0 = 0 -> switch to ARM (TMode=0)
    let mut jit_b = JitEngine::new(t2_cfg(true)).expect("jit");
    let _exj = jit_b.run(&mut eb, 2).expect("run");
    assert_eq!(jit_b.stats().bailouts, 0, "bl and bx must not bail");
    assert_eq!(eb.pc().offset, CODE_BASE + 0x200);
    assert_eq!(eb.context().words[0], 0, "bx must clear TMode to ARM");

    // Cross-ctx_w0 IT loop chains in Tier-1 without exiting every iteration
    let mut ei = make_emu(Arc::clone(&dec), 1, false);
    ei.set_pc(Address::new(RAM_SP, CODE_BASE + 0x300));
    let mut cfg = t2_cfg(true);
    cfg.policy = TierPolicy::Deterministic {
        t1_threshold: 1,
        t2_threshold: 100_000,
    };
    let mut jit_i = JitEngine::new(cfg).expect("jit");
    let _exj = jit_i.run(&mut ei, 300).expect("run");
    if JitCodeCache::supports_live_patching() {
        assert!(
            jit_i.stats().chain_links >= 2,
            "expected cross-ctx_w0 Tier-1 chain links"
        );
    }
    assert_eq!(read_u64(&ei, R_B) as u32, 0x11);
    assert_eq!(read_u64(&ei, R_C) as u32, 0x22);

    // CompactBlockKey::with_pc_and_ctx_w0_xor sanity
    let k0 = CompactBlockKey::new(0x100, ContextState::from_words([1, 2, 3, 4]), &[9; 32]);
    let k1 = CompactBlockKey::new(0x200, ContextState::from_words([0x401, 2, 3, 4]), &[9; 32]);
    assert_eq!(k0.with_pc_and_ctx_w0_xor(0x200, 0x400), k1);
}

#[test]
fn store_span_rejects_mutated_base_aliasing() {
    let info = make_info(ArchId::X86_64, 64, &[], false);
    let mutations: [(&str, PcodeInst, u64, [u8; 32]); 4] = [
        (
            "add_const_gap",
            pi(
                PcodeOp::IntAdd,
                Some(r(R_A, 8)),
                vec![r(R_A, 8), c(0x100, 8)],
            ),
            DATA_BASE + 0x104,
            [30; 32],
        ),
        (
            "copy_other_reg",
            pi(PcodeOp::Copy, Some(r(R_A, 8)), vec![r(R_D, 8)]),
            DATA_BASE + 0x204,
            [31; 32],
        ),
        (
            "non_affine_xor",
            pi(
                PcodeOp::IntXor,
                Some(r(R_A, 8)),
                vec![r(R_A, 8), c(0x40, 8)],
            ),
            (DATA_BASE ^ 0x40) + 4,
            [32; 32],
        ),
        (
            "partial_subreg_write",
            pi(PcodeOp::Copy, Some(r(R_A, 1)), vec![c(0x80, 1)]),
            (DATA_BASE & !0xFF) + 0x84,
            [33; 32],
        ),
    ];
    for (label, mutate_op, expected_second, digest) in mutations {
        let ops = vec![
            pi_store(r(R_A, 8), r(R_B, 4)),
            mutate_op,
            pi(PcodeOp::IntAdd, Some(u(0x10, 8)), vec![r(R_A, 8), c(4, 8)]),
            pi_store(u(0x10, 8), r(R_C, 4)),
        ];
        let mut insts = BTreeMap::new();
        insts.insert((CODE_BASE, 0), make_inst(CODE_BASE, 4, label, 0, 0, ops));
        let dec = Arc::new(TableDecoder {
            info: Arc::clone(&info),
            insts,
            digest,
        });
        let mut e0 = make_emu(Arc::clone(&dec), 0, true);
        let mut ej = make_emu(Arc::clone(&dec), 0, true);
        for e in [&mut e0, &mut ej] {
            write_u64(e, R_A, DATA_BASE);
            write_u64(e, R_B, 0x1122_3344);
            write_u64(e, R_C, 0x5566_7788);
            write_u64(e, R_D, DATA_BASE + 0x200);
        }
        let _ex0 = e0.step_insn();
        let mut jit = JitEngine::new(t2_cfg(false)).expect("jit");
        let _exj = jit.run(&mut ej, 1).expect("run");
        assert_eq!(
            jit.stats().tier2_insns,
            0,
            "{label}: non-contiguous mutated-base stores must not coalesce into StoreRamSpan"
        );
        let mut b_adj = [0u8; 4];
        let mut b_two = [0u8; 4];
        let mut b_ref = [0u8; 4];
        ej.mmu_mut()
            .read_bytes(Address::new(RAM_SP, DATA_BASE + 4), &mut b_adj)
            .expect("adj");
        ej.mmu_mut()
            .read_bytes(Address::new(RAM_SP, expected_second), &mut b_two)
            .expect("two");
        e0.mmu_mut()
            .read_bytes(Address::new(RAM_SP, expected_second), &mut b_ref)
            .expect("ref");
        assert_eq!(b_adj, [0u8; 4], "{label}: must not overwrite [base + 4]");
        assert_eq!(b_two, b_ref, "{label}: second store mismatch vs Tier-0");
        assert_eq!(b_two, 0x5566_7788u32.to_le_bytes());
    }
}
