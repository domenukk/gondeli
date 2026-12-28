// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-10 `gndli-jit` regression tests covering:
//! - 2-way set-associative IBTC eliminating 2-target same-set ping-pong collisions (and staying
//!   sound across `T1 -> T2` promotion / `evict_rx`),
//! - straight-line `Unique` sub-slice forwarding (`u:8` -> `u:4` and partial-overwrite kill),
//! - SWAR coalescing (`psrlw`/`psllw` constant shifts, `cmeq` byte-equality, `shrn` even-byte
//!   narrow, `packuswb` unsigned saturation across boundary `i16` values, and post-increment
//!   `ld1`-style 16-byte load coalescing),
//! - `emit_tag_range_hit` rejecting unmapped page 0 against `TLB_INVALID_TAG` (`u64::MAX`) and
//!   handling unaligned in-page + cross-page accesses,
//! - prologue-only `write_through` pinned buckets preserving exact state on loop exit and fault,
//! - `wasm_jit` local pinning determinism and overlapping sub-register handling.

#![forbid(unsafe_code)]
#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_core::{
    Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, MmuMode, ShadowTagMode, Varnode,
};
use gndli_emu::{
    EmuExit, Emulator, EmulatorConfig, MemFaultKind, PagePerm, PhysReadCallback, PhysWriteCallback,
    VaAccess, VaTranslation, VaTranslator, mte_tag_ptr,
};
use gndli_jit::{JitConfig, JitEngine, TierPolicy, WasmCompileOptions, compile_block_for_host};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);

const R0: u64 = 0;
const R1: u64 = 8;
const R2: u64 = 16;
const R3: u64 = 24;
const V0: u64 = 0x100;
const V1: u64 = 0x120;
const V2: u64 = 0x140;
const R_PC: u64 = 0x200;

const fn c(val: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST_SP,
        offset: val,
        size,
    }
}

const fn rv(off: u64, size: u32) -> Varnode {
    Varnode {
        space: REG_SP,
        offset: off,
        size,
    }
}

const fn uv(off: u64, size: u32) -> Varnode {
    Varnode {
        space: UNIQ_SP,
        offset: off,
        size,
    }
}

const fn ram_vn(off: u64) -> Varnode {
    Varnode {
        space: RAM_SP,
        offset: off,
        size: 8,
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

fn load_pi(dst: Varnode, addr: Varnode) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::Load,
        output: Some(dst),
        inputs: vec![c(0, 8), addr],
        target_space: Some(RAM_SP),
        user_op: None,
    }
}

fn make_isa() -> IsaInfo {
    let regs = vec![
        RegisterDef {
            name: "r0".to_string(),
            offset: R0,
            size: 8,
        },
        RegisterDef {
            name: "r1".to_string(),
            offset: R1,
            size: 8,
        },
        RegisterDef {
            name: "r2".to_string(),
            offset: R2,
            size: 8,
        },
        RegisterDef {
            name: "r3".to_string(),
            offset: R3,
            size: 8,
        },
        RegisterDef {
            name: "v0_lo".to_string(),
            offset: V0,
            size: 8,
        },
        RegisterDef {
            name: "v0_hi".to_string(),
            offset: V0 + 8,
            size: 8,
        },
        RegisterDef {
            name: "v1_lo".to_string(),
            offset: V1,
            size: 8,
        },
        RegisterDef {
            name: "v1_hi".to_string(),
            offset: V1 + 8,
            size: 8,
        },
        RegisterDef {
            name: "v2_lo".to_string(),
            offset: V2,
            size: 8,
        },
        RegisterDef {
            name: "v2_hi".to_string(),
            offset: V2 + 8,
            size: 8,
        },
        RegisterDef {
            name: "pc".to_string(),
            offset: R_PC,
            size: 8,
        },
    ];
    IsaInfo {
        language_id: "tinyw10:LE:64:default".to_string(),
        arch: ArchId::Custom(0x5731_304a),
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
        unique_base: 0x1000,
        unique_mask: 0,
        max_inst_len: 4,
        registers: RegisterMap::new(REG_SP, regs),
        user_ops: Vec::new(),
        context_fields: Vec::new(),
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        program_counter: Some("pc".to_string()),
        stack_pointer: None,
    }
}

struct MapDecoder {
    isa: IsaInfo,
    prog: BTreeMap<u64, Vec<PcodeInst>>,
}

impl Decoder for MapDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.isa
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0xa5; 32]
    }

    fn decode(
        &self,
        addr: Address,
        _bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let ops = self
            .prog
            .get(&addr.offset)
            .cloned()
            .ok_or_else(|| SleighError::Decode {
                addr,
                detail: "unmapped test pc".to_string(),
            })?;
        Ok(DecodedInst {
            addr,
            len: 4,
            mnemonic: "OP".to_string(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

fn make_emu(prog: BTreeMap<u64, Vec<PcodeInst>>, pages: &[(u64, u64, PagePerm)]) -> Emulator {
    let dec = Arc::new(MapDecoder {
        isa: make_isa(),
        prog,
    });
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    for &(base, len, perm) in pages {
        emu.mmu_mut()
            .map_range(Address::new(RAM_SP, base), len, perm | PagePerm::INIT)
            .expect("map");
    }
    emu
}

fn pure_t2_cfg() -> JitConfig {
    JitConfig {
        enable_t1: false,
        enable_t2: true,
        enable_chaining: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: u64::MAX,
            t2_threshold: 0,
        },
        ..JitConfig::default()
    }
}

fn run_parity(
    prog: BTreeMap<u64, Vec<PcodeInst>>,
    pages: &[(u64, u64, PagePerm)],
    init: impl Fn(&mut Emulator),
    steps: u64,
    cfg: JitConfig,
) -> (Emulator, JitEngine) {
    let mut t0 = make_emu(prog.clone(), pages);
    let mut tj = make_emu(prog, pages);
    init(&mut t0);
    init(&mut tj);
    let ex0 = t0.run(steps);
    let mut jit = JitEngine::new(cfg).expect("jit");
    let exj = jit.run(&mut tj, steps).expect("run");
    assert_eq!(exj, ex0, "exit mismatch");
    assert_eq!(tj.pc(), t0.pc(), "pc mismatch");
    assert_eq!(tj.icount(), t0.icount(), "icount mismatch");
    for name in [
        "r0", "r1", "r2", "r3", "v0_lo", "v0_hi", "v1_lo", "v1_hi", "v2_lo", "v2_hi",
    ] {
        assert_eq!(
            tj.get_reg(name).expect(name),
            t0.get_reg(name).expect(name),
            "reg {name} mismatch"
        );
    }
    (tj, jit)
}

#[test]
fn ibtc_two_way_avoids_ping_pong_on_colliding_pcs() {
    // `0x400ae0` and `0x410ec0` collide in `(pc ^ (pc >> 11)) & 1023 == 737` (the exact AArch64
    // `qsort` `cmp_rec` vs `__memcpy_generic` collision).
    let pc_a = 0x400ae0u64;
    let pc_b = 0x410ec0u64;
    assert_eq!((pc_a ^ (pc_a >> 11)) & 1023, (pc_b ^ (pc_b >> 11)) & 1023);
    let mut prog = BTreeMap::new();
    // A: r0 += 1; r1 -= 1; r2 = (r1 == 0) ? 0x400af0 : pc_b; jmp *r2
    prog.insert(
        pc_a,
        vec![
            pi(PcodeOp::IntAdd, Some(rv(R0, 8)), vec![rv(R0, 8), c(1, 8)]),
            pi(PcodeOp::IntSub, Some(rv(R1, 8)), vec![rv(R1, 8), c(1, 8)]),
            pi(PcodeOp::IntEqual, Some(uv(0, 1)), vec![rv(R1, 8), c(0, 8)]),
            pi(PcodeOp::CBranch, None, vec![ram_vn(0x400af0), uv(0, 1)]),
        ],
    );
    prog.insert(
        pc_a + 4,
        vec![
            pi(PcodeOp::Copy, Some(rv(R2, 8)), vec![c(pc_b, 8)]),
            pi(PcodeOp::BranchInd, None, vec![rv(R2, 8)]),
        ],
    );
    prog.insert(
        pc_b,
        vec![
            pi(PcodeOp::IntAdd, Some(rv(R0, 8)), vec![rv(R0, 8), c(3, 8)]),
            pi(PcodeOp::Copy, Some(rv(R2, 8)), vec![c(pc_a, 8)]),
            pi(PcodeOp::BranchInd, None, vec![rv(R2, 8)]),
        ],
    );
    prog.insert(
        0x400af0,
        vec![pi(PcodeOp::Branch, None, vec![ram_vn(0x400af0)])],
    );
    let pages = [
        (0x400000, 0x1000, PagePerm::RX),
        (0x410000, 0x1000, PagePerm::RX),
    ];
    let (_emu, jit) = run_parity(
        prog,
        &pages,
        |e| {
            e.set_pc(Address::new(RAM_SP, pc_a));
            e.set_reg("r1", 200).expect("r1");
        },
        600,
        pure_t2_cfg(),
    );
    // With 2-way IBTC, 200 ping-pong transitions stay inside JIT after initial warm-up (<< 20).
    assert!(
        jit.stats().tier2_entries < 20,
        "expected 2-way IBTC to absorb ping-pong, got {} entries",
        jit.stats().tier2_entries
    );
}

#[test]
fn unique_subslice_forwarding_and_partial_overwrite_match_oracle() {
    let mut prog = BTreeMap::new();
    // 0x1000: RISC-V `addiw`-style `u:8 = r0 + 1; r1 = sext(u:4)` plus partial overwrite kill.
    prog.insert(
        0x1000,
        vec![
            pi(PcodeOp::IntAdd, Some(uv(0, 8)), vec![rv(R0, 8), c(1, 8)]),
            pi(PcodeOp::IntSExt, Some(rv(R1, 8)), vec![uv(0, 4)]),
            pi(
                PcodeOp::Copy,
                Some(uv(16, 8)),
                vec![c(0x1122_3344_5566_7788, 8)],
            ),
            pi(PcodeOp::Copy, Some(uv(16, 2)), vec![c(0xaabb, 2)]),
            pi(PcodeOp::IntZExt, Some(rv(R2, 8)), vec![uv(16, 4)]),
            pi(PcodeOp::IntZExt, Some(rv(R3, 8)), vec![uv(20, 4)]),
        ],
    );
    prog.insert(
        0x1004,
        vec![pi(PcodeOp::Branch, None, vec![ram_vn(0x1004)])],
    );
    let pages = [(0x1000, 0x1000, PagePerm::RX)];
    let (emu, _) = run_parity(
        prog.clone(),
        &pages,
        |e| {
            e.set_pc(Address::new(RAM_SP, 0x1000));
            e.set_reg("r0", 0x0000_0000_7fff_ffff).expect("r0");
        },
        4,
        pure_t2_cfg(),
    );
    assert_eq!(emu.get_reg("r1").expect("r1"), 0xffff_ffff_8000_0000);
    assert_eq!(emu.get_reg("r2").expect("r2"), 0x5566_aabb);
    assert_eq!(emu.get_reg("r3").expect("r3"), 0x1122_3344);
}

#[test]
fn swar_postinc_load_shift_byte_eq_narrow_and_packuswb_match_oracle() {
    let mut prog = BTreeMap::new();
    // 0x1000: `ld1 {v0.16b}, [r0]`-style 16 post-increment byte loads.
    let mut ld1 = vec![pi(PcodeOp::Copy, Some(rv(R1, 8)), vec![rv(R0, 8)])];
    for i in 0..16u64 {
        ld1.push(load_pi(rv(V0 + i, 1), rv(R1, 8)));
        ld1.push(pi(
            PcodeOp::IntAdd,
            Some(rv(R1, 8)),
            vec![rv(R1, 8), c(1, 8)],
        ));
    }
    prog.insert(0x1000, ld1);
    // 0x1004: `cmeq v1.16b, v0.16b, #0` (16 byte-eq * 0xff pairs).
    let mut cmeq = Vec::new();
    for i in 0..16u64 {
        let u = 0x100 + i * 8;
        cmeq.push(pi(
            PcodeOp::IntEqual,
            Some(uv(u, 1)),
            vec![rv(V0 + i, 1), c(0, 1)],
        ));
        cmeq.push(pi(
            PcodeOp::IntMult,
            Some(rv(V1 + i, 1)),
            vec![uv(u, 1), c(0xff, 1)],
        ));
    }
    prog.insert(0x1004, cmeq);
    // 0x1008: `shrn v2.8b, v1.8h, #4` (8 word right-shifts + 8 even-byte copies).
    let mut shrn = Vec::new();
    for i in 0..8u64 {
        shrn.push(pi(
            PcodeOp::IntRight,
            Some(rv(V1 + i * 2, 2)),
            vec![rv(V1 + i * 2, 2), c(4, 2)],
        ));
    }
    for i in 0..8u64 {
        shrn.push(pi(
            PcodeOp::Copy,
            Some(rv(V2 + i, 1)),
            vec![rv(V1 + i * 2, 1)],
        ));
    }
    prog.insert(0x1008, shrn);
    // 0x100c: 8-lane `packuswb` (2 groups of 4 `i16` lanes) from `v0` into `v2_hi`.
    let mut pack = vec![
        pi(PcodeOp::Copy, Some(uv(0, 8)), vec![rv(V0, 8)]),
        pi(PcodeOp::Copy, Some(uv(8, 8)), vec![rv(V0 + 8, 8)]),
    ];
    for i in 0..8u64 {
        let src = uv(i * 2, 2);
        let (ugt, uacc, upos, ule, uin, ulo, umid) = (
            uv(0x40, 1),
            uv(0x48, 1),
            uv(0x50, 1),
            uv(0x58, 1),
            uv(0x60, 1),
            uv(0x68, 1),
            uv(0x70, 1),
        );
        pack.extend([
            pi(PcodeOp::IntSLess, Some(ugt), vec![c(255, 2), src]),
            pi(PcodeOp::IntMult, Some(uacc), vec![ugt, c(255, 1)]),
            pi(PcodeOp::IntSLess, Some(upos), vec![c(0, 2), src]),
            pi(PcodeOp::IntSLessEqual, Some(ule), vec![src, c(255, 2)]),
            pi(PcodeOp::IntMult, Some(uin), vec![upos, ule]),
            pi(PcodeOp::SubPiece, Some(ulo), vec![src, c(0, 4)]),
            pi(PcodeOp::IntMult, Some(umid), vec![uin, ulo]),
            pi(PcodeOp::IntAdd, Some(uacc), vec![uacc, umid]),
            pi(PcodeOp::Copy, Some(rv(V2 + 8 + i, 1)), vec![uacc]),
        ]);
    }
    prog.insert(0x100c, pack);
    prog.insert(
        0x1010,
        vec![pi(PcodeOp::Branch, None, vec![ram_vn(0x1010)])],
    );

    let pages = [
        (0x1000, 0x1000, PagePerm::RX),
        (0x2000, 0x2000, PagePerm::RW),
    ];
    // Boundary i16 lanes: -32768, -1, 0, 1, 127, 255, 256, 32767 (also contains zero bytes for cmeq).
    let words: [i16; 8] = [i16::MIN, -1, 0, 1, 127, 255, 256, i16::MAX];
    let mut data = [0u8; 16];
    for (i, w) in words.iter().enumerate() {
        data[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
    }
    // Test both in-page (0x2003, unaligned) and cross-page (0x2ff8) post-inc loads.
    for &addr in &[0x2003u64, 0x2ff8u64] {
        let (emu, _) = run_parity(
            prog.clone(),
            &pages,
            |e| {
                e.mmu_mut()
                    .write_bytes(Address::new(RAM_SP, addr), &data)
                    .expect("w");
                e.set_pc(Address::new(RAM_SP, 0x1000));
                e.set_reg("r0", u128::from(addr)).expect("r0");
            },
            6,
            pure_t2_cfg(),
        );
        let expected_pack = u64::from_le_bytes([0, 0, 0, 1, 127, 255, 255, 255]);
        assert_eq!(
            emu.get_reg("v2_hi").expect("v2_hi"),
            u128::from(expected_pack)
        );
    }
}

#[test]
fn tag_range_hit_rejects_unmapped_page_zero_and_handles_unaligned_u64() {
    let mut prog = BTreeMap::new();
    prog.insert(0x1000, vec![load_pi(rv(R1, 8), rv(R0, 8))]);
    prog.insert(
        0x1004,
        vec![pi(PcodeOp::Branch, None, vec![ram_vn(0x1004)])],
    );
    let pages = [
        (0x1000, 0x1000, PagePerm::RX),
        (0x2000, 0x2000, PagePerm::RW),
    ];
    // Unmapped address 0 (and 0x10) must fault even when TLB slot holds `TLB_INVALID_TAG = u64::MAX`
    // (where `addr.wrapping_sub(u64::MAX) == addr + 1 <= 4088` without the `tag << 63` guard!).
    for &bad in &[0u64, 0x10u64, u64::MAX] {
        let mut emu = make_emu(prog.clone(), &pages);
        emu.set_pc(Address::new(RAM_SP, 0x1000));
        emu.set_reg("r0", u128::from(bad)).expect("r0");
        let mut jit = JitEngine::new(pure_t2_cfg()).expect("jit");
        let ex = jit.run(&mut emu, 4).expect("run");
        assert!(
            matches!(ex, EmuExit::MemFault { .. }),
            "expected fault at {bad:#x}, got {ex:?}"
        );
    }
    // Unaligned in-page (0x2ff8) and page-crossing (0x2ff9) 8-byte loads match Tier-0.
    for &addr in &[0x2ff7u64, 0x2ff8u64, 0x2ff9u64] {
        let _res = run_parity(
            prog.clone(),
            &pages,
            |e| {
                e.mmu_mut()
                    .write_bytes(
                        Address::new(RAM_SP, addr),
                        &0x0102_0304_0506_0708u64.to_le_bytes(),
                    )
                    .expect("w");
                e.set_pc(Address::new(RAM_SP, 0x1000));
                e.set_reg("r0", u128::from(addr)).expect("r0");
            },
            4,
            pure_t2_cfg(),
        );
    }
}

#[test]
fn write_through_prologue_pinned_bucket_and_wasm_pin_determinism() {
    let mut prog = BTreeMap::new();
    // Prologue writes r2 (never written in loop), loop reads r2 and updates r0/r1.
    prog.insert(
        0x1000,
        vec![pi(
            PcodeOp::IntAdd,
            Some(rv(R2, 8)),
            vec![rv(R0, 8), c(7, 8)],
        )],
    );
    prog.insert(
        0x1004,
        vec![
            pi(PcodeOp::IntAdd, Some(rv(R3, 8)), vec![rv(R3, 8), rv(R2, 8)]),
            pi(PcodeOp::IntSub, Some(rv(R1, 8)), vec![rv(R1, 8), c(1, 8)]),
            pi(
                PcodeOp::IntNotEqual,
                Some(uv(0, 1)),
                vec![rv(R1, 8), c(0, 8)],
            ),
            pi(PcodeOp::CBranch, None, vec![ram_vn(0x1004), uv(0, 1)]),
        ],
    );
    prog.insert(
        0x1008,
        vec![pi(PcodeOp::Branch, None, vec![ram_vn(0x1008)])],
    );
    let pages = [(0x1000, 0x1000, PagePerm::RX)];
    // Exit mid-loop on budget exhaustion: `r2` must already be persisted in `regs_ptr`!
    let (mut emu, _) = run_parity(
        prog,
        &pages,
        |e| {
            e.set_pc(Address::new(RAM_SP, 0x1000));
            e.set_reg("r0", 10).expect("r0");
            e.set_reg("r1", 50).expect("r1");
        },
        12,
        pure_t2_cfg(),
    );
    assert_eq!(emu.get_reg("r2").expect("r2"), 17);
    assert_eq!(emu.get_reg("r3").expect("r3"), 11 * 17);

    // Wasm JIT pinned-local compilation stays deterministic and marks `has_self_loop`.
    let u1 = compile_block_for_host(&mut emu, 0x1000, 0, WasmCompileOptions::fast()).expect("w1");
    let u2 = compile_block_for_host(&mut emu, 0x1000, 0, WasmCompileOptions::fast()).expect("w2");
    assert_eq!(u1.wasm_bytes, u2.wasm_bytes);
    assert!(u1.has_self_loop);
}

fn make_x86_32_isa() -> IsaInfo {
    let mut isa = make_isa();
    isa.language_id = "x86:LE:32:w10test".to_string();
    isa.arch = ArchId::X86;
    isa.addr_bits = 32;
    let regs = [
        ("r0", R0, 4),
        ("r1", R1, 4),
        ("r2", R2, 4),
        ("r3", R3, 4),
        ("v0_lo", V0, 8),
        ("CF", 0x200, 1),
        ("PF", 0x202, 1),
        ("ZF", 0x206, 1),
        ("SF", 0x207, 1),
        ("pc", 0x280, 4),
    ]
    .into_iter()
    .map(|(name, offset, size)| RegisterDef {
        name: name.to_string(),
        offset,
        size,
    })
    .collect();
    isa.registers = RegisterMap::new(REG_SP, regs);
    isa
}

#[test]
fn shadow_flag_rollback_preserves_taint_across_collapsed_qword_undo() {
    // 32-bit x86 (`pin_shift == 2`): inst 0 taints `ZF` (0 -> 1); inst 1 writes 4 single-byte
    // flags in qword `0x200..0x208` (triggering qword undo-slot collapse to `0x200:8`) before a
    // faulting `LoadRam`. Rollback must preserve `ZF`'s taint (1), not overwrite it with stale 0.
    let mut prog = BTreeMap::new();
    prog.insert(
        0x1000,
        vec![pi(PcodeOp::Copy, Some(rv(0x206, 1)), vec![rv(R0, 1)])],
    );
    prog.insert(
        0x1004,
        vec![
            pi(PcodeOp::Copy, Some(rv(0x200, 1)), vec![c(0, 1)]),
            pi(PcodeOp::Copy, Some(rv(0x202, 1)), vec![c(0, 1)]),
            pi(PcodeOp::Copy, Some(rv(0x206, 1)), vec![c(0, 1)]),
            pi(PcodeOp::Copy, Some(rv(0x207, 1)), vec![c(0, 1)]),
            load_pi(rv(R1, 4), rv(R2, 4)),
        ],
    );
    let build = || {
        let dec = Arc::new(MapDecoder {
            isa: make_x86_32_isa(),
            prog: prog.clone(),
        });
        let mut emu = Emulator::new(dec, EmulatorConfig::default());
        emu.mmu_mut()
            .map_range(
                Address::new(RAM_SP, 0x1000),
                0x1000,
                PagePerm::RX | PagePerm::INIT,
            )
            .expect("map code");
        emu.set_pc(Address::new(RAM_SP, 0x1000));
        emu.set_reg("r0", 1).expect("r0");
        emu.set_reg("r2", 0x9000).expect("r2"); // unmapped
        emu.set_shadow_mode(ShadowTagMode::BitExact);
        emu.shadow_mut().set_reg_byte(R0 as usize, 1);
        emu
    };
    let mut t0 = build();
    let ex0 = t0.run(4);
    let mut t2 = build();
    let mut jit = JitEngine::new(pure_t2_cfg()).expect("jit");
    let ex2 = jit.run(&mut t2, 4).expect("run");
    assert!(jit.stats().tier2_entries >= 1);
    assert_eq!(ex2, ex0);
    assert!(matches!(ex2, EmuExit::MemFault { .. }));
    assert_eq!(t2.shadow().get_reg_byte(0x206), 1);
    assert_eq!(
        t2.shadow().get_reg_byte(0x206),
        t0.shadow().get_reg_byte(0x206)
    );
}

#[test]
fn postinc_load_wraparound_32bit_64bit_and_mte_match_oracle() {
    // (A) 32-bit pointer wraparound at `0xFFFF_FFFC -> 0x0` with decoy mapped at `0x1_0000_0000`.
    let mut prog32 = BTreeMap::new();
    let mut ld8_32 = Vec::new();
    for i in 0..8u64 {
        ld8_32.push(load_pi(rv(V0 + i, 1), rv(R0, 4)));
        ld8_32.push(pi(
            PcodeOp::IntAdd,
            Some(rv(R0, 4)),
            vec![rv(R0, 4), c(1, 4)],
        ));
    }
    prog32.insert(0x1000, ld8_32);
    prog32.insert(
        0x1004,
        vec![pi(PcodeOp::Branch, None, vec![ram_vn(0x1004)])],
    );
    let build32 = || {
        let dec = Arc::new(MapDecoder {
            isa: make_x86_32_isa(),
            prog: prog32.clone(),
        });
        let mut emu = Emulator::new(dec, EmulatorConfig::default());
        for (base, perm) in [
            (0x0u64, PagePerm::RW),
            (0x1000, PagePerm::RX),
            (0xFFFF_F000, PagePerm::RW),
            (0x1_0000_0000, PagePerm::RW),
        ] {
            emu.mmu_mut()
                .map_range(Address::new(RAM_SP, base), 0x1000, perm | PagePerm::INIT)
                .expect("map");
        }
        emu.mmu_mut()
            .write_bytes(Address::new(RAM_SP, 0xFFFF_FFFC), &[0x11, 0x22, 0x33, 0x44])
            .expect("hi");
        emu.mmu_mut()
            .write_bytes(Address::new(RAM_SP, 0x0), &[0x55, 0x66, 0x77, 0x88])
            .expect("lo");
        emu.mmu_mut()
            .write_bytes(Address::new(RAM_SP, 0x1_0000_0000), &[0xEE; 4])
            .expect("decoy");
        emu.set_pc(Address::new(RAM_SP, 0x1000));
        emu.set_reg("r0", 0xFFFF_FFFC).expect("r0");
        emu
    };
    let mut e0 = build32();
    let x0 = e0.run(2);
    let mut e2 = build32();
    let mut jit32 = JitEngine::new(pure_t2_cfg()).expect("jit32");
    let x2 = jit32.run(&mut e2, 2).expect("run32");
    assert_eq!(x2, x0);
    assert_eq!(e2.get_reg("v0_lo").expect("v0"), 0x8877_6655_4433_2211);
    assert_eq!(e2.get_reg("r0").expect("r0"), 4);

    // (B) 64-bit post-inc 8-byte load wrapping past `u64::MAX`: unmapped -> `Unmapped` (not
    // `AddressOverflow`), and mapped top + page 0 -> wraps to 0 and succeeds.
    let mut prog64 = BTreeMap::new();
    let mut ld8_64 = Vec::new();
    for i in 0..8u64 {
        ld8_64.push(load_pi(rv(V0 + i, 1), rv(R0, 8)));
        ld8_64.push(pi(
            PcodeOp::IntAdd,
            Some(rv(R0, 8)),
            vec![rv(R0, 8), c(1, 8)],
        ));
    }
    prog64.insert(0x1000, ld8_64);
    prog64.insert(
        0x1004,
        vec![pi(PcodeOp::Branch, None, vec![ram_vn(0x1004)])],
    );
    let wrap_ptr = 0xFFFF_FFFF_FFFF_FFF9u64;
    let (mut u_emu, u_jit) = run_parity(
        prog64.clone(),
        &[(0x1000, 0x1000, PagePerm::RX)],
        |e| {
            e.set_pc(Address::new(RAM_SP, 0x1000));
            e.set_reg("r0", u128::from(wrap_ptr)).expect("r0");
        },
        2,
        pure_t2_cfg(),
    );
    assert!(u_jit.stats().tier2_entries >= 1);
    assert_eq!(
        u_emu.step_insn(),
        EmuExit::MemFault {
            addr: Address::new(RAM_SP, wrap_ptr),
            kind: MemFaultKind::Unmapped,
        }
    );

    // (C) MTE granule crossing: mapped byte 0 (tag 1) + byte 1 (tag 2) reports `TagMismatch` at
    // `...2010` (not `...200F`); unmapped byte 0 reports `Unmapped` at `...300F` (not masked by
    // `TagMismatch`); TBI tag carry at `0x01FF_FFFF_FFFF_FFFF` matches Tier-0.
    let mte_ptr = mte_tag_ptr(0x200F, 1);
    let (mut m_emu, m_jit) = run_parity(
        prog64.clone(),
        &[
            (0x1000, 0x1000, PagePerm::RX),
            (0x2000, 0x1000, PagePerm::RW),
        ],
        |e| {
            e.mmu_mut().set_mte_enabled(true);
            e.mmu_mut()
                .set_granule_tag(Address::new(RAM_SP, 0x2000), 16, 1);
            e.mmu_mut()
                .set_granule_tag(Address::new(RAM_SP, 0x2010), 16, 2);
            e.set_pc(Address::new(RAM_SP, 0x1000));
            e.set_reg("r0", u128::from(mte_ptr)).expect("r0");
        },
        2,
        pure_t2_cfg(),
    );
    assert!(m_jit.stats().tier2_entries >= 1);
    assert!(matches!(
        m_emu.step_insn(),
        EmuExit::SanitizerTrap { addr, .. }
            if addr == Address::new(RAM_SP, mte_tag_ptr(0x2010, 1))
    ));
    let mte_unmapped = mte_tag_ptr(0x300F, 1);
    let (mut mu_emu, mu_jit) = run_parity(
        prog64.clone(),
        &[(0x1000, 0x1000, PagePerm::RX)],
        |e| {
            e.mmu_mut().set_mte_enabled(true);
            e.mmu_mut()
                .set_granule_tag(Address::new(RAM_SP, 0x3000), 16, 1);
            e.mmu_mut()
                .set_granule_tag(Address::new(RAM_SP, 0x3010), 16, 2);
            e.set_pc(Address::new(RAM_SP, 0x1000));
            e.set_reg("r0", u128::from(mte_unmapped)).expect("r0");
        },
        2,
        pure_t2_cfg(),
    );
    assert!(mu_jit.stats().tier2_entries >= 1);
    assert_eq!(
        mu_emu.step_insn(),
        EmuExit::MemFault {
            // `SoftMmu::check_mte_and_strip` strips the TBI tag before reporting `Unmapped`.
            addr: Address::new(RAM_SP, 0x300F),
            kind: MemFaultKind::Unmapped,
        }
    );
    let tbi_ptr = 0x01FF_FFFF_FFFF_FFFFu64;
    let (_t_emu, _t_ex) = run_parity(
        prog64,
        &[(0x1000, 0x1000, PagePerm::RX)],
        |e| {
            e.mmu_mut().set_mte_enabled(true);
            e.set_pc(Address::new(RAM_SP, 0x1000));
            e.set_reg("r0", u128::from(tbi_ptr)).expect("r0");
        },
        2,
        pure_t2_cfg(),
    );
}

struct ModeSplitTranslator;

impl VaTranslator for ModeSplitTranslator {
    fn is_enabled(&self) -> bool {
        true
    }

    fn translate(
        &self,
        _space: AddressSpaceId,
        vaddr: u64,
        _access: VaAccess,
        _phys_read: PhysReadCallback<'_>,
        _phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        Ok(VaTranslation {
            paddr: vaddr,
            page_size: 0x1000,
            writable: true,
            executable: true,
        })
    }

    fn translate_in_mode(
        &self,
        mode: MmuMode,
        _space: AddressSpaceId,
        vaddr: u64,
        _access: VaAccess,
        _phys_read: PhysReadCallback<'_>,
        _phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        let paddr = if (vaddr & !0xFFF) == 0x5000 {
            let base = if mode == MmuMode(1) { 0x8000 } else { 0x9000 };
            base | (vaddr & 0xFFF)
        } else {
            vaddr
        };
        Ok(VaTranslation {
            paddr,
            page_size: 0x1000,
            writable: true,
            executable: true,
        })
    }
}

#[test]
fn explicit_jit_mmu_mode_override_does_not_poison_native_tlb_bank() {
    let mut prog = BTreeMap::new();
    prog.insert(0x1000, vec![load_pi(rv(R1, 1), rv(R0, 8))]);
    prog.insert(
        0x1004,
        vec![pi(PcodeOp::Branch, None, vec![ram_vn(0x1004)])],
    );
    let mut emu = make_emu(
        prog,
        &[
            (0x1000, 0x1000, PagePerm::RX),
            (0x8000, 0x1000, PagePerm::RW),
            (0x9000, 0x1000, PagePerm::RW),
        ],
    );
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x8000), &[0xAA])
        .expect("k");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x9000), &[0xBB])
        .expect("u");
    emu.mmu_mut()
        .set_translator(Some(Arc::new(ModeSplitTranslator)));

    let mut jit = JitEngine::new(pure_t2_cfg()).expect("jit");
    // Pre-compile block at 0x1000 under USER (0).
    emu.set_mmu_mode(MmuMode(0));
    emu.set_pc(Address::new(RAM_SP, 0x1000));
    emu.set_reg("r0", 0x5000).expect("r0");
    let _r0 = jit.run(&mut emu, 2).expect("run user 0");
    assert_eq!(emu.get_reg("r1").expect("r1"), 0xBB);

    // Flush TLB, switch `emu` to KERNEL (1), override `jit` to USER (0), and run: must NOT
    // populate USER's `NativeTlb` bank with KERNEL's `0x8000 -> 0xAA` translation.
    emu.mmu_mut().flush_tlb_all();
    emu.set_mmu_mode(MmuMode(1));
    jit.set_mmu_mode(MmuMode(0));
    emu.set_pc(Address::new(RAM_SP, 0x1000));
    let _r1 = jit.run(&mut emu, 2).expect("run override");
    assert_eq!(emu.get_reg("r1").expect("r1"), 0xAA);

    // Switch `emu` back to USER (0) without bumping `data_tlb_epoch`: must read `0xBB`, not `0xAA`.
    let ep_before = emu.mmu().data_tlb_epoch();
    emu.set_mmu_mode(MmuMode(0));
    assert_eq!(emu.mmu().data_tlb_epoch(), ep_before);
    emu.set_pc(Address::new(RAM_SP, 0x1000));
    let _r2 = jit.run(&mut emu, 2).expect("run user 1");
    assert_eq!(emu.get_reg("r1").expect("r1"), 0xBB);
}

#[test]
fn packuswb_rejects_cross_lane_and_cross_group_scratch_alias() {
    let build_lane = |src_off: u64, dst_off: u64, ugt_off: u64| -> [PcodeInst; 9] {
        let src = uv(src_off, 2);
        let (ugt, uacc, upos, ule, uin, ulo, umid) = (
            uv(ugt_off, 1),
            uv(0x48, 1),
            uv(0x50, 1),
            uv(0x58, 1),
            uv(0x60, 1),
            uv(0x68, 1),
            uv(0x70, 1),
        );
        [
            pi(PcodeOp::IntSLess, Some(ugt), vec![c(255, 2), src]),
            pi(PcodeOp::IntMult, Some(uacc), vec![ugt, c(255, 1)]),
            pi(PcodeOp::IntSLess, Some(upos), vec![c(0, 2), src]),
            pi(PcodeOp::IntSLessEqual, Some(ule), vec![src, c(255, 2)]),
            pi(PcodeOp::IntMult, Some(uin), vec![upos, ule]),
            pi(PcodeOp::SubPiece, Some(ulo), vec![src, c(0, 4)]),
            pi(PcodeOp::IntMult, Some(umid), vec![uin, ulo]),
            pi(PcodeOp::IntAdd, Some(uacc), vec![uacc, umid]),
            pi(PcodeOp::Copy, Some(rv(dst_off, 1)), vec![uacc]),
        ]
    };
    // Cross-lane alias: lane 0's `u_gt = Unique[2]:1` overwrites lane 1's `src = Unique[2]:2`
    // (32 -> 1), so result must be `[255, 1, 0, 0]`, not `[255, 32, 0, 0]`.
    let mut ops = vec![pi(PcodeOp::Copy, Some(uv(0, 8)), vec![rv(V0, 8)])];
    for i in 0..4u64 {
        let ugt_off = if i == 0 { 2 } else { 0x40 };
        ops.extend(build_lane(i * 2, V1 + i, ugt_off));
    }
    // Cross-group alias: group 0 lane 3's `u_gt = Unique[8]:1` overwrites group 1 lane 0's src.
    let mut ops2 = vec![
        pi(PcodeOp::Copy, Some(uv(0, 8)), vec![rv(V0, 8)]),
        pi(PcodeOp::Copy, Some(uv(8, 8)), vec![rv(V0 + 8, 8)]),
    ];
    for i in 0..8u64 {
        let ugt_off = if i == 3 { 8 } else { 0x40 };
        ops2.extend(build_lane(i * 2, V2 + i, ugt_off));
    }
    let mut prog = BTreeMap::new();
    prog.insert(0x1000, ops);
    prog.insert(0x1004, ops2);
    prog.insert(
        0x1008,
        vec![pi(PcodeOp::Branch, None, vec![ram_vn(0x1008)])],
    );
    let (emu, _) = run_parity(
        prog,
        &[(0x1000, 0x1000, PagePerm::RX)],
        |e| {
            e.set_pc(Address::new(RAM_SP, 0x1000));
            // Lanes: [256, 32, 0, 300]
            e.set_reg(
                "v0_lo",
                u128::from(u64::from_le_bytes([
                    0x00, 0x01, 0x20, 0x00, 0, 0, 0x2c, 0x01,
                ])),
            )
            .expect("v0_lo");
            // Group 1 lanes: [40, 0, 0, 0]
            e.set_reg("v0_hi", 40).expect("v0_hi");
        },
        3,
        pure_t2_cfg(),
    );
    assert_eq!(
        (emu.get_reg("v1_lo").expect("v1") as u32).to_le_bytes(),
        [255, 1, 0, 255]
    );
    assert_eq!(
        (emu.get_reg("v2_lo").expect("v2") as u64).to_le_bytes(),
        [255, 32, 0, 255, 1, 0, 0, 0]
    );
}

#[test]
fn inline_shadow_jit_stays_atomic_under_concurrent_weak_upgrade() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let mut prog = BTreeMap::new();
    // Loop storing/loading tainted byte at 0x2000 while peer thread upgrades `Weak` to page 2.
    prog.insert(
        0x1000,
        vec![
            load_pi(rv(R1, 1), rv(R0, 8)),
            PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![c(0, 8), rv(R0, 8), rv(R1, 1)],
                target_space: Some(RAM_SP),
                user_op: None,
            },
            pi(PcodeOp::IntSub, Some(rv(R2, 8)), vec![rv(R2, 8), c(1, 8)]),
            pi(
                PcodeOp::IntNotEqual,
                Some(uv(0, 1)),
                vec![rv(R2, 8), c(0, 8)],
            ),
            pi(PcodeOp::CBranch, None, vec![ram_vn(0x1000), uv(0, 1)]),
        ],
    );
    prog.insert(
        0x1004,
        vec![pi(PcodeOp::Branch, None, vec![ram_vn(0x1004)])],
    );
    let mut emu = make_emu(
        prog,
        &[
            (0x1000, 0x1000, PagePerm::RX),
            (0x2000, 0x1000, PagePerm::RW),
        ],
    );
    emu.set_shadow_mode(ShadowTagMode::BitExact);
    emu.shadow().set_mem_range(0x2000, 1, 1);
    let page_arc = emu.shadow().plane.bitexact_page_arc(2).expect("page 2");
    let page_weak = Arc::downgrade(&page_arc);
    drop(page_arc);

    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let bg = std::thread::spawn(move || {
        let mut upgrades = 0u64;
        while !stop_bg.load(Ordering::Relaxed) {
            if let Some(p) = page_weak.upgrade() {
                // Toggle sibling bit 7 in the same byte atomically; bit 0 must stay 1.
                p[0].fetch_or(0x80, Ordering::Relaxed);
                upgrades += 1;
            }
        }
        upgrades
    });
    let mut jit = JitEngine::new(pure_t2_cfg()).expect("jit");
    emu.set_pc(Address::new(RAM_SP, 0x1000));
    emu.set_reg("r0", 0x2000).expect("r0");
    emu.set_reg("r2", 200).expect("r2");
    let _ex = jit.run(&mut emu, 200).expect("run");
    stop.store(true, Ordering::Relaxed);
    let _upgrades = bg.join().expect("join");
    assert_eq!(emu.shadow_mut().get_mem_range(0x2000, 1), 1);
}
