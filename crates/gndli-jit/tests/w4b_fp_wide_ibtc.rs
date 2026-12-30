// SPDX-License-Identifier: MIT OR Apache-2.0
//! Adversarial parity & soundness tests for Wave-4b Tier-2 JIT additions:
//! - Exact scalar IEEE-754 `f32`/`f64` lowering (including `strict_softfloat` `FpFlags`,
//!   `MXCSR` isolation, NaN bailout, `FloatTrunc` range bounds, and `FpConfig` mode switching).
//! - 16-byte LE scalarization (partial overlap, shifts, add/sub, widening `IntMult`, `BSF`/`BSR`),
//!   atomic `LoadRamPair` (cross-page, `u64::MAX` wrap, multi-load rollback), and atomic
//!   `StoreRamQuad` (cross-page fault atomicity).
//! - Inline indirect-branch target cache (`IBTC`) tail-chaining, `icount_budget` precision,
//!   SMC/`invalidate_range` invalidation, `MmuMode` switch isolation, and breakpoint bypass safety.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, MmuMode, Varnode};
use gndli_emu::{
    EmuExit, Emulator, EmulatorConfig, FpConfig, MemFaultKind, PagePerm, RoundingMode,
};
use gndli_jit::{JitConfig, JitEngine, TierPolicy};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);

const R_A: u64 = 0; // 16-byte register [0..16]
const R_B: u64 = 16; // 16-byte register [16..32]
const R_C: u64 = 32; // 16-byte register [32..48]
const R_D: u64 = 48; // 16-byte register [48..64]
const R_ZF: u64 = 64;
const R_OF: u64 = 65;
const R_PC: u64 = 72;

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
fn pi_mem(op: PcodeOp, output: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op,
        output,
        inputs,
        target_space: Some(RAM_SP),
        user_op: None,
    }
}

fn make_isa(arch: ArchId) -> IsaInfo {
    let regs = [
        ("A", R_A, 16),
        ("B", R_B, 16),
        ("C", R_C, 16),
        ("D", R_D, 16),
        ("ZF", R_ZF, 1),
        ("OF", R_OF, 1),
        ("PC", R_PC, 8),
    ]
    .into_iter()
    .map(|(name, offset, size)| RegisterDef {
        name: name.to_string(),
        offset,
        size,
    })
    .collect();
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
    ];
    IsaInfo {
        language_id: "test:LE:64".to_string(),
        arch,
        endian: Endianness::Little,
        addr_bits: 64,
        spaces,
        default_space: RAM_SP,
        const_space: CONST_SP,
        register_space: REG_SP,
        unique_space: UNIQ_SP,
        registers: RegisterMap::new(REG_SP, regs),
        context_fields: Vec::new(),
        user_ops: Vec::new(),
        program_counter: Some("PC".to_string()),
        stack_pointer: None,
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        max_inst_len: 15,
        unique_base: 0x1000,
        unique_mask: 0,
    }
}

struct SingleOpDecoder {
    isa: IsaInfo,
    ops: Vec<PcodeInst>,
    mnemonic: &'static str,
}

impl Decoder for SingleOpDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.isa
    }
    fn spec_digest(&self) -> [u8; 32] {
        let mut d = [0u8; 32];
        for (i, b) in self.mnemonic.bytes().enumerate().take(31) {
            d[i] = b;
        }
        d[31] = self.ops.len() as u8;
        d
    }
    fn decode(
        &self,
        addr: Address,
        _bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        Ok(DecodedInst {
            addr,
            len: 4,
            mnemonic: self.mnemonic.to_string(),
            operands_text: String::new(),
            ops: self.ops.clone(),
            delay_slot_bytes: 0,
            context_commits: Vec::new(),
            next_context: ctx,
        })
    }
}

fn t2_only_jit() -> JitEngine {
    JitEngine::new(JitConfig {
        enable_t1: false,
        enable_t2: true,
        enable_chaining: true,
        max_block_insns: 1,
        policy: TierPolicy::Deterministic {
            t1_threshold: u64::MAX,
            t2_threshold: 0,
        },
        ..JitConfig::default()
    })
    .expect("jit")
}

fn run_single_t0_vs_t2(
    ops: Vec<PcodeInst>,
    mnemonic: &'static str,
    arch: ArchId,
    a: u128,
    b: u128,
    fp: FpConfig,
) {
    let dec: Arc<dyn Decoder> = Arc::new(SingleOpDecoder {
        isa: make_isa(arch),
        ops,
        mnemonic,
    });
    let setup = |d: Arc<dyn Decoder>| {
        let mut emu = Emulator::new(d, EmulatorConfig::default());
        emu.mmu_mut()
            .map_range(
                Address::new(RAM_SP, 0x1000),
                0x1000,
                PagePerm::RX | PagePerm::INIT,
            )
            .expect("code");
        emu.set_reg("A", a).expect("a");
        emu.set_reg("B", b).expect("b");
        emu.set_reg("C", 0xDEAD_BEEF_CAFE_BABE_1234_5678_9ABC_DEF0)
            .expect("c");
        emu.set_reg("D", 0).expect("d");
        emu.set_reg("ZF", 0).expect("zf");
        emu.cpu_mut().fp = fp;
        emu.set_pc(Address::new(RAM_SP, 0x1000));
        emu
    };
    let mut e0 = setup(Arc::clone(&dec));
    let mut e2 = setup(dec);
    let _ex0 = e0.step_insn();
    let mut jit = t2_only_jit();
    let _ex2 = jit.run(&mut e2, 1).expect("run");
    assert_eq!(
        e0.get_reg("C").expect("c0"),
        e2.get_reg("C").expect("c2"),
        "{mnemonic} C mismatch for a={a:#x} b={b:#x}"
    );
    assert_eq!(
        e0.get_reg("ZF").expect("z0"),
        e2.get_reg("ZF").expect("z2"),
        "{mnemonic} ZF mismatch for a={a:#x} b={b:#x}"
    );
    assert_eq!(
        e0.cpu().fp.flags,
        e2.cpu().fp.flags,
        "{mnemonic} fp.flags mismatch for a={a:#x} b={b:#x}"
    );
}

#[test]
fn float_scalar_strict_softfloat_parity_and_flags() {
    let f64_vals: &[u64] = &[
        0x0000_0000_0000_0000, // +0.0
        0x8000_0000_0000_0000, // -0.0
        0x0000_0000_0000_0001, // smallest +subnormal
        0x8000_0000_0000_0001, // smallest -subnormal
        0x000F_FFFF_FFFF_FFFF, // largest +subnormal
        0x0010_0000_0000_0000, // MIN_POSITIVE
        0x380F_FFFF_F000_0000, // f64 -> f32 tininess boundary (just below 2^-126)
        0x3810_0000_0000_0000, // f64 exact 2^-126 (f32 MIN_POSITIVE)
        0x3FEF_FFFF_FFFF_FFFF, // 1.0 - eps/2 (tininess boundary with MIN_POSITIVE)
        0x3FE0_0000_0000_0000, // 0.5
        0x3FF0_0000_0000_0000, // 1.0
        0xBFF0_0000_0000_0000, // -1.0
        0x4008_0000_0000_0000, // 3.0
        0xC060_1000_0000_0000, // -128.5
        0xC060_0000_0000_0000, // -128.0
        0x4060_0000_0000_0000, // 128.0
        0x41E0_0000_0000_0000, // 2^31
        0xC1E0_0000_0000_0000, // -2^31
        0x43E0_0000_0000_0000, // 2^63
        0xC3E0_0000_0000_0000, // -2^63
        0x7FEF_FFFF_FFFF_FFFF, // MAX
        0xFFEF_FFFF_FFFF_FFFF, // -MAX
        0x7FF0_0000_0000_0000, // +inf
        0xFFF0_0000_0000_0000, // -inf
        0x7FF8_0000_0000_0000, // +qNaN
        0xFFF8_0000_1234_5678, // -qNaN custom payload
        0x7FF0_0000_0000_0001, // +sNaN
        0xFFF0_0000_0000_0001, // -sNaN
    ];
    let fp = FpConfig::default();
    assert!(fp.strict_softfloat);

    let bin_ops: &[(PcodeOp, u32, &'static str)] = &[
        (PcodeOp::FloatAdd, 8, "fadd64"),
        (PcodeOp::FloatSub, 8, "fsub64"),
        (PcodeOp::FloatMult, 8, "fmul64"),
        (PcodeOp::FloatDiv, 8, "fdiv64"),
        (PcodeOp::FloatEqual, 1, "feq64"),
        (PcodeOp::FloatNotEqual, 1, "fne64"),
        (PcodeOp::FloatLess, 1, "flt64"),
        (PcodeOp::FloatLessEqual, 1, "fle64"),
    ];
    for &(op, osz, name) in bin_ops {
        let dec: Arc<dyn Decoder> = Arc::new(SingleOpDecoder {
            isa: make_isa(ArchId::X86_64),
            ops: vec![pi(op, Some(r(R_C, osz)), vec![r(R_A, 8), r(R_B, 8)])],
            mnemonic: name,
        });
        let mut e0 = Emulator::new(Arc::clone(&dec), EmulatorConfig::default());
        let mut e2 = Emulator::new(dec, EmulatorConfig::default());
        for emu in [&mut e0, &mut e2] {
            emu.mmu_mut()
                .map_range(
                    Address::new(RAM_SP, 0x1000),
                    0x1000,
                    PagePerm::RX | PagePerm::INIT,
                )
                .expect("code");
        }
        let mut jit = t2_only_jit();
        for &a in f64_vals {
            for &b in f64_vals {
                for emu in [&mut e0, &mut e2] {
                    emu.set_reg("A", u128::from(a)).expect("a");
                    emu.set_reg("B", u128::from(b)).expect("b");
                    emu.set_reg("C", 0xAAAA_BBBB_CCCC_DDDD).expect("c");
                    emu.cpu_mut().fp = fp;
                    emu.set_pc(Address::new(RAM_SP, 0x1000));
                }
                let _ex0 = e0.step_insn();
                let _ex2 = jit.run(&mut e2, 1).expect("run");
                assert_eq!(
                    e0.get_reg("C").expect("c0"),
                    e2.get_reg("C").expect("c2"),
                    "{name} bits mismatch a={a:#018x} b={b:#018x}"
                );
                assert_eq!(
                    e0.cpu().fp.flags,
                    e2.cpu().fp.flags,
                    "{name} flags mismatch a={a:#018x} b={b:#018x}"
                );
            }
        }
        // Strict softfloat (`MXCSR` on `x86_64`, `FPCR`/`FPSR` on `aarch64`) executes natively in
        // Tier-2; other hosts fall back to exact Tier-0 softfloat (verified bit/flag-exact above).
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        assert!(
            jit.stats().tier2_compiles >= 1 && jit.stats().tier2_insns >= 100,
            "{name}: expected real Tier-2 execution, got {:?}",
            jit.stats()
        );
    }

    // Unary + conversions + f32 parity (reusing one JitEngine per op for speed).
    for (op, isz, osz, name) in [
        (PcodeOp::FloatNeg, 8u32, 8u32, "fneg64"),
        (PcodeOp::FloatAbs, 8, 8, "fabs64"),
        (PcodeOp::FloatNaN, 8, 1, "fnan64"),
        (PcodeOp::FloatSqrt, 8, 8, "fsqrt64"),
        (PcodeOp::FloatFloat2Float, 8, 4, "f2f_8_4"),
        (PcodeOp::FloatFloat2Float, 8, 8, "f2f_8_8"),
        (PcodeOp::FloatFloat2Float, 4, 8, "f2f_4_8"),
        (PcodeOp::FloatFloat2Float, 4, 4, "f2f_4_4"),
        (PcodeOp::FloatTrunc, 8, 1, "ftrunc_1"),
        (PcodeOp::FloatTrunc, 8, 2, "ftrunc_2"),
        (PcodeOp::FloatTrunc, 8, 4, "ftrunc_4"),
        (PcodeOp::FloatTrunc, 8, 8, "ftrunc_8"),
        (PcodeOp::FloatInt2Float, 4, 4, "i2f_4_4"),
        (PcodeOp::FloatInt2Float, 4, 8, "i2f_4_8"),
        (PcodeOp::FloatInt2Float, 8, 4, "i2f_8_4"),
        (PcodeOp::FloatInt2Float, 8, 8, "i2f_8_8"),
        (PcodeOp::FloatSqrt, 4, 4, "fsqrt32"),
    ] {
        let dec: Arc<dyn Decoder> = Arc::new(SingleOpDecoder {
            isa: make_isa(ArchId::X86_64),
            ops: vec![pi(op, Some(r(R_C, osz)), vec![r(R_A, isz)])],
            mnemonic: name,
        });
        let mut e0 = Emulator::new(Arc::clone(&dec), EmulatorConfig::default());
        let mut e2 = Emulator::new(dec, EmulatorConfig::default());
        for emu in [&mut e0, &mut e2] {
            emu.mmu_mut()
                .map_range(
                    Address::new(RAM_SP, 0x1000),
                    0x1000,
                    PagePerm::RX | PagePerm::INIT,
                )
                .expect("code");
        }
        let mut jit = t2_only_jit();
        for &a in f64_vals {
            let av = if isz == 4 {
                u128::from((a >> 32) as u32)
            } else {
                u128::from(a)
            };
            for emu in [&mut e0, &mut e2] {
                emu.set_reg("A", av).expect("a");
                emu.set_reg("C", 0xAAAA_BBBB_CCCC_DDDD).expect("c");
                emu.cpu_mut().fp = fp;
                emu.set_pc(Address::new(RAM_SP, 0x1000));
            }
            let _ex0 = e0.step_insn();
            let _ex2 = jit.run(&mut e2, 1).expect("run");
            assert_eq!(
                e0.get_reg("C").expect("c0"),
                e2.get_reg("C").expect("c2"),
                "{name} bits mismatch a={av:#x}"
            );
            assert_eq!(
                e0.cpu().fp.flags,
                e2.cpu().fp.flags,
                "{name} flags mismatch a={av:#x}"
            );
        }
    }

    // Non-default FpConfig mode switch mid-engine must flush float-compiled blocks cleanly.
    let fp_up = FpConfig {
        rounding_mode: RoundingMode::TowardPositive,
        ..FpConfig::default()
    };
    let dec: Arc<dyn Decoder> = Arc::new(SingleOpDecoder {
        isa: make_isa(ArchId::X86_64),
        ops: vec![pi(
            PcodeOp::FloatDiv,
            Some(r(R_C, 8)),
            vec![r(R_A, 8), r(R_B, 8)],
        )],
        mnemonic: "fdiv_sw",
    });
    let mut jit = t2_only_jit();
    let mut e = Emulator::new(dec, EmulatorConfig::default());
    e.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x1000),
            0x1000,
            PagePerm::RX | PagePerm::INIT,
        )
        .expect("code");
    e.set_reg("A", u128::from(1.0f64.to_bits())).expect("a");
    e.set_reg("B", u128::from(3.0f64.to_bits())).expect("b");
    e.set_pc(Address::new(RAM_SP, 0x1000));
    let _r1 = jit.run(&mut e, 1).expect("r1");
    let rne_bits = e.get_reg("C").expect("c") as u64;
    assert_eq!(rne_bits, (1.0f64 / 3.0f64).to_bits());
    e.cpu_mut().fp = fp_up;
    e.set_pc(Address::new(RAM_SP, 0x1000));
    let _r2 = jit.run(&mut e, 1).expect("r2");
    let up_bits = e.get_reg("C").expect("c") as u64;
    assert_eq!(up_bits, rne_bits + 1);
}

#[test]
fn wide16_scalarization_mul_and_bitscan_parity() {
    let fp = FpConfig::default();
    let pairs: &[(u128, u128)] = &[
        (0, 0),
        (1, 0),
        (0, 1),
        (u128::from(u64::MAX), 1),
        (u128::from(u64::MAX), u128::from(u64::MAX)),
        (1u128 << 64, 1),
        (u128::MAX, u128::MAX),
        (
            0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210,
            0x8000_0000_0000_0001_0000_0000_FFFF_FFFF,
        ),
        (i128::MIN as u128, (-1i128) as u128),
    ];
    for &(a, b) in pairs {
        for (op, osz, name) in [
            (PcodeOp::IntAnd, 16, "and16"),
            (PcodeOp::IntOr, 16, "or16"),
            (PcodeOp::IntXor, 16, "xor16"),
            (PcodeOp::IntAdd, 16, "add16"),
            (PcodeOp::IntSub, 16, "sub16"),
            (PcodeOp::IntMult, 16, "mul16"),
            (PcodeOp::IntEqual, 1, "eq16"),
            (PcodeOp::IntNotEqual, 1, "ne16"),
        ] {
            run_single_t0_vs_t2(
                vec![pi(op, Some(r(R_C, osz)), vec![r(R_A, 16), r(R_B, 16)])],
                name,
                ArchId::X86_64,
                a,
                b,
                fp,
            );
        }
        // Partial overlap: dst = [8..24] overlapping both A=[0..16] and B=[16..32].
        run_single_t0_vs_t2(
            vec![
                pi(
                    PcodeOp::IntXor,
                    Some(r(8, 16)),
                    vec![r(R_A, 16), r(R_B, 16)],
                ),
                pi(PcodeOp::Copy, Some(r(R_C, 16)), vec![r(8, 16)]),
            ],
            "xor16_ov",
            ArchId::X86_64,
            a,
            b,
            fp,
        );
        // Constant 128-bit shifts (including PMOVMSKB-style k = 7, 63, 64, 71, 127, 128).
        for k in [0u64, 1, 7, 63, 64, 71, 127, 128, 200] {
            run_single_t0_vs_t2(
                vec![pi(
                    PcodeOp::IntRight,
                    Some(r(R_C, 16)),
                    vec![r(R_A, 16), c(k, 4)],
                )],
                "shr16",
                ArchId::X86_64,
                a,
                0,
                fp,
            );
            run_single_t0_vs_t2(
                vec![pi(
                    PcodeOp::IntLeft,
                    Some(r(R_C, 16)),
                    vec![r(R_A, 16), c(k, 4)],
                )],
                "shl16",
                ArchId::X86_64,
                a,
                0,
                fp,
            );
        }
    }

    // Canonical SLEIGH BSF loop rewrite (including src == 0 leaving C untouched & ZF = 1).
    for (sz, vals) in [
        (4u32, vec![0u128, 1, 2, 0x0010_0000, 0x8000_0000]),
        (8u32, vec![0u128, 1, 1 << 31, 1 << 32, 1 << 63]),
    ] {
        for &val in &vals {
            let bsf_ops = vec![
                pi(PcodeOp::Copy, Some(u(0, sz)), vec![c(0, sz)]),
                pi(
                    PcodeOp::IntEqual,
                    Some(r(R_ZF, 1)),
                    vec![r(R_A, sz), c(0, sz)],
                ),
                pi(PcodeOp::IntEqual, Some(u(16, 1)), vec![r(R_ZF, 1), c(1, 1)]),
                pi(PcodeOp::CBranch, None, vec![c(8, 4), u(16, 1)]),
                pi(
                    PcodeOp::IntRight,
                    Some(u(32, sz)),
                    vec![r(R_A, sz), u(0, sz)],
                ),
                pi(PcodeOp::IntAnd, Some(u(48, sz)), vec![u(32, sz), c(1, sz)]),
                pi(
                    PcodeOp::IntNotEqual,
                    Some(u(64, 1)),
                    vec![u(48, sz), c(0, sz)],
                ),
                pi(PcodeOp::CBranch, None, vec![c(3, 4), u(64, 1)]),
                pi(PcodeOp::IntAdd, Some(u(0, sz)), vec![u(0, sz), c(1, sz)]),
                pi(PcodeOp::Branch, None, vec![c((-5i64) as u64, 4)]),
                pi(PcodeOp::Copy, Some(r(R_C, sz)), vec![u(0, sz)]),
            ];
            run_single_t0_vs_t2(bsf_ops, "BSF", ArchId::X86_64, val, 0, fp);
        }
    }
}

#[test]
fn load_pair_and_store_quad_wrap_and_atomicity() {
    // LoadRamPair crossing u64::MAX must fault AddressOverflow, never wrap to 0.
    let dec: Arc<dyn Decoder> = Arc::new(SingleOpDecoder {
        isa: make_isa(ArchId::X86_64),
        ops: vec![pi_mem(
            PcodeOp::Load,
            Some(r(R_C, 16)),
            vec![c(1, 8), r(R_A, 8)],
        )],
        mnemonic: "ld16",
    });
    let mut e = Emulator::new(dec, EmulatorConfig::default());
    e.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x0),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("p0");
    e.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x1000),
            0x1000,
            PagePerm::RX | PagePerm::INIT,
        )
        .expect("code");
    e.set_reg("A", u128::from(0xFFFF_FFFF_FFFF_FFF8u64))
        .expect("a");
    e.set_pc(Address::new(RAM_SP, 0x1000));
    let mut jit = t2_only_jit();
    let ex = jit.run(&mut e, 1).expect("run");
    assert!(
        matches!(
            ex,
            EmuExit::MemFault {
                kind: MemFaultKind::AddressOverflow,
                ..
            }
        ),
        "expected AddressOverflow, got {ex:?}"
    );
    // Cross-page LoadRamPair into unmapped second page must leave C untouched.
    e.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x2000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("p2");
    e.set_reg("C", 0xCAFE_BABE_1111_2222_3333_4444_5555_6666)
        .expect("c");
    e.set_reg("A", 0x2FF8).expect("a2");
    e.set_pc(Address::new(RAM_SP, 0x1000));
    let ex2 = jit.run(&mut e, 1).expect("run2");
    assert!(matches!(
        ex2,
        EmuExit::MemFault {
            kind: MemFaultKind::Unmapped,
            ..
        }
    ));
    assert_eq!(
        e.get_reg("C").expect("c"),
        0xCAFE_BABE_1111_2222_3333_4444_5555_6666
    );

    // StoreRamQuad crossing into an unmapped second page must leave the first page untouched.
    let qdec: Arc<dyn Decoder> = Arc::new(SingleOpDecoder {
        isa: make_isa(ArchId::Aarch64),
        ops: vec![
            pi_mem(PcodeOp::Store, None, vec![c(1, 8), r(R_A, 8), r(R_B, 16)]),
            pi(PcodeOp::IntAdd, Some(u(0, 8)), vec![r(R_A, 8), c(16, 8)]),
            pi_mem(PcodeOp::Store, None, vec![c(1, 8), u(0, 8), r(R_C, 16)]),
        ],
        mnemonic: "stpq",
    });
    let mut qe = Emulator::new(qdec, EmulatorConfig::default());
    qe.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x1000),
            0x1000,
            PagePerm::RX | PagePerm::INIT,
        )
        .expect("code");
    qe.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x2000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("data");
    qe.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x2FF0), &[0x55; 16])
        .expect("seed");
    qe.set_reg("A", 0x2FF0).expect("a");
    qe.set_reg("B", 0x1111_2222_3333_4444_5555_6666_7777_8888)
        .expect("b");
    qe.set_reg("C", 0x9999_AAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000)
        .expect("c");
    qe.set_pc(Address::new(RAM_SP, 0x1000));
    let mut qjit = t2_only_jit();
    let qex = qjit.run(&mut qe, 1).expect("run");
    assert!(
        matches!(qex, EmuExit::MemFault { .. }),
        "expected fault, got {qex:?}"
    );
    let mut check = [0u8; 16];
    qe.mmu_mut()
        .read_bytes(Address::new(RAM_SP, 0x2FF0), &mut check)
        .expect("rd");
    assert_eq!(
        check, [0x55; 16],
        "StoreRamQuad must be atomic across page fault"
    );
}

struct IbtcDecoder(IsaInfo);

impl Decoder for IbtcDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.0
    }
    fn spec_digest(&self) -> [u8; 32] {
        [0x77; 32]
    }
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        // Opcode 0x01: A += 1; swap(B, C); BranchInd(C)
        // Opcode 0x02: A += 100; BranchInd(0x1004)
        let ops = match bytes.first().copied().unwrap_or(0) {
            0x01 => vec![
                pi(PcodeOp::IntAdd, Some(r(R_A, 8)), vec![r(R_A, 8), c(1, 8)]),
                pi(PcodeOp::Copy, Some(u(0, 8)), vec![r(R_B, 8)]),
                pi(PcodeOp::Copy, Some(r(R_B, 8)), vec![r(R_C, 8)]),
                pi(PcodeOp::Copy, Some(r(R_C, 8)), vec![u(0, 8)]),
                pi(PcodeOp::BranchInd, None, vec![r(R_C, 8)]),
            ],
            _ => vec![
                pi(PcodeOp::IntAdd, Some(r(R_A, 8)), vec![r(R_A, 8), c(100, 8)]),
                pi(PcodeOp::BranchInd, None, vec![r(R_B, 8)]),
            ],
        };
        Ok(DecodedInst {
            addr,
            len: 4,
            mnemonic: "ind".to_string(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            context_commits: Vec::new(),
            next_context: ctx,
        })
    }
}

#[test]
fn ibtc_tail_chains_indirect_branches_and_respects_invalidation_and_breakpoints() {
    let dec: Arc<dyn Decoder> = Arc::new(IbtcDecoder(make_isa(ArchId::X86_64)));
    let mut e = Emulator::new(dec, EmulatorConfig::default());
    e.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("code");
    e.mmu_mut()
        .write_bytes(
            Address::new(RAM_SP, 0x1000),
            &[0x01, 0, 0, 0, 0x01, 0, 0, 0],
        )
        .expect("wr");
    e.set_reg("A", 0).expect("a");
    e.set_reg("B", 0x1004).expect("b");
    e.set_reg("C", 0x1000).expect("c");
    e.set_pc(Address::new(RAM_SP, 0x1000));
    let mut jit = t2_only_jit();
    assert_eq!(jit.run(&mut e, 1_000).expect("run"), EmuExit::StepLimit);
    assert_eq!(e.get_reg("A").expect("a"), 1_000);
    assert_eq!(e.icount(), 1_000);
    assert!(
        jit.stats().tier2_entries <= 4,
        "expected IBTC to stay in Tier-2, got {} entries",
        jit.stats().tier2_entries
    );

    // Self-modify 0x1004 from +1 to +100 and invalidate; IBTC must not execute stale block.
    e.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x1004), &[0x02, 0, 0, 0])
        .expect("patch");
    let _inv = jit.invalidate_range(0x1004, 4).expect("inv");
    e.set_reg("A", 0).expect("a");
    e.set_reg("B", 0x1004).expect("b");
    e.set_reg("C", 0x1000).expect("c");
    e.set_pc(Address::new(RAM_SP, 0x1000));
    assert_eq!(jit.run(&mut e, 3).expect("run2"), EmuExit::StepLimit);
    assert_eq!(e.get_reg("A").expect("a"), 1 + 100 + 1);

    // Mode switch isolation and breakpoint must never be bypassed by IBTC.
    e.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x1004), &[0x01, 0, 0, 0])
        .expect("restore");
    let _inv2 = jit.invalidate_range(0x1004, 4).expect("inv2");
    e.mmu_mut().set_mmu_mode(MmuMode(1));
    e.set_reg("B", 0x1004).expect("b");
    e.set_reg("C", 0x1000).expect("c");
    e.set_pc(Address::new(RAM_SP, 0x1000));
    assert_eq!(jit.run(&mut e, 20).expect("sup"), EmuExit::StepLimit);
    e.add_breakpoint(Address::new(RAM_SP, 0x1004));
    e.set_reg("B", 0x1004).expect("b");
    e.set_reg("C", 0x1000).expect("c");
    e.set_pc(Address::new(RAM_SP, 0x1000));
    assert_eq!(
        jit.run(&mut e, 100).expect("bp"),
        EmuExit::Breakpoint(Address::new(RAM_SP, 0x1004))
    );
}

#[test]
fn store_quad_success_rmw_forwarding_psrldq_and_dynamic_shr() {
    // Non-faulting 32-byte StoreRamQuad executes in Tier-2 with zero bailouts.
    let qdec: Arc<dyn Decoder> = Arc::new(SingleOpDecoder {
        isa: make_isa(ArchId::Aarch64),
        ops: vec![
            pi_mem(PcodeOp::Store, None, vec![c(1, 8), r(R_A, 8), r(R_B, 16)]),
            pi(PcodeOp::IntAdd, Some(u(0, 8)), vec![r(R_A, 8), c(16, 8)]),
            pi_mem(PcodeOp::Store, None, vec![c(1, 8), u(0, 8), r(R_C, 16)]),
        ],
        mnemonic: "stpq_ok",
    });
    let mut qe = Emulator::new(qdec, EmulatorConfig::default());
    qe.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x1000),
            0x1000,
            PagePerm::RX | PagePerm::INIT,
        )
        .expect("code");
    qe.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x2000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("data");
    qe.set_reg("A", 0x2000).expect("a");
    qe.set_reg("B", 0x1111_2222_3333_4444_5555_6666_7777_8888)
        .expect("b");
    qe.set_reg("C", 0x9999_AAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000)
        .expect("c");
    qe.set_pc(Address::new(RAM_SP, 0x1000));
    let mut qjit = t2_only_jit();
    assert_eq!(qjit.run(&mut qe, 1).expect("run_ok"), EmuExit::StepLimit);
    assert_eq!(qjit.stats().tier2_insns, 1);
    assert_eq!(qjit.stats().bailouts, 0);
    let mut out32 = [0u8; 32];
    qe.mmu_mut()
        .read_bytes(Address::new(RAM_SP, 0x2000), &mut out32)
        .expect("rd32");
    assert_eq!(
        &out32[..16],
        &0x1111_2222_3333_4444_5555_6666_7777_8888u128.to_le_bytes()
    );
    assert_eq!(
        &out32[16..],
        &0x9999_AAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000u128.to_le_bytes()
    );

    // RMW `ADD [A], 1` with trailing reload of `[A]` forwards and executes in Tier-2.
    let rmw_dec: Arc<dyn Decoder> = Arc::new(SingleOpDecoder {
        isa: make_isa(ArchId::X86_64),
        ops: vec![
            pi_mem(PcodeOp::Load, Some(u(0, 8)), vec![c(1, 8), r(R_A, 8)]),
            pi_mem(PcodeOp::Load, Some(u(0, 8)), vec![c(1, 8), r(R_A, 8)]),
            pi(PcodeOp::IntAdd, Some(u(0, 8)), vec![u(0, 8), c(1, 8)]),
            pi_mem(PcodeOp::Store, None, vec![c(1, 8), r(R_A, 8), u(0, 8)]),
            pi_mem(PcodeOp::Load, Some(u(0, 8)), vec![c(1, 8), r(R_A, 8)]),
            pi(PcodeOp::IntEqual, Some(r(R_ZF, 1)), vec![u(0, 8), c(0, 8)]),
        ],
        mnemonic: "ADD",
    });
    let mut re = Emulator::new(rmw_dec, EmulatorConfig::default());
    re.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x1000),
            0x1000,
            PagePerm::RX | PagePerm::INIT,
        )
        .expect("code");
    re.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x2000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("data");
    re.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x2000), &41u64.to_le_bytes())
        .expect("wr");
    re.set_reg("A", 0x2000).expect("a");
    re.set_pc(Address::new(RAM_SP, 0x1000));
    let mut rjit = t2_only_jit();
    assert_eq!(rjit.run(&mut re, 1).expect("rmw"), EmuExit::StepLimit);
    assert_eq!(rjit.stats().tier2_insns, 1);
    assert_eq!(rjit.stats().bailouts, 0);
    let mut buf = [0u8; 8];
    re.mmu_mut()
        .read_bytes(Address::new(RAM_SP, 0x2000), &mut buf)
        .expect("rd");
    assert_eq!(u64::from_le_bytes(buf), 42);

    // PSRLDQ `IntMult(8, 8)` -> `IntRight(A:16, u0)` compiles directly in Tier-2.
    let pdec: Arc<dyn Decoder> = Arc::new(SingleOpDecoder {
        isa: make_isa(ArchId::X86_64),
        ops: vec![
            pi(PcodeOp::IntMult, Some(u(0, 4)), vec![c(8, 4), c(8, 4)]),
            pi(
                PcodeOp::IntRight,
                Some(r(R_C, 16)),
                vec![r(R_A, 16), u(0, 4)],
            ),
        ],
        mnemonic: "PSRLDQ",
    });
    let mut pe = Emulator::new(pdec, EmulatorConfig::default());
    pe.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x1000),
            0x1000,
            PagePerm::RX | PagePerm::INIT,
        )
        .expect("code");
    pe.set_reg("A", 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00)
        .expect("a");
    pe.set_pc(Address::new(RAM_SP, 0x1000));
    let mut pjit = t2_only_jit();
    assert_eq!(pjit.run(&mut pe, 1).expect("psrldq"), EmuExit::StepLimit);
    assert_eq!(pjit.stats().tier2_insns, 1);
    assert_eq!(pe.get_reg("C").expect("c"), 0x1122_3344_5566_7788);

    // Dynamic `SHR` with inverted SLEIGH `OF` matches `gndli-emu`'s `X86ShiftOfFixup` for cnt 0/1/2.
    let sdec: Arc<dyn Decoder> = Arc::new(SingleOpDecoder {
        isa: make_isa(ArchId::X86_64),
        ops: vec![
            pi(PcodeOp::Copy, Some(u(0, 4)), vec![r(R_A, 4)]),
            pi(
                PcodeOp::IntRight,
                Some(r(R_A, 4)),
                vec![r(R_A, 4), r(R_B, 1)],
            ),
            // Deliberately write inverted/corrupt OF like upstream Ghidra `ia.sinc:2218`.
            pi(PcodeOp::Copy, Some(r(R_OF, 1)), vec![c(1, 1)]),
        ],
        mnemonic: "SHR",
    });
    let mut s0 = Emulator::new(Arc::clone(&sdec), EmulatorConfig::default());
    let mut s2 = Emulator::new(sdec, EmulatorConfig::default());
    for emu in [&mut s0, &mut s2] {
        emu.mmu_mut()
            .map_range(
                Address::new(RAM_SP, 0x1000),
                0x1000,
                PagePerm::RX | PagePerm::INIT,
            )
            .expect("code");
    }
    let mut sjit = t2_only_jit();
    for val in [0u128, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF] {
        for cnt in [0u128, 1, 2, 31] {
            for prev_of in [0u128, 1] {
                for emu in [&mut s0, &mut s2] {
                    emu.set_reg("A", val).expect("a");
                    emu.set_reg("B", cnt).expect("b");
                    emu.set_reg("OF", prev_of).expect("of");
                    emu.set_pc(Address::new(RAM_SP, 0x1000));
                }
                let _e0 = s0.step_insn();
                let _e2 = sjit.run(&mut s2, 1).expect("shr");
                assert_eq!(
                    s0.get_reg("A").expect("a0"),
                    s2.get_reg("A").expect("a2"),
                    "SHR A val={val:#x} cnt={cnt} prev_of={prev_of}"
                );
                assert_eq!(
                    s0.get_reg("OF").expect("o0"),
                    s2.get_reg("OF").expect("o2"),
                    "SHR OF val={val:#x} cnt={cnt} prev_of={prev_of}"
                );
            }
        }
    }
    assert!(sjit.stats().tier2_insns >= 40 && sjit.stats().bailouts == 0);
}

#[test]
fn float32_binary_const_fdiv_and_store_quad_base_clobber_guard() {
    let f32_vals: &[u32] = &[
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x007F_FFFF,
        0x0080_0000,
        0x3F80_0000,
        0xBF80_0000,
        0x4040_0000,
        0x7F7F_FFFF,
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_0000,
        0x7F80_0001,
    ];
    let fp = FpConfig::default();
    for (op, osz, name) in [
        (PcodeOp::FloatAdd, 4u32, "fadd32"),
        (PcodeOp::FloatSub, 4, "fsub32"),
        (PcodeOp::FloatMult, 4, "fmul32"),
        (PcodeOp::FloatDiv, 4, "fdiv32"),
        (PcodeOp::FloatEqual, 1, "feq32"),
        (PcodeOp::FloatLess, 1, "flt32"),
    ] {
        let dec: Arc<dyn Decoder> = Arc::new(SingleOpDecoder {
            isa: make_isa(ArchId::X86_64),
            ops: vec![pi(op, Some(r(R_C, osz)), vec![r(R_A, 4), r(R_B, 4)])],
            mnemonic: name,
        });
        let mut e0 = Emulator::new(Arc::clone(&dec), EmulatorConfig::default());
        let mut e2 = Emulator::new(dec, EmulatorConfig::default());
        for emu in [&mut e0, &mut e2] {
            emu.mmu_mut()
                .map_range(
                    Address::new(RAM_SP, 0x1000),
                    0x1000,
                    PagePerm::RX | PagePerm::INIT,
                )
                .expect("code");
        }
        let mut jit = t2_only_jit();
        for &a in f32_vals {
            for &b in f32_vals {
                for emu in [&mut e0, &mut e2] {
                    emu.set_reg("A", u128::from(a)).expect("a");
                    emu.set_reg("B", u128::from(b)).expect("b");
                    emu.set_reg("C", 0).expect("c");
                    emu.cpu_mut().fp = fp;
                    emu.set_pc(Address::new(RAM_SP, 0x1000));
                }
                let _x0 = e0.step_insn();
                let _x2 = jit.run(&mut e2, 1).expect("run");
                assert_eq!(
                    e0.get_reg("C").expect("c0"),
                    e2.get_reg("C").expect("c2"),
                    "{name}"
                );
                assert_eq!(e0.cpu().fp.flags, e2.cpu().fp.flags, "{name} flags");
            }
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        assert!(
            jit.stats().tier2_compiles >= 1 && jit.stats().tier2_insns >= 30,
            "{name}: expected real Tier-2 execution, got {:?}",
            jit.stats()
        );
    }

    // Constant-operand `1.0 / 3.0` must still preserve `INEXACT` under strict_softfloat.
    run_single_t0_vs_t2(
        vec![pi(
            PcodeOp::FloatDiv,
            Some(r(R_C, 8)),
            vec![c(1.0f64.to_bits(), 8), c(3.0f64.to_bits(), 8)],
        )],
        "fdiv_const",
        ArchId::X86_64,
        0,
        0,
        fp,
    );

    // Two 16-byte stores separated by a base-register clobber must NOT falsely coalesce into a
    // single contiguous StoreRamQuad (must write 0x2020 and 0x2050, NOT 0x2020 and 0x2030).
    let bdec: Arc<dyn Decoder> = Arc::new(SingleOpDecoder {
        isa: make_isa(ArchId::Aarch64),
        ops: vec![
            pi(PcodeOp::IntAdd, Some(u(0, 8)), vec![r(R_A, 8), c(0x20, 8)]),
            pi_mem(PcodeOp::Store, None, vec![c(1, 8), u(0, 8), r(R_B, 16)]),
            pi(
                PcodeOp::IntAdd,
                Some(r(R_A, 8)),
                vec![r(R_A, 8), c(0x20, 8)],
            ),
            pi(PcodeOp::IntAdd, Some(u(8, 8)), vec![r(R_A, 8), c(0x30, 8)]),
            pi_mem(PcodeOp::Store, None, vec![c(1, 8), u(8, 8), r(R_C, 16)]),
        ],
        mnemonic: "stp_clob",
    });
    let mut b0 = Emulator::new(Arc::clone(&bdec), EmulatorConfig::default());
    let mut b2 = Emulator::new(bdec, EmulatorConfig::default());
    for emu in [&mut b0, &mut b2] {
        emu.mmu_mut()
            .map_range(
                Address::new(RAM_SP, 0x1000),
                0x1000,
                PagePerm::RX | PagePerm::INIT,
            )
            .expect("code");
        emu.mmu_mut()
            .map_range(
                Address::new(RAM_SP, 0x2000),
                0x1000,
                PagePerm::RW | PagePerm::INIT,
            )
            .expect("data");
        emu.set_reg("A", 0x2000).expect("a");
        emu.set_reg("B", 0xAAAA_AAAA_AAAA_AAAA_AAAA_AAAA_AAAA_AAAA)
            .expect("b");
        emu.set_reg("C", 0xBBBB_BBBB_BBBB_BBBB_BBBB_BBBB_BBBB_BBBB)
            .expect("c");
        emu.set_pc(Address::new(RAM_SP, 0x1000));
    }
    let _r0 = b0.step_insn();
    let mut bjit = t2_only_jit();
    let _r2 = bjit.run(&mut b2, 1).expect("b2");
    let (mut m0, mut m2) = ([0u8; 0x80], [0u8; 0x80]);
    b0.mmu_mut()
        .read_bytes(Address::new(RAM_SP, 0x2000), &mut m0)
        .expect("m0");
    b2.mmu_mut()
        .read_bytes(Address::new(RAM_SP, 0x2000), &mut m2)
        .expect("m2");
    assert_eq!(m0, m2);
}

#[test]
fn review_689_ibtc_u64_max_sentinel_and_write_only_store_load_guard() {
    // 1. BLOCKER: indirect branch targeting `u64::MAX` while IBTC is allocated and slot `0x7FF`
    // is `IbtcEntry::EMPTY { pc: u64::MAX, entry: 0 }` must NOT tail-call host NULL (SIGSEGV).
    let dec: Arc<dyn Decoder> = Arc::new(IbtcDecoder(make_isa(ArchId::X86_64)));
    let mut e = Emulator::new(dec, EmulatorConfig::default());
    e.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("code");
    e.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x1000), &[0x01, 0, 0, 0])
        .expect("wr");
    e.set_reg("A", 0).expect("a");
    e.set_reg("B", u128::from(u64::MAX)).expect("b");
    e.set_reg("C", 0x1000).expect("c");
    e.set_pc(Address::new(RAM_SP, 0x1000));
    let mut jit = t2_only_jit();
    // Step 1 executes 0x1000 (populates IBTC with 0x1000, swaps C=u64::MAX, branches to u64::MAX);
    // step 2 fetches u64::MAX and must report a clean MemFault instead of crashing.
    let ex = jit.run(&mut e, 2).expect("no-crash");
    assert!(
        matches!(ex, EmuExit::MemFault { .. }),
        "expected clean MemFault at u64::MAX, got {ex:?}"
    );
    assert_eq!(e.pc().offset, u64::MAX);

    // 2. MAJOR: `StoreRam -> LoadRam` without a prior read must NOT be forwarded, preserving
    // `NoRead` on a write-only page.
    let wo_dec: Arc<dyn Decoder> = Arc::new(SingleOpDecoder {
        isa: make_isa(ArchId::X86_64),
        ops: vec![
            pi_mem(PcodeOp::Store, None, vec![c(1, 8), r(R_A, 8), c(0x1234, 8)]),
            pi_mem(PcodeOp::Load, Some(r(R_C, 8)), vec![c(1, 8), r(R_A, 8)]),
        ],
        mnemonic: "STLD",
    });
    let mut we = Emulator::new(wo_dec, EmulatorConfig::default());
    we.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x1000),
            0x1000,
            PagePerm::RX | PagePerm::INIT,
        )
        .expect("code");
    we.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x2000),
            0x1000,
            PagePerm::WRITE | PagePerm::INIT,
        )
        .expect("wo");
    we.set_reg("A", 0x2000).expect("a");
    we.set_reg("C", 0xCAFE).expect("c");
    we.set_pc(Address::new(RAM_SP, 0x1000));
    let mut wjit = t2_only_jit();
    let wex = wjit.run(&mut we, 1).expect("wo-run");
    assert!(
        matches!(
            wex,
            EmuExit::MemFault {
                kind: MemFaultKind::NoRead,
                ..
            }
        ),
        "expected NoRead fault on write-only Store->Load, got {wex:?}"
    );
    assert_eq!(we.get_reg("C").expect("c"), 0xCAFE);
}
