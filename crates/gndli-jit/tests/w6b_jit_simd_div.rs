// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-6B JIT SIMD `CALLOTHER`, x86 `DIV`/`IDIV`, and RW TLB cache regression tests.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{EmuExit, Emulator, EmulatorConfig, PagePerm};
use gndli_jit::{JitConfig, JitEngine, TierPolicy};
use gndli_sleigh::{
    CompiledIsa, ContextFieldDef, ContextState, DecodedInst, Decoder, IsaInfo, LanguageRegistry,
    PcodeInst, PcodeOp, RegisterDef, RegisterMap, SleighError, SpaceDef, UserOpId,
};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);
const AUX_SP: AddressSpaceId = AddressSpaceId(4);

const R_A: u64 = 0;
const R_B: u64 = 16;
const R_C: u64 = 32;
const R_D: u64 = 48;
const R_PC: u64 = 64;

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
fn pi_store(space: AddressSpaceId, addr: Varnode, val: Varnode) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::Store,
        output: None,
        inputs: vec![c(u64::from(space.0), 8), addr, val],
        target_space: Some(space),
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
    insts: BTreeMap<u64, DecodedInst>,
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
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let mut d = self
            .insts
            .get(&addr.offset)
            .cloned()
            .ok_or_else(|| SleighError::Compile(format!("missing inst at {addr}")))?;
        if bytes.first() == Some(&0xEE) {
            d.ops = vec![pi(PcodeOp::Copy, Some(r(R_A, 8)), vec![c(0xCAFE, 8)])];
        }
        d.addr = addr;
        d.next_context = ctx;
        Ok(d)
    }
}

fn make_info(arch: ArchId, userops: &[&str]) -> Arc<IsaInfo> {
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
        SpaceDef {
            id: AUX_SP,
            name: "aux".to_string(),
            kind: AddressSpaceKind::Ram,
            addr_bytes: 8,
            wordsize: 1,
            is_default: false,
            big_endian: false,
        },
    ];
    let regs = RegisterMap::new(
        REG_SP,
        vec![
            RegisterDef {
                name: "A".to_string(),
                offset: R_A,
                size: 8,
            },
            RegisterDef {
                name: "A_HI".to_string(),
                offset: R_A + 8,
                size: 8,
            },
            RegisterDef {
                name: "B".to_string(),
                offset: R_B,
                size: 8,
            },
            RegisterDef {
                name: "B_HI".to_string(),
                offset: R_B + 8,
                size: 8,
            },
            RegisterDef {
                name: "C".to_string(),
                offset: R_C,
                size: 8,
            },
            RegisterDef {
                name: "C_HI".to_string(),
                offset: R_C + 8,
                size: 8,
            },
            RegisterDef {
                name: "D".to_string(),
                offset: R_D,
                size: 8,
            },
            RegisterDef {
                name: "D_HI".to_string(),
                offset: R_D + 8,
                size: 8,
            },
            RegisterDef {
                name: "PC".to_string(),
                offset: R_PC,
                size: 8,
            },
        ],
    );
    Arc::new(IsaInfo {
        language_id: "w6b:LE:64:default".to_string(),
        arch,
        endian: Endianness::Little,
        addr_bits: 64,
        spaces,
        default_space: RAM_SP,
        const_space: CONST_SP,
        unique_space: UNIQ_SP,
        register_space: REG_SP,
        registers: regs,
        user_ops: userops.iter().map(|s| (*s).to_string()).collect(),
        context_fields: Vec::<ContextFieldDef>::new(),
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        program_counter: Some("PC".to_string()),
        stack_pointer: None,
        max_inst_len: 15,
        unique_base: 0x100,
        unique_mask: 0,
    })
}

fn inst(pc: u64, mnem: &str, ops: Vec<PcodeInst>) -> DecodedInst {
    DecodedInst {
        addr: Address::new(RAM_SP, pc),
        len: 4,
        mnemonic: mnem.to_string(),
        operands_text: String::new(),
        ops,
        delay_slot_bytes: 0,
        next_context: ContextState::ZERO,
        context_commits: Vec::new(),
    }
}

fn eager_t2_cfg() -> JitConfig {
    JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: u64::MAX,
            t2_threshold: 1,
        },
        enable_t1: false,
        enable_t2: true,
        enable_chaining: true,
        ..JitConfig::default()
    }
}

fn load_sla_v4(lang_id: &str) -> Option<Arc<CompiledIsa>> {
    let dir = std::env::var_os("GONDELI_GHIDRA_SLA_DIR")?;
    let mut reg = LanguageRegistry::new();
    let count = reg
        .scan_processors_dir(std::path::Path::new(&dir))
        .expect("scan processors dir");
    assert!(count > 0);
    let loaded = reg.load_language(lang_id, None).expect("load language");
    Some(Arc::new(loaded))
}

#[test]
fn real_x86_64_div_idiv_32_64_and_overflow_parity() {
    let Some(isa) = load_sla_v4("x86:LE:64:default") else {
        return;
    };
    // 0: f7 f1 (div ecx)
    // 2: f7 f9 (idiv ecx)
    // 4: 48 f7 f1 (div rcx)
    // 7: 48 f7 f9 (idiv rcx)
    let cases: &[(&[u8], u64, u64, u64)] = &[
        (&[0xF7, 0xF1], 100, 0, 7),
        (&[0xF7, 0xF1], 0xFFFF_FFFF, 0xFFFF_FFFE, 0xFFFF_FFFF),
        (&[0xF7, 0xF1], 1, 1, 1), // overflow #DE
        (&[0xF7, 0xF1], 1, 0, 0), // div-by-zero #DE
        (&[0xF7, 0xF9], (-100i32 as u32) as u64, 0xFFFF_FFFF, 7),
        (&[0xF7, 0xF9], 0x8000_0000, 0xFFFF_FFFF, 0xFFFF_FFFF), // INT32_MIN / -1 #DE
        (&[0x48, 0xF7, 0xF1], 1_000_000_007, 0, 13),
        (&[0x48, 0xF7, 0xF1], 0, 5, 10),
        (&[0x48, 0xF7, 0xF1], 0, 10, 10), // overflow #DE
        (
            &[0x48, 0xF7, 0xF9],
            (-1_000_000_007i64) as u64,
            u64::MAX,
            13,
        ),
        (&[0x48, 0xF7, 0xF9], 0, 2, 10), // wide positive 128-bit
        (&[0x48, 0xF7, 0xF9], i64::MIN as u64, u64::MAX, u64::MAX), // INT64_MIN / -1 #DE
        (&[0x48, 0xF7, 0xF9], 1, 0, 0),  // div-by-zero #DE
    ];
    for &(code, rax, rdx, rcx) in cases {
        let sp = isa.info().default_space;
        let mk = || {
            let mut e = Emulator::from_compiled_isa(Arc::clone(&isa));
            e.mmu_mut()
                .map_range(
                    Address::new(sp, 0x1000),
                    0x1000,
                    PagePerm::RWX | PagePerm::INIT,
                )
                .expect("map");
            e.mmu_mut()
                .write_bytes(Address::new(sp, 0x1000), code)
                .expect("write");
            e.set_reg("RAX", u128::from(rax)).expect("rax");
            e.set_reg("RDX", u128::from(rdx)).expect("rdx");
            e.set_reg("RCX", u128::from(rcx)).expect("rcx");
            e.set_pc(Address::new(sp, 0x1000));
            e
        };
        let mut e0 = mk();
        let mut e2 = mk();
        let mut jit = JitEngine::new(eager_t2_cfg()).expect("jit");
        let x0 = e0.run(1);
        let x2 = jit.run(&mut e2, 1).expect("jit div");
        assert_eq!(
            x0, x2,
            "exit mismatch for {code:02x?} ({rax:#x}, {rdx:#x}, {rcx:#x})"
        );
        assert_eq!(
            e0.get_reg("RAX").expect("rax"),
            e2.get_reg("RAX").expect("rax")
        );
        assert_eq!(
            e0.get_reg("RDX").expect("rdx"),
            e2.get_reg("RDX").expect("rdx")
        );
    }
}

#[test]
fn extended_simd_and_bitop_callother_parity() {
    let userops = [
        "pmovmskb",
        "pcmpeqb",
        "pcmpeqw",
        "pcmpeqd",
        "pshufb",
        "pshufd",
        "pshuflw",
        "pshufhw",
        "pslldq",
        "psrldq",
        "psraw",
        "psrad",
        "punpcklbw",
        "punpckhwd",
        "a64_TBL",
        "NEON_ext",
        "NEON_rev32",
        "NEON_rev64",
        "NEON_cmeq",
        "NEON_umaxv",
        "NEON_uminv",
        "NEON_smaxv",
        "CountLeadingZeros",
        "BitCount",
    ];
    let ops_seq: Vec<(&str, Vec<PcodeInst>)> = vec![
        (
            "pmovmskb",
            vec![pi_callother(0, Some(r(R_C, 8)), vec![r(R_A, 16)])],
        ),
        (
            "pcmpeqb",
            vec![pi_callother(
                1,
                Some(r(R_C, 16)),
                vec![r(R_A, 16), r(R_B, 16)],
            )],
        ),
        (
            "pcmpeqw",
            vec![pi_callother(
                2,
                Some(r(R_C, 16)),
                vec![r(R_A, 16), r(R_B, 16)],
            )],
        ),
        (
            "pcmpeqd",
            vec![pi_callother(
                3,
                Some(r(R_C, 16)),
                vec![r(R_A, 16), r(R_B, 16)],
            )],
        ),
        (
            "pshufb",
            vec![pi_callother(
                4,
                Some(r(R_A, 16)),
                vec![r(R_A, 16), r(R_B, 16)],
            )],
        ),
        (
            "pshufd",
            vec![pi_callother(
                5,
                Some(r(R_C, 16)),
                vec![r(R_A, 16), c(0x1B, 8)],
            )],
        ),
        (
            "pshuflw",
            vec![pi_callother(
                6,
                Some(r(R_C, 16)),
                vec![r(R_C, 16), r(R_A, 16), c(0xB1, 8)],
            )],
        ),
        (
            "pshufhw",
            vec![pi_callother(
                7,
                Some(r(R_C, 16)),
                vec![r(R_C, 16), r(R_A, 16), c(0x4E, 8)],
            )],
        ),
        (
            "pslldq",
            vec![pi_callother(8, Some(r(R_C, 16)), vec![r(R_A, 16), c(5, 8)])],
        ),
        (
            "psrldq",
            vec![pi_callother(
                9,
                Some(r(R_C, 16)),
                vec![r(R_A, 16), c(11, 8)],
            )],
        ),
        (
            "psraw",
            vec![pi_callother(
                10,
                Some(r(R_C, 16)),
                vec![r(R_A, 16), c(5, 8)],
            )],
        ),
        (
            "psrad",
            vec![pi_callother(
                11,
                Some(r(R_C, 16)),
                vec![r(R_A, 16), c(40, 8)],
            )],
        ),
        (
            "punpcklbw",
            vec![pi_callother(
                12,
                Some(r(R_C, 16)),
                vec![r(R_A, 16), r(R_B, 16)],
            )],
        ),
        (
            "punpckhwd",
            vec![pi_callother(
                13,
                Some(r(R_C, 16)),
                vec![r(R_A, 16), r(R_B, 16)],
            )],
        ),
        (
            "a64_TBL",
            vec![pi_callother(
                14,
                Some(r(R_C, 16)),
                vec![r(R_D, 16), r(R_A, 16), r(R_B, 16)],
            )],
        ),
        (
            "NEON_ext",
            vec![pi_callother(
                15,
                Some(r(R_C, 16)),
                vec![r(R_A, 16), r(R_B, 16), c(7, 1), c(1, 1)],
            )],
        ),
        (
            "NEON_rev32",
            vec![pi_callother(
                16,
                Some(r(R_C, 16)),
                vec![r(R_A, 16), c(1, 1)],
            )],
        ),
        (
            "NEON_rev64",
            vec![pi_callother(
                17,
                Some(r(R_C, 16)),
                vec![r(R_A, 16), c(2, 1)],
            )],
        ),
        (
            "NEON_cmeq",
            vec![pi_callother(
                18,
                Some(r(R_C, 16)),
                vec![r(R_A, 16), r(R_B, 16), c(8, 1)],
            )],
        ),
        (
            "NEON_umaxv",
            vec![pi_callother(19, Some(r(R_C, 1)), vec![r(R_A, 16), c(1, 1)])],
        ),
        (
            "NEON_uminv",
            vec![pi_callother(20, Some(r(R_C, 2)), vec![r(R_A, 16), c(2, 1)])],
        ),
        (
            "NEON_smaxv",
            vec![pi_callother(21, Some(r(R_C, 4)), vec![r(R_A, 16), c(4, 1)])],
        ),
        (
            "clz",
            vec![pi_callother(22, Some(r(R_C, 8)), vec![r(R_A, 8)])],
        ),
        (
            "cnt",
            vec![pi_callother(23, Some(r(R_C, 4)), vec![r(R_A, 8)])],
        ),
    ];
    for (idx, (name, ops)) in ops_seq.into_iter().enumerate() {
        let info = make_info(ArchId::X86_64, &userops);
        let mut map = BTreeMap::new();
        map.insert(CODE_BASE, inst(CODE_BASE, name, ops));
        let dec: Arc<dyn Decoder> = Arc::new(TableDecoder {
            info,
            insts: map,
            digest: [idx as u8; 32],
        });
        let mk = || {
            let mut e = Emulator::new(Arc::clone(&dec), EmulatorConfig::default());
            e.mmu_mut()
                .map_range(
                    Address::new(RAM_SP, CODE_BASE),
                    0x1000,
                    PagePerm::RWX | PagePerm::INIT,
                )
                .expect("map");
            e.set_reg("A", 0x8001_FE00_7F80_00FF).expect("a");
            e.set_reg("A_HI", 0xFF7F_0080_1234_89AB).expect("ah");
            e.set_reg("B", 0x800F_0001_0E07_FF02).expect("b");
            e.set_reg("B_HI", 0xFF7F_0080_1005_031F).expect("bh");
            e.set_reg("C", 0xAAAA_BBBB_CCCC_DDDD).expect("c");
            e.set_reg("C_HI", 0x1111_2222_3333_4444).expect("ch");
            e.set_reg("D", 0xDEAD_BEEF_CAFE_BABE).expect("d");
            e.set_reg("D_HI", 0x0123_4567_89AB_CDEF).expect("dh");
            e.set_pc(Address::new(RAM_SP, CODE_BASE));
            e
        };
        let mut e0 = mk();
        let mut e2 = mk();
        let mut jit = JitEngine::new(eager_t2_cfg()).expect("jit");
        assert_eq!(e0.run(1), EmuExit::StepLimit, "{name} t0");
        assert_eq!(
            jit.run(&mut e2, 1).expect("t2"),
            EmuExit::StepLimit,
            "{name} t2"
        );
        assert_eq!(
            jit.stats().tier2_insns,
            1,
            "{name} must run inline in Tier-2"
        );
        assert_eq!(
            e0.cpu().arch_digest(),
            e2.cpu().arch_digest(),
            "{name} digest mismatch"
        );
    }
}

#[test]
fn rw_tlb_cache_read_slow_tail_does_not_zero_write_addend() {
    // Regression test for the shared `addend` variable bug found on `json_parse`:
    // 1. Load [A] (page P, RW) -> populates read & write `tlb_cache` entries for base A.
    // 2. Load [A + 0x1000] (page Q, different page!) -> hits read cache miss & slow tail,
    //    which invalidates the read `(tag, addend)` pair.
    // 3. Store [A + 8] = 0x1234 (still page P) -> MUST use its own intact write `addend` (not 0).
    let info = make_info(ArchId::X86_64, &[]);
    let mut map = BTreeMap::new();
    map.insert(
        CODE_BASE,
        inst(CODE_BASE, "LD0", vec![pi_load(r(R_B, 8), r(R_A, 8))]),
    );
    map.insert(
        CODE_BASE + 4,
        inst(
            CODE_BASE + 4,
            "LD_NEXT_PAGE",
            vec![
                pi(
                    PcodeOp::IntAdd,
                    Some(r(R_D, 8)),
                    vec![r(R_A, 8), c(0x1000, 8)],
                ),
                pi_load(r(R_C, 8), r(R_D, 8)),
            ],
        ),
    );
    map.insert(
        CODE_BASE + 8,
        inst(
            CODE_BASE + 8,
            "ST_SAME_PAGE",
            vec![
                pi(PcodeOp::IntAdd, Some(r(R_D, 8)), vec![r(R_A, 8), c(8, 8)]),
                pi_store(RAM_SP, r(R_D, 8), c(0x1234_5678, 8)),
            ],
        ),
    );
    let dec: Arc<dyn Decoder> = Arc::new(TableDecoder {
        info,
        insts: map,
        digest: [0x77u8; 32],
    });
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, CODE_BASE),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("code");
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, DATA_BASE),
            0x2000,
            PagePerm::READ | PagePerm::WRITE | PagePerm::INIT,
        )
        .expect("data");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, DATA_BASE), &0xAAAAu64.to_le_bytes())
        .expect("w0");
    emu.mmu_mut()
        .write_bytes(
            Address::new(RAM_SP, DATA_BASE + 0x1000),
            &0xBBBBu64.to_le_bytes(),
        )
        .expect("w1");
    emu.set_reg("A", u128::from(DATA_BASE)).expect("A");
    emu.set_pc(Address::new(RAM_SP, CODE_BASE));
    let mut jit = JitEngine::new(eager_t2_cfg()).expect("jit");
    assert_eq!(jit.run(&mut emu, 3).expect("run"), EmuExit::StepLimit);
    assert_eq!(jit.stats().tier2_insns, 3);
    assert_eq!(emu.get_reg("B").expect("B"), 0xAAAA);
    assert_eq!(emu.get_reg("C").expect("C"), 0xBBBB);
    let mut out = [0u8; 8];
    emu.mmu()
        .read_bytes_ro(Address::new(RAM_SP, DATA_BASE + 8), &mut out)
        .expect("read");
    assert_eq!(u64::from_le_bytes(out), 0x1234_5678);
}
