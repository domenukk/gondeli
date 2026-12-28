//! Integration tests for Wave-3 JIT speed & soundness improvements:
//! - `P2-12`: `JitEngine::flush_data_tlbs` (preserves compiled blocks on data-only remaps;
//!   invalidates & unchains immediately on executable `VA -> PA` remaps, `NX`/unmap, hugepage
//!   remaps, `paging_enabled` flips, and lazily validates inactive `MmuMode`s).
//! - Direct-PC write-then-read (`ret`/`br`/`blr`) compiled natively without bailout.
//! - Atomic 16-byte `StoreRamPair` (aligned, unaligned, cross-page success & fault rollback).
//! - Safe `CALLOTHER` no-op elision & `DC_ZVA` (`ZeroCacheLine`) with `INTERCEPT_CALLOTHER` guard,
//!   while `InstructionSynchronizationBarrier` and `WaitForEvent` still bail out to Tier-0.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, MmuMode, Varnode};
use gndli_emu::{
    EmuExit, Emulator, EmulatorConfig, MemFaultKind, PagePerm, PhysReadCallback, PhysWriteCallback,
    VaAccess, VaTranslation, VaTranslator,
};
use gndli_jit::{INTERCEPT_CALLOTHER, JitConfig, JitEngine, TierPolicy};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);

const R_X0: u64 = 0;
const R_X1: u64 = 8;
const R_X2: u64 = 16;
const R_SP: u64 = 24;
const R_LR: u64 = 32;
const R_PC: u64 = 40;

const UOP_DMB: u32 = 0;
const UOP_PREFETCH: u32 = 1;
const UOP_ISB: u32 = 2;
const UOP_WFE: u32 = 3;
const UOP_DC_ZVA: u32 = 4;
const UOP_CLREX: u32 = 5;
const UOP_EXCL_PASS: u32 = 6;
const UOP_EXCL_STAT: u32 = 7;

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

const fn ram(offset: u64) -> Varnode {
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

fn uop(id: u32, extra: Vec<Varnode>) -> PcodeInst {
    let mut inputs = vec![c(u64::from(id), 4)];
    inputs.extend(extra);
    PcodeInst {
        op: PcodeOp::CallOther,
        output: None,
        inputs,
        target_space: None,
        user_op: Some(UserOpId(id)),
    }
}

struct SynthA64 {
    info: IsaInfo,
}

impl SynthA64 {
    fn new() -> Self {
        let regs = vec![
            ("x0", R_X0),
            ("x1", R_X1),
            ("x2", R_X2),
            ("sp", R_SP),
            ("x30", R_LR),
            ("pc", R_PC),
        ]
        .into_iter()
        .map(|(name, offset)| RegisterDef {
            name: name.to_string(),
            offset,
            size: 8,
        })
        .collect();
        let info = IsaInfo {
            language_id: "w3-synth-a64:LE:64:default".to_string(),
            arch: ArchId::Aarch64,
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
            registers: RegisterMap::new(REG_SP, regs),
            context_fields: Vec::new(),
            user_ops: vec![
                "DataMemoryBarrier".to_string(),
                "Hint_Prefetch".to_string(),
                "InstructionSynchronizationBarrier".to_string(),
                "WaitForEvent".to_string(),
                "DC_ZVA".to_string(),
                "ClearExclusiveLocal".to_string(),
                "ExclusiveMonitorPass".to_string(),
                "ExclusiveMonitorsStatus".to_string(),
            ],
            program_counter: Some("pc".to_string()),
            stack_pointer: Some("sp".to_string()),
            default_context: ContextState::default(),
            noflow_mask: ContextState::default(),
            max_inst_len: 4,
            unique_base: 0x1000,
            unique_mask: 0,
        };
        Self { info }
    }
}

impl Decoder for SynthA64 {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x33; 32]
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
        let w = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let opc = w & 0xff;
        let imm = i64::from((w as i32) >> 8) as u64;
        let (mnem, ops) = match opc {
            // 0x01: x0 += imm
            0x01 => (
                "add",
                vec![op(
                    PcodeOp::IntAdd,
                    Some(r(R_X0, 8)),
                    vec![r(R_X0, 8), c(imm, 8)],
                )],
            ),
            // 0x02: b imm (absolute)
            0x02 => ("b", vec![op(PcodeOp::Branch, None, vec![ram(imm)])]),
            // 0x03: ret (`pc = x30; return [pc]`)
            0x03 => (
                "ret",
                vec![
                    op(PcodeOp::Copy, Some(r(R_PC, 8)), vec![r(R_LR, 8)]),
                    op(PcodeOp::Return, None, vec![r(R_PC, 8)]),
                ],
            ),
            // 0x04: direct pc read (`x0 = pc`)
            0x04 => (
                "adr_pc",
                vec![op(PcodeOp::Copy, Some(r(R_X0, 8)), vec![r(R_PC, 8)])],
            ),
            // 0x05: x0 = *(u64*)x1
            0x05 => (
                "ldr",
                vec![PcodeInst {
                    op: PcodeOp::Load,
                    output: Some(r(R_X0, 8)),
                    inputs: vec![c(u64::from(RAM_SP.0), 8), r(R_X1, 8)],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            // 0x06: stp x1, x2, [sp, #imm]! (pre-index atomic 16-byte pair store)
            0x06 => (
                "stp",
                vec![
                    op(PcodeOp::Copy, Some(u(0, 8)), vec![r(R_X1, 8)]),
                    op(PcodeOp::Copy, Some(u(8, 8)), vec![r(R_X2, 8)]),
                    op(
                        PcodeOp::IntAdd,
                        Some(r(R_SP, 8)),
                        vec![r(R_SP, 8), c(imm, 8)],
                    ),
                    op(PcodeOp::IntAdd, Some(u(16, 8)), vec![r(R_SP, 8), c(8, 8)]),
                    PcodeInst {
                        op: PcodeOp::Store,
                        output: None,
                        inputs: vec![c(u64::from(RAM_SP.0), 8), r(R_SP, 8), u(0, 8)],
                        target_space: Some(RAM_SP),
                        user_op: None,
                    },
                    PcodeInst {
                        op: PcodeOp::Store,
                        output: None,
                        inputs: vec![c(u64::from(RAM_SP.0), 8), u(16, 8), u(8, 8)],
                        target_space: Some(RAM_SP),
                        user_op: None,
                    },
                ],
            ),
            // 0x07: dmb + prfm + clrex
            0x07 => ("dmb", vec![uop(UOP_DMB, vec![])]),
            0x08 => (
                "prfm",
                vec![
                    op(PcodeOp::IntAdd, Some(u(0, 8)), vec![r(R_X1, 8), c(64, 8)]),
                    uop(UOP_PREFETCH, vec![u(0, 8)]),
                ],
            ),
            0x09 => ("isb", vec![uop(UOP_ISB, vec![])]),
            0x0a => ("wfe", vec![uop(UOP_WFE, vec![])]),
            0x0b => ("dc", vec![uop(UOP_DC_ZVA, vec![r(R_X1, 8)])]),
            0x0c => ("clrex", vec![uop(UOP_CLREX, vec![])]),
            // 0x0d: nop
            0x0d => ("nop", vec![]),
            // 0x0e: conditional PC overwrite (`if (x1 != 0) goto +2; pc = x30; x0 = pc`)
            0x0e => (
                "cbranch_pc",
                vec![
                    op(PcodeOp::CBranch, None, vec![c(2, 4), r(R_X1, 1)]),
                    op(PcodeOp::Copy, Some(r(R_PC, 8)), vec![r(R_LR, 8)]),
                    op(PcodeOp::Copy, Some(r(R_X0, 8)), vec![r(R_PC, 8)]),
                ],
            ),
            // 0x0f: ldxr x0, [x1]
            0x0f => (
                "ldxr",
                vec![PcodeInst {
                    op: PcodeOp::Load,
                    output: Some(r(R_X0, 8)),
                    inputs: vec![c(u64::from(RAM_SP.0), 8), r(R_X1, 8)],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            // 0x10: stxr w2, x0, [x1]
            0x10 => (
                "stxr",
                vec![
                    op(PcodeOp::Copy, Some(u(0, 1)), vec![c(1, 1)]),
                    PcodeInst {
                        op: PcodeOp::CallOther,
                        output: Some(u(1, 1)),
                        inputs: vec![c(u64::from(UOP_EXCL_PASS), 4), r(R_X1, 8), c(8, 1)],
                        target_space: None,
                        user_op: Some(UserOpId(UOP_EXCL_PASS)),
                    },
                    op(PcodeOp::BoolNegate, Some(u(2, 1)), vec![u(1, 1)]),
                    op(PcodeOp::CBranch, None, vec![c(3, 4), u(2, 1)]),
                    PcodeInst {
                        op: PcodeOp::Store,
                        output: None,
                        inputs: vec![c(u64::from(RAM_SP.0), 8), r(R_X1, 8), r(R_X0, 8)],
                        target_space: Some(RAM_SP),
                        user_op: None,
                    },
                    PcodeInst {
                        op: PcodeOp::CallOther,
                        output: Some(u(0, 1)),
                        inputs: vec![c(u64::from(UOP_EXCL_STAT), 4)],
                        target_space: None,
                        user_op: Some(UserOpId(UOP_EXCL_STAT)),
                    },
                    op(PcodeOp::IntZExt, Some(r(R_X2, 8)), vec![u(0, 1)]),
                ],
            ),
            _ => {
                return Err(SleighError::NoMatch {
                    addr,
                    available: bytes.len(),
                });
            }
        };
        Ok(DecodedInst {
            addr,
            len: 4,
            mnemonic: mnem.to_string(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

const fn enc(opc: u8, imm: i32) -> [u8; 4] {
    ((opc as u32) | ((imm as u32) << 8)).to_le_bytes()
}

type PageMap = BTreeMap<(u8, u64), (u64, u64, bool, bool)>;

#[derive(Default)]
struct ModeTableTranslator {
    enabled: AtomicBool,
    active_mode: AtomicU8,
    walks: AtomicU64,
    // (mode, va_base) -> (pa_base, page_size, writable, executable)
    entries: Mutex<PageMap>,
}

impl ModeTableTranslator {
    fn map(&self, mode: u8, va_base: u64, pa_base: u64, page_size: u64, w: bool, x: bool) {
        self.entries
            .lock()
            .expect("lock")
            .insert((mode, va_base), (pa_base, page_size, w, x));
    }

    fn unmap(&self, mode: u8, va_base: u64) {
        self.entries.lock().expect("lock").remove(&(mode, va_base));
    }

    fn set_enabled(&self, on: bool) {
        self.enabled.store(on, Ordering::SeqCst);
    }

    fn set_mode(&self, mode: u8) {
        self.active_mode.store(mode, Ordering::SeqCst);
    }
}

impl VaTranslator for ModeTableTranslator {
    fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::SeqCst)
    }

    fn translate(
        &self,
        _space: AddressSpaceId,
        vaddr: u64,
        _access: VaAccess,
        _phys_read: PhysReadCallback<'_>,
        _phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        self.walks.fetch_add(1, Ordering::Relaxed);
        let mode = self.active_mode.load(Ordering::SeqCst);
        let guard = self.entries.lock().expect("lock");
        for (&(m, vb), &(pb, sz, w, x)) in guard.iter() {
            if m == mode && vaddr >= vb && vaddr < vb.saturating_add(sz) {
                return Ok(VaTranslation {
                    paddr: pb.wrapping_add(vaddr - vb),
                    page_size: sz,
                    writable: w,
                    executable: x,
                });
            }
        }
        Err(MemFaultKind::Unmapped)
    }
}

fn fast_jit(t1: u64, t2: u64) -> JitEngine {
    JitEngine::new(JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: t1,
            t2_threshold: t2,
        },
        ..JitConfig::default()
    })
    .expect("jit")
}

#[test]
fn flush_data_tlbs_keeps_code_on_data_remap_and_invalidates_exec_remap_and_chain() {
    let dec = Arc::new(SynthA64::new());
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    let tr = Arc::new(ModeTableTranslator::default());
    tr.set_enabled(true);
    tr.set_mode(1);

    // Physical pages: code A = 0x1_0000, code B1 = 0x2_0000, code B2 = 0x3_0000,
    // data D1 = 0x4_0000, data D2 = 0x5_0000.
    for pa in [0x1_0000u64, 0x2_0000, 0x3_0000, 0x4_0000, 0x5_0000] {
        emu.mmu_mut()
            .map_range(
                Address::new(RAM_SP, pa),
                0x1000,
                PagePerm::RWX | PagePerm::INIT,
            )
            .expect("map");
    }
    // VA 0x1000 -> PA 0x1_0000: b 0x2000
    emu.mmu_mut()
        .write_phys_raw(Address::new(RAM_SP, 0x1_0000), &enc(0x02, 0x2000))
        .expect("w");
    // PA 0x2_0000: ldr x0, [x1]; ret (via b 0x1000? use b 0x1000 loop)
    let mut b1 = Vec::new();
    b1.extend_from_slice(&enc(0x05, 0));
    b1.extend_from_slice(&enc(0x01, 10));
    b1.extend_from_slice(&enc(0x02, 0x1000));
    emu.mmu_mut()
        .write_phys_raw(Address::new(RAM_SP, 0x2_0000), &b1)
        .expect("w");
    // PA 0x3_0000: ldr x0, [x1]; add x0, #99; b 0x1000
    let mut b2 = Vec::new();
    b2.extend_from_slice(&enc(0x05, 0));
    b2.extend_from_slice(&enc(0x01, 99));
    b2.extend_from_slice(&enc(0x02, 0x1000));
    emu.mmu_mut()
        .write_phys_raw(Address::new(RAM_SP, 0x3_0000), &b2)
        .expect("w");
    emu.mmu_mut()
        .write_phys_raw(Address::new(RAM_SP, 0x4_0000), &5u64.to_le_bytes())
        .expect("w");
    emu.mmu_mut()
        .write_phys_raw(Address::new(RAM_SP, 0x5_0000), &1000u64.to_le_bytes())
        .expect("w");

    tr.map(1, 0x1000, 0x1_0000, 0x1000, false, true);
    tr.map(1, 0x2000, 0x2_0000, 0x1000, false, true);
    tr.map(1, 0x8000, 0x4_0000, 0x1000, true, false);
    emu.set_mmu_mode(MmuMode(1));
    emu.mmu_mut().set_translator(Some(tr.clone()));
    emu.set_reg("x1", 0x8000).expect("x1");
    emu.set_pc(Address::new(RAM_SP, 0x1000));

    let mut jit = fast_jit(1, 4);
    assert_eq!(jit.run(&mut emu, 40).expect("run"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("x0").expect("x0"), 15);
    assert!(jit.stats().tier2_compiles >= 1);
    let flushes_before = jit.stats().flushes;
    let t1_before = jit.stats().tier1_compiles;
    let t2_before = jit.stats().tier2_compiles;

    // 1. Data-only remap VA 0x8000: D1 (5) -> D2 (1000). Zero code blocks invalidated!
    tr.map(1, 0x8000, 0x5_0000, 0x1000, true, false);
    emu.mmu_mut().flush_all_tlbs();
    assert_eq!(jit.flush_data_tlbs(&emu).expect("flush data"), 0);
    assert_eq!(jit.stats().flushes, flushes_before);
    assert_eq!(jit.run(&mut emu, 40).expect("run2"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("x0").expect("x0"), 1010);
    assert_eq!(jit.stats().tier1_compiles, t1_before);
    assert_eq!(jit.stats().tier2_compiles, t2_before);

    // 2. Executable remap VA 0x2000: B1 (+10) -> B2 (+99). Must unchain A -> B1 & run B2!
    tr.map(1, 0x2000, 0x3_0000, 0x1000, false, true);
    emu.mmu_mut().flush_all_tlbs();
    let inv = jit.flush_data_tlbs(&emu).expect("flush exec remap");
    assert!(inv >= 1, "expected remapped executable block invalidated");
    assert_eq!(jit.stats().flushes, flushes_before);
    emu.set_pc(Address::new(RAM_SP, 0x1000));
    assert_eq!(jit.run(&mut emu, 40).expect("run3"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("x0").expect("x0"), 1099);

    // 3. Executable -> NX (executable = false) must invalidate and fault cleanly!
    tr.map(1, 0x2000, 0x3_0000, 0x1000, false, false);
    emu.mmu_mut().flush_all_tlbs();
    assert!(jit.flush_data_tlbs(&emu).expect("flush nx") >= 1);
    emu.set_pc(Address::new(RAM_SP, 0x1000));
    assert_eq!(
        jit.run(&mut emu, 4).expect("run nx"),
        EmuExit::MemFault {
            addr: Address::new(RAM_SP, 0x2000),
            kind: MemFaultKind::NoExec,
        }
    );

    // 4. Unmapped executable page must also invalidate and fault.
    tr.map(1, 0x2000, 0x3_0000, 0x1000, false, true);
    emu.mmu_mut().flush_all_tlbs();
    emu.set_pc(Address::new(RAM_SP, 0x2000));
    assert_eq!(jit.run(&mut emu, 3).expect("run4"), EmuExit::StepLimit);
    tr.unmap(1, 0x2000);
    emu.mmu_mut().flush_all_tlbs();
    let _inv2 = jit.flush_data_tlbs(&emu).expect("flush unmap");
    emu.set_pc(Address::new(RAM_SP, 0x2000));
    assert!(matches!(
        jit.run(&mut emu, 3).expect("run unmap"),
        EmuExit::MemFault { .. }
    ));
}

#[test]
fn flush_data_tlbs_lazily_revalidates_inactive_mode_and_hugepages() {
    let dec = Arc::new(SynthA64::new());
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    let tr = Arc::new(ModeTableTranslator::default());
    tr.set_enabled(true);

    // 2 MiB hugepage at PA 0x20_0000 for mode 1, plus two user pages for mode 0.
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x20_0000),
            0x20_0000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map huge");
    for pa in [0x50_0000u64, 0x51_0000] {
        emu.mmu_mut()
            .map_range(
                Address::new(RAM_SP, pa),
                0x1000,
                PagePerm::RWX | PagePerm::INIT,
            )
            .expect("map user");
    }
    // Mode 1: code on 3 distinct 4 KiB pages inside the same 2 MiB hugepage.
    let k0: Vec<u8> = [enc(0x01, 1), enc(0x02, 0x40_1000)].concat();
    let k1: Vec<u8> = [enc(0x01, 2), enc(0x02, 0x40_2000)].concat();
    let k2: Vec<u8> = [enc(0x01, 3), enc(0x02, 0x40_0000)].concat();
    emu.mmu_mut()
        .write_phys_raw(Address::new(RAM_SP, 0x20_0000), &k0)
        .expect("w");
    emu.mmu_mut()
        .write_phys_raw(Address::new(RAM_SP, 0x20_1000), &k1)
        .expect("w");
    emu.mmu_mut()
        .write_phys_raw(Address::new(RAM_SP, 0x20_2000), &k2)
        .expect("w");

    let u1: Vec<u8> = [enc(0x01, 7), enc(0x02, 0x3000)].concat();
    let u2: Vec<u8> = [enc(0x01, 100), enc(0x02, 0x3000)].concat();
    emu.mmu_mut()
        .write_phys_raw(Address::new(RAM_SP, 0x50_0000), &u1)
        .expect("w");
    emu.mmu_mut()
        .write_phys_raw(Address::new(RAM_SP, 0x51_0000), &u2)
        .expect("w");

    tr.map(1, 0x40_0000, 0x20_0000, 0x20_0000, false, true);
    tr.map(0, 0x3000, 0x50_0000, 0x1000, false, true);
    emu.mmu_mut().set_translator(Some(tr.clone()));

    let mut jit = fast_jit(1, 100);
    // Warm mode 0 (EL0) -> +7.
    tr.set_mode(0);
    emu.set_mmu_mode(MmuMode(0));
    emu.set_pc(Address::new(RAM_SP, 0x3000));
    assert_eq!(jit.run(&mut emu, 20).expect("u1"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("x0").expect("x0"), 70);

    // Warm mode 1 (EL1) across 3 pages in 2 MiB hugepage.
    tr.set_mode(1);
    emu.set_mmu_mode(MmuMode(1));
    emu.set_reg("x0", 0).expect("x0");
    emu.set_pc(Address::new(RAM_SP, 0x40_0000));
    assert_eq!(jit.run(&mut emu, 60).expect("k"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("x0").expect("x0"), 60);

    // While in mode 1, remap mode 0's VA 0x3000 -> PA 0x51_0000 (+100) and call flush_data_tlbs.
    tr.map(0, 0x3000, 0x51_0000, 0x1000, false, true);
    emu.mmu_mut().flush_all_tlbs();
    let walks_before = tr.walks.load(Ordering::Relaxed);
    assert_eq!(jit.flush_data_tlbs(&emu).expect("flush"), 0);
    // All 3 kernel pages share 1 hugepage walk (1 walk, not 3!).
    let walks_used = tr.walks.load(Ordering::Relaxed) - walks_before;
    assert_eq!(
        walks_used, 1,
        "expected single hugepage walk, got {walks_used}"
    );

    // Mode 1 blocks remain hot.
    let k_t1 = jit.stats().tier1_compiles;
    emu.set_pc(Address::new(RAM_SP, 0x40_0000));
    assert_eq!(jit.run(&mut emu, 60).expect("k2"), EmuExit::StepLimit);
    assert_eq!(jit.stats().tier1_compiles, k_t1);

    // Switch back to mode 0: lazy revalidation evicts stale +7 block and executes +100!
    tr.set_mode(0);
    emu.set_mmu_mode(MmuMode(0));
    emu.set_reg("x0", 0).expect("x0");
    emu.set_pc(Address::new(RAM_SP, 0x3000));
    assert_eq!(jit.run(&mut emu, 20).expect("u2"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("x0").expect("x0"), 1000);

    // Mode 1 stayed untouched across mode 0's invalidation.
    tr.set_mode(1);
    emu.set_mmu_mode(MmuMode(1));
    let k_t1_after = jit.stats().tier1_compiles;
    emu.set_pc(Address::new(RAM_SP, 0x40_0000));
    assert_eq!(jit.run(&mut emu, 60).expect("k3"), EmuExit::StepLimit);
    assert_eq!(jit.stats().tier1_compiles, k_t1_after);
}

#[test]
fn ret_stp_pair_and_safe_callother_fast_paths_and_rollback() {
    let dec = Arc::new(SynthA64::new());
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x4000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map data");

    // Loop at 0x1000: dmb; prfm; clrex; add x0, #1; ret (x30 = 0x1000) -> 0 bailouts!
    let code: Vec<u8> = [
        enc(0x07, 0),
        enc(0x08, 0),
        enc(0x0c, 0),
        enc(0x01, 1),
        enc(0x03, 0),
    ]
    .concat();
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x1000), &code, true)
        .expect("w");
    emu.set_reg("x30", 0x1000).expect("lr");
    emu.set_reg("x1", 0x4000).expect("x1");
    emu.set_pc(Address::new(RAM_SP, 0x1000));

    let mut jit = fast_jit(1, 2);
    assert_eq!(jit.run(&mut emu, 50).expect("run"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("x0").expect("x0"), 10);
    assert_eq!(
        jit.stats().bailouts,
        0,
        "ret/dmb/prfm/clrex must not bail out"
    );
    assert!(jit.stats().tier2_insns > 0);

    // Setting INTERCEPT_CALLOTHER forces dmb/prfm/clrex back to Tier-0 (updating fidelity).
    let dmb_before = emu
        .fidelity()
        .counts()
        .iter()
        .filter(|((n, _), _)| n == "DataMemoryBarrier")
        .map(|(_, &c)| c)
        .sum::<u64>();
    jit.set_intercept_mask(INTERCEPT_CALLOTHER);
    assert_eq!(
        jit.run(&mut emu, 25).expect("run masked"),
        EmuExit::StepLimit
    );
    let dmb_after = emu
        .fidelity()
        .counts()
        .iter()
        .filter(|((n, _), _)| n == "DataMemoryBarrier")
        .map(|(_, &c)| c)
        .sum::<u64>();
    assert_eq!(dmb_after - dmb_before, 5);
    jit.set_intercept_mask(0);

    // Direct pre-write PC read (`adr_pc`) still bails out cleanly.
    let pc_code: Vec<u8> = [enc(0x04, 0), enc(0x02, 0x1100)].concat();
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x1100), &pc_code, true)
        .expect("w");
    emu.set_pc(Address::new(RAM_SP, 0x1100));
    assert_eq!(jit.run(&mut emu, 10).expect("pc"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("x0").expect("x0"), 0x1100);

    // ISB and WFE still bail out to Tier-0 (never elided).
    let cpc_code: Vec<u8> = [enc(0x01, 1), enc(0x0e, 0), enc(0x02, 0x1140)].concat();
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x1140), &cpc_code, true)
        .expect("w");
    emu.set_reg("x1", 1).expect("x1");
    emu.set_reg("x30", 0xdead_beef).expect("lr");
    emu.set_pc(Address::new(RAM_SP, 0x1140));
    let bails_cpc = jit.stats().bailouts;
    assert_eq!(jit.run(&mut emu, 9).expect("cpc"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("x0").expect("x0"), 0x1144);
    assert!(
        jit.stats().bailouts > bails_cpc,
        "cbranch PC read must bail out"
    );
    let isb_code: Vec<u8> = [enc(0x01, 1), enc(0x09, 0)].concat();
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x1200), &isb_code, true)
        .expect("w");
    emu.set_pc(Address::new(RAM_SP, 0x1200));
    let isb_before = emu.fidelity().total();
    assert_eq!(jit.run(&mut emu, 2).expect("isb"), EmuExit::StepLimit);
    assert_eq!(emu.fidelity().total(), isb_before + 1);

    let wfe_code: Vec<u8> = [enc(0x0a, 0)].concat();
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x1220), &wfe_code, true)
        .expect("w");
    emu.set_pc(Address::new(RAM_SP, 0x1220));
    assert!(matches!(
        jit.run(&mut emu, 1).expect("wfe"),
        EmuExit::UnmodeledOp { .. }
    ));

    // DC_ZVA zeroes 64-byte aligned line and preserves surrounding bytes (both T1 and T2).
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x4000), &[0xaau8; 0x100], true)
        .expect("fill");
    let zva_code: Vec<u8> = [enc(0x0b, 0), enc(0x02, 0x1300)].concat();
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x1300), &zva_code, true)
        .expect("w");
    emu.set_reg("x1", 0x4053).expect("x1"); // aligns to 0x4040..0x4080
    emu.set_pc(Address::new(RAM_SP, 0x1300));
    let bails_before = jit.stats().bailouts;
    assert_eq!(jit.run(&mut emu, 10).expect("zva"), EmuExit::StepLimit);
    assert_eq!(jit.stats().bailouts, bails_before);
    let mut buf = [0u8; 0x100];
    emu.mmu_mut()
        .read_bytes(Address::new(RAM_SP, 0x4000), &mut buf)
        .expect("rd");
    assert!(buf[..0x40].iter().all(|&b| b == 0xaa));
    assert!(buf[0x40..0x80].iter().all(|&b| b == 0x00));
    assert!(buf[0x80..].iter().all(|&b| b == 0xaa));

    // STP pair store: aligned + unaligned + cross-page fault atomicity (must roll back sp & low 8B!).
    let stp_code: Vec<u8> = [enc(0x06, -16), enc(0x02, 0x1400)].concat();
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x1400), &stp_code, true)
        .expect("w");
    emu.set_reg("x1", 0x1122_3344_5566_7788).expect("x1");
    emu.set_reg("x2", 0x99aa_bbcc_ddee_ff00).expect("x2");
    emu.set_reg("sp", 0x4808).expect("sp"); // 8-byte aligned (not 16-byte!)
    emu.set_pc(Address::new(RAM_SP, 0x1400));
    let bails_before = jit.stats().bailouts;
    assert_eq!(jit.run(&mut emu, 6).expect("stp"), EmuExit::StepLimit);
    assert_eq!(jit.stats().bailouts, bails_before);
    let mut pair = [0u8; 16];
    emu.mmu_mut()
        .read_bytes(Address::new(RAM_SP, 0x47f8), &mut pair)
        .expect("rd");
    assert_eq!(
        u64::from_le_bytes(pair[..8].try_into().expect("lo")),
        0x1122_3344_5566_7788
    );
    assert_eq!(
        u64::from_le_bytes(pair[8..].try_into().expect("hi")),
        0x99aa_bbcc_ddee_ff00
    );

    // Cross-page fault: sp = 0x5008 -> pre-index 0x4ff8 (mapped) .. 0x5000 (UNMAPPED!).
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x4ff8), &[0x55u8; 8], true)
        .expect("sentinel");
    emu.set_reg("sp", 0x5008).expect("sp");
    emu.set_pc(Address::new(RAM_SP, 0x1400));
    assert_eq!(
        jit.run(&mut emu, 2).expect("stp fault"),
        EmuExit::MemFault {
            addr: Address::new(RAM_SP, 0x5000),
            kind: MemFaultKind::Unmapped,
        }
    );
    assert_eq!(emu.get_reg("sp").expect("sp"), 0x5008, "sp must roll back");
    let mut check = [0u8; 8];
    emu.mmu_mut()
        .read_bytes(Address::new(RAM_SP, 0x4ff8), &mut check)
        .expect("rd");
    assert_eq!(
        check, [0x55u8; 8],
        "low 8 bytes must remain untouched on cross-page fault"
    );

    // Paired straight-line `ldxr x0, [x1]; add x0, #1; stxr w2, x0, [x1]; b 0x1500` runs with 0 bailouts.
    let excl_code: Vec<u8> = [enc(0x0f, 0), enc(0x01, 1), enc(0x10, 0), enc(0x02, 0x1500)].concat();
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x1500), &excl_code, true)
        .expect("w");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x4900), &40u64.to_le_bytes(), true)
        .expect("w");
    emu.set_reg("x1", 0x4900).expect("x1");
    emu.set_reg("x2", 99).expect("x2");
    emu.set_pc(Address::new(RAM_SP, 0x1500));
    let bails_excl = jit.stats().bailouts;
    assert_eq!(jit.run(&mut emu, 20).expect("excl"), EmuExit::StepLimit);
    assert_eq!(jit.stats().bailouts, bails_excl);
    assert_eq!(emu.get_reg("x2").expect("x2"), 0);
    let mut got = [0u8; 8];
    emu.mmu_mut()
        .read_bytes(Address::new(RAM_SP, 0x4900), &mut got)
        .expect("rd");
    assert_eq!(u64::from_le_bytes(got), 45);
}

#[test]
fn paged_smc_full_flush_clears_stale_code_bits() {
    let dec = Arc::new(SynthA64::new());
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    let tr = Arc::new(ModeTableTranslator::default());
    tr.set_enabled(true);
    tr.set_mode(1);

    // Code page VA 0x1000 -> PA 0x1_0000; "init" code page VA 0x2000 -> PA 0x2_0000.
    for pa in [0x1_0000u64, 0x2_0000] {
        emu.mmu_mut()
            .map_range(
                Address::new(RAM_SP, pa),
                0x1000,
                PagePerm::RWX | PagePerm::INIT,
            )
            .expect("map");
    }
    // VA 0x2000 (init.text): 8 nops then `b 0x1000`.
    let mut init_code = Vec::new();
    for _ in 0..8 {
        init_code.extend_from_slice(&enc(0x0d, 0));
    }
    init_code.extend_from_slice(&enc(0x02, 0x1000));
    emu.mmu_mut()
        .write_phys_raw(Address::new(RAM_SP, 0x2_0000), &init_code)
        .expect("w");
    // VA 0x1000: `dc zva, x1` (or `stp x1, x2, [sp, #-16]!`) loop poisoning VA 0x2000..0x2020.
    let mut poison = Vec::new();
    poison.extend_from_slice(&enc(0x06, -16)); // stp x1, x2, [sp, #-16]!
    poison.extend_from_slice(&enc(0x06, -16)); // second 16B store to same former code page
    poison.extend_from_slice(&enc(0x02, 0x1000));
    emu.mmu_mut()
        .write_phys_raw(Address::new(RAM_SP, 0x1_0000), &poison)
        .expect("w");

    tr.map(1, 0x1000, 0x1_0000, 0x1000, false, true);
    tr.map(1, 0x2000, 0x2_0000, 0x1000, true, true);
    emu.set_mmu_mode(MmuMode(1));
    emu.mmu_mut().set_translator(Some(tr));

    let mut jit = fast_jit(1, 100);
    // Execute init page so IN_CODE_CACHE is set on PA 0x2_0000.
    emu.set_pc(Address::new(RAM_SP, 0x2000));
    assert_eq!(jit.run(&mut emu, 9).expect("init"), EmuExit::StepLimit);
    assert_eq!(emu.pc().offset, 0x1000);
    assert_eq!(jit.stats().flushes, 0);

    // Poison VA 0x2000..0x2020 via two consecutive 16B stores: selective PA paging-SMC
    // invalidates only the affected VA 0x2000 block once (0 full flushes) and leaves VA 0x1000.
    emu.set_reg("sp", 0x2020).expect("sp");
    emu.set_reg("x1", 0xcccc_cccc_cccc_cccc).expect("x1");
    emu.set_reg("x2", 0xcccc_cccc_cccc_cccc).expect("x2");
    assert_eq!(jit.run(&mut emu, 2).expect("poison"), EmuExit::StepLimit);
    assert_eq!(
        jit.stats().flushes,
        0,
        "selective PA paging-SMC must not trigger a full cache flush"
    );
    assert_eq!(
        jit.stats().smc_invalidations,
        1,
        "only the affected PA 0x2_0000 block may be invalidated across both stores"
    );
    // Verify subsequent re-execution of the poisoned page sees new code (not stale cache).
    emu.mmu_mut()
        .write_phys_raw(
            Address::new(RAM_SP, 0x2_0000),
            &[enc(0x01, 77), enc(0x02, 0x2000)].concat(),
        )
        .expect("w");
    emu.set_reg("x0", 0).expect("x0");
    emu.set_pc(Address::new(RAM_SP, 0x2000));
    assert_eq!(jit.run(&mut emu, 4).expect("reexec"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("x0").expect("x0"), 154);
}
