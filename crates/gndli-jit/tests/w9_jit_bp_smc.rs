// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-9 JIT regression tests for:
//! - breakpoint epoch syncing and safe IBTC operation with active software breakpoints,
//! - sub-page paging SMC invalidation and orphaned physical `IN_CODE_CACHE` cleanup,
//! - unpaged `exec_tlb` coherence and infallible-instruction undo skipping.

#![forbid(unsafe_code)]
#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, MmuMode, Varnode};
use gndli_emu::{
    EmuExit, Emulator, EmulatorConfig, PagePerm, PhysReadCallback, PhysWriteCallback, VaAccess,
    VaTranslation, VaTranslator,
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

const R0: u64 = 0;
const R1: u64 = 8;
const R_TGT: u64 = 16;
const R_PC: u64 = 64;

const fn c(val: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST_SP,
        offset: val,
        size,
    }
}

const fn r(off: u64) -> Varnode {
    Varnode {
        space: REG_SP,
        offset: off,
        size: 8,
    }
}

fn pi(op: PcodeOp, out: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op,
        output: out,
        inputs,
        target_space: None,
        user_op: None,
    }
}

fn make_isa() -> IsaInfo {
    IsaInfo {
        language_id: "tinyw9:LE:64:default".to_string(),
        arch: ArchId::Custom(0x5739_4a54),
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
                    offset: R0,
                    size: 8,
                },
                RegisterDef {
                    name: "R1".to_string(),
                    offset: R1,
                    size: 8,
                },
                RegisterDef {
                    name: "RT".to_string(),
                    offset: R_TGT,
                    size: 8,
                },
                RegisterDef {
                    name: "PC".to_string(),
                    offset: R_PC,
                    size: 8,
                },
            ],
        ),
        context_fields: Vec::new(),
        user_ops: Vec::new(),
        program_counter: Some("PC".to_string()),
        stack_pointer: None,
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        max_inst_len: 8,
        unique_base: 0,
        unique_mask: 0,
    }
}

struct ByteDecoder {
    info: IsaInfo,
    digest: [u8; 32],
}

impl ByteDecoder {
    fn new() -> Self {
        Self {
            info: make_isa(),
            digest: [0x9bu8; 32],
        }
    }
}

impl Decoder for ByteDecoder {
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let &tag = bytes
            .first()
            .ok_or(SleighError::NoMatch { addr, available: 0 })?;
        let (len, ops) = match tag {
            // 0x01 <imm8>: R0 += imm8
            0x01 => {
                let imm = u64::from(
                    *bytes
                        .get(1)
                        .ok_or(SleighError::NoMatch { addr, available: 1 })?,
                );
                (
                    2,
                    vec![pi(PcodeOp::IntAdd, Some(r(R0)), vec![r(R0), c(imm, 8)])],
                )
            }
            // 0x02 <imm8>: R1 += imm8
            0x02 => {
                let imm = u64::from(
                    *bytes
                        .get(1)
                        .ok_or(SleighError::NoMatch { addr, available: 1 })?,
                );
                (
                    2,
                    vec![pi(PcodeOp::IntAdd, Some(r(R1)), vec![r(R1), c(imm, 8)])],
                )
            }
            // 0x03: branch indirect to RT
            0x03 => (1, vec![pi(PcodeOp::BranchInd, None, vec![r(R_TGT)])]),
            // 0x04: direct jump to 0x1000
            0x04 => (
                1,
                vec![pi(
                    PcodeOp::Branch,
                    None,
                    vec![Varnode {
                        space: RAM_SP,
                        offset: 0x1000,
                        size: 8,
                    }],
                )],
            ),
            // 0x05: div-by-zero fault after mutating R0 (R0 += 1; R1 = R0 / 0)
            0x05 => (
                1,
                vec![
                    pi(PcodeOp::IntAdd, Some(r(R0)), vec![r(R0), c(1, 8)]),
                    pi(PcodeOp::IntDiv, Some(r(R1)), vec![r(R0), c(0, 8)]),
                ],
            ),
            _ => {
                return Err(SleighError::Decode {
                    addr,
                    detail: format!("bad op {tag:#x}"),
                });
            }
        };
        Ok(DecodedInst {
            addr,
            len,
            mnemonic: format!("w9_{tag:02x}"),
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

fn test_ibtc_breakpoint_case(t2_threshold: u64) {
    let mut emu = Emulator::new(Arc::new(ByteDecoder::new()), EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x1000),
            0x2000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    // 0x1000: R0 += 1; brind RT
    // 0x2000: R1 += 10; jmp 0x1000
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x1000), &[0x01, 1, 0x03], true)
        .expect("w1");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x2000), &[0x02, 10, 0x04], true)
        .expect("w2");
    emu.set_reg("RT", 0x2000).expect("set RT");
    emu.set_pc(Address::new(RAM_SP, 0x1000));

    let ep0 = emu.breakpoints_epoch();
    let cfg = JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold,
        },
        ..JitConfig::default()
    };
    let mut jit = JitEngine::new(cfg).expect("jit");
    // Warm both blocks and IBTC (4 insns/iter).
    let _ex = jit.run(&mut emu, 40).expect("warm");
    assert_eq!(emu.get_reg("R0").expect("R0"), 10);
    assert_eq!(emu.get_reg("R1").expect("R1"), 100);
    assert_eq!(emu.breakpoints_epoch(), ep0);

    // Install breakpoint on an unrelated address: loop must still run & epochs bump once.
    emu.add_breakpoint(Address::new(RAM_SP, 0x1800));
    let ep1 = emu.breakpoints_epoch();
    assert_ne!(ep1, ep0);
    emu.add_breakpoint(Address::new(RAM_SP, 0x1800));
    assert_eq!(emu.breakpoints_epoch(), ep1);
    let _ex = jit.run(&mut emu, 40).expect("run with unrelated bp");
    assert_eq!(emu.get_reg("R0").expect("R0"), 20);
    assert_eq!(emu.get_reg("R1").expect("R1"), 200);

    // Install breakpoint directly on the indirect-branch target 0x2000: must fire!
    emu.add_breakpoint(Address::new(RAM_SP, 0x2000));
    let ex = jit.run(&mut emu, 40).expect("run hits bp");
    assert_eq!(ex, EmuExit::Breakpoint(Address::new(RAM_SP, 0x2000)));
    assert_eq!(emu.pc(), Address::new(RAM_SP, 0x2000));

    // Remove breakpoint and confirm execution resumes cleanly.
    assert!(emu.remove_breakpoint(Address::new(RAM_SP, 0x2000)));
    assert!(!emu.remove_breakpoint(Address::new(RAM_SP, 0x2000)));
    let _ex = jit.run(&mut emu, 10).expect("resume");
    assert!(emu.get_reg("R1").expect("R1") >= 210);
}

#[test]
fn jit_ibtc_honors_breakpoints_across_tier1_and_tier2() {
    test_ibtc_breakpoint_case(10_000);
    test_ibtc_breakpoint_case(2);
}

struct OffsetTranslator {
    map: BTreeMap<u64, u64>,
}

impl VaTranslator for OffsetTranslator {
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
    ) -> Result<VaTranslation, gndli_emu::MemFaultKind> {
        let vpn = va >> 12;
        let Some(&ppn) = self.map.get(&vpn) else {
            return Err(gndli_emu::MemFaultKind::Unmapped);
        };
        Ok(VaTranslation {
            paddr: (ppn << 12) | (va & 0xfff),
            writable: true,
            executable: true,
            page_size: 4_096,
        })
    }
}

#[test]
fn paging_smc_subpage_invalidation_and_phys_code_bit_cleanup() {
    let mut emu = Emulator::new(Arc::new(ByteDecoder::new()), EmulatorConfig::default());
    // Map physical page 0x10_0000 (VA 0x8000_0000) and a helper page 0x10_1000 (VA 0x8000_1000).
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x0010_0000),
            0x2000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map phys");
    // Block A at +0x000: R0 += 1 (1 insn, followed by 0x00); Block B at +0x800: R1 += 2 (1 insn).
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x0010_0000), &[0x01, 1], true)
        .expect("wA");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x0010_0800), &[0x02, 2], true)
        .expect("wB");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x0010_1000), &[0x01, 0], true)
        .expect("wC");
    let mut map = BTreeMap::new();
    let _p1 = map.insert(0x80000, 0x100);
    let _p2 = map.insert(0x80001, 0x101);
    emu.mmu_mut()
        .set_translator(Some(Arc::new(OffsetTranslator { map })));
    emu.mmu_mut().set_mmu_mode(MmuMode::KERNEL);

    let cfg = JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: 2,
            t2_threshold: 100,
        },
        ..JitConfig::default()
    };
    let mut jit = JitEngine::new(cfg).expect("jit");
    for _ in 0..3 {
        emu.set_pc(Address::new(RAM_SP, 0x8000_0000));
        let _ex = jit.run(&mut emu, 1).expect("run A");
        emu.set_pc(Address::new(RAM_SP, 0x8000_0800));
        let _ex = jit.run(&mut emu, 1).expect("run B");
    }
    assert_eq!(emu.get_reg("R0").expect("R0"), 3);
    assert_eq!(emu.get_reg("R1").expect("R1"), 6);
    assert_eq!(jit.stats().active_slots, 2);

    // Patch block A at +0x001 (from +1 to +7): block A invalidates, block B at +0x800 stays live.
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x8000_0001), &[7])
        .expect("patch A");
    emu.set_pc(Address::new(RAM_SP, 0x8000_0800));
    let _ex = jit.run(&mut emu, 1).expect("run B after A patch");
    assert_eq!(emu.get_reg("R1").expect("R1"), 8);
    assert_eq!(jit.stats().active_slots, 1);

    // Patch block B at +0x801 (from +2 to +5): run 1 cold insn on the helper page to drain SMC;
    // the last block on phys page 0x100 is evicted and IN_CODE_CACHE is cleared.
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x8000_0801), &[5])
        .expect("patch B");
    emu.set_pc(Address::new(RAM_SP, 0x8000_1000));
    let _ex = jit.run(&mut emu, 1).expect("drain smc");
    assert_eq!(jit.stats().active_slots, 0);
    let perm_slice = emu
        .mmu()
        .page_perm_slice(RAM_SP, 0x100)
        .expect("phys page perms");
    assert!(
        perm_slice
            .iter()
            .all(|&p| (p & PagePerm::IN_CODE_CACHE.bits()) == 0),
        "expected IN_CODE_CACHE cleared on orphaned phys code page"
    );

    // Subsequent write to freed page emits 0 SMC events.
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x8000_0000), &[0x01, 9])
        .expect("rewrite freed page");
    assert!(!emu.mmu().has_smc_events());
}

#[test]
fn emu_faulting_inst_rolls_back_and_unpaged_exec_tlb_sees_writes() {
    let mut emu = Emulator::new(Arc::new(ByteDecoder::new()), EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    // Infallible op: R0 += 5 (skips undo logging), followed by faulting div-by-zero (keeps undo).
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, 0x1000), &[0x01, 5, 0x05], true)
        .expect("w");
    emu.set_pc(Address::new(RAM_SP, 0x1000));
    assert_eq!(emu.step_insn(), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("R0").expect("R0"), 5);
    let fault = emu.step_insn();
    assert!(matches!(fault, EmuExit::DivideByZero { .. }));
    // R0 must NOT have been incremented to 6 by the rolled-back faulting instruction.
    assert_eq!(emu.get_reg("R0").expect("R0"), 5);

    // Overwrite 0x1001 in unpaged memory and verify decode_cached/exec_tlb observes the new byte.
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x1001), &[12])
        .expect("patch");
    emu.set_pc(Address::new(RAM_SP, 0x1000));
    assert_eq!(emu.step_insn(), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("R0").expect("R0"), 17);
}

#[test]
fn paging_smc_on_top_virtual_page_final_byte_invalidates_without_overflow() {
    let mut emu = Emulator::new(Arc::new(ByteDecoder::new()), EmulatorConfig::default());
    let phys_base = 0x0020_0000u64;
    let phys_pfn = phys_base >> 12;
    let top_vpn = u64::MAX >> 12;
    let top_va_base = top_vpn << 12;
    let alias_vpn = 0x1000_0000u64 >> 12;
    let helper_vpn = 0x8000_0000u64 >> 12;
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, phys_base),
            0x2000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map phys");
    // Place `R0 += 1` at `top_va_base + 0x000` (non-wrapping) and at `0xffe` (wraps `u64::MAX`).
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, phys_base), &[0x01, 1], true)
        .expect("write top insn");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, phys_base + 0xffe), &[0x01, 2], true)
        .expect("write wrap insn");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM_SP, phys_base + 0x1000), &[0x01, 0], true)
        .expect("write helper");
    let mut map = BTreeMap::new();
    let _p1 = map.insert(top_vpn, phys_pfn);
    let _p2 = map.insert(alias_vpn, phys_pfn);
    let _p3 = map.insert(helper_vpn, phys_pfn + 1);
    emu.mmu_mut()
        .set_translator(Some(Arc::new(OffsetTranslator { map })));
    emu.mmu_mut().set_mmu_mode(MmuMode::KERNEL);

    let cfg = JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: 2,
            t2_threshold: 100,
        },
        ..JitConfig::default()
    };
    let mut jit = JitEngine::new(cfg).expect("jit");
    for _ in 0..3 {
        emu.set_pc(Address::new(RAM_SP, top_va_base));
        let _ex = jit.run(&mut emu, 1).expect("run top");
    }
    assert_eq!(emu.get_reg("R0").expect("R0"), 3);
    assert_eq!(jit.stats().active_slots, 1);

    // An instruction wrapping `u64::MAX -> 0` must stay on Tier-0 (never install a 0-span block).
    for _ in 0..3 {
        emu.set_pc(Address::new(RAM_SP, top_va_base + 0xffe));
        let _ex = jit.run(&mut emu, 1).expect("run wrap");
    }
    assert_eq!(emu.get_reg("R0").expect("R0 after wrap"), 9);
    assert_eq!(jit.stats().active_slots, 1);

    // Mark the final byte of the physical page as code via the low-VA alias and overwrite the
    // full 4 KiB page (changing both byte `0x001` and byte `0xfff` so `smc_events` ends at
    // `phys_base + 4_096`, giving `hi_off == 4_096` and `top_va_base.checked_add(4_096) == None`).
    emu.mmu_mut()
        .mark_code_range(Address::new(RAM_SP, alias_vpn << 12), 4_096)
        .expect("mark full alias page");
    let mut full_page = [0u8; 4_096];
    full_page[0] = 0x01;
    full_page[1] = 7;
    full_page[0xfff] = 0x55;
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, alias_vpn << 12), &full_page)
        .expect("patch full top page via alias");
    emu.set_pc(Address::new(RAM_SP, helper_vpn << 12));
    let _ex = jit.run(&mut emu, 1).expect("drain smc");
    assert_eq!(jit.stats().active_slots, 0);

    // Executing the top-page instruction again must observe the patched immediate (+7).
    emu.set_pc(Address::new(RAM_SP, top_va_base));
    let _ex = jit.run(&mut emu, 1).expect("re-run patched top");
    assert_eq!(emu.get_reg("R0").expect("R0 after patch"), 16);
}
