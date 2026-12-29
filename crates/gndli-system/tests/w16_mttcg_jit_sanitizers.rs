// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-16 integration tests for JIT-accelerated `SysSanitizerSuite` (`KASAN`/`KMSAN`/`KTSAN`/
//! `kmemleak`), multi-threaded `ParallelMttcg` JIT sanitizers over `SharedRamRegion`, and the
//! multi-arch boot matrix under both Tier-0 and JIT.

#![cfg(all(feature = "jit", not(target_arch = "wasm32")))]
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{PagePerm, SharedRamRegion};
use gndli_jit::{INTERCEPT_CALLOTHER, JitConfig, TierPolicy};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};
use gndli_system::boards::{
    aarch64_virt_el2_with_ram, aarch64_virt_map, aarch64_virt_with_ram, arm_virt_map,
    arm_virt_with_ram, riscv64_virt_map, riscv64_virt_with_ram, x86_64_pc_map, x86_64_pc_with_ram,
};
use gndli_system::kmemleak::{KtsanConfig, SysSanitizerConfig, SysSanitizerSuite};
use gndli_system::machine::{Chip, ChipConfig, Machine};
use gndli_system::mttcg_runner::ParallelMttcg;
use gndli_system::smp::VcpuState;
use gndli_system::sys_sanitizers::{KasanBugKind, KasanConfig};
use gndli_system::time::ChipId;
use gndli_system::{
    ARM64_IMAGE_MAGIC, PrivGuard, SysExit, X86_BZIMAGE_MAGIC, load_aarch64_linux, load_arm_linux,
    load_riscv64_linux, load_x86_64_linux,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);
const CODE_BASE: u64 = 0x1000;
const DATA_BASE: u64 = 0x2000;
const RAM_SIZE: u64 = 0x4000;
const SHARED_BASE: u64 = 0x0020_0000;
const SHARED_SIZE: u64 = 0x4000;
const BOOT_RAM_SIZE: u64 = 0x0200_0000;
const KASAN_SLAB_REDZONE: u8 = 0xfa;
const KASAN_UAF_POISON: u8 = 0xfb;
const KMSAN_ORIGIN: u32 = 0x51a7;
const WORD: u32 = 8;
const INSN_LEN: u64 = 4;

// 4-byte aligned opcodes (upper 3 bytes zero so AArch64/ARMv7 sys overlays forward cleanly).
const OP_INC: u8 = 0x01; // x2 += 1
const OP_LD0: u8 = 0x02; // x1 = *[x0]
const OP_ST0: u8 = 0x03; // *[x0] = x1
const OP_LD4: u8 = 0x04; // x3 = *[x4]
const OP_ST4: u8 = 0x05; // *[x4] = x2
const OP_LOOP3: u8 = 0x06; // x3 -= 1; if x3 != 0 goto pc - 12
const OP_XCHG0: u8 = 0x07; // atomic mnemonic `xchg`: load + store [x0]
const OP_END: u8 = 0x0e; // self-branch block terminator
const OP_HALT: u8 = 0x0f; // CallOther("HaltBreakPoint")

const REG_TABLE: &str = "x0:0:8 x1:8:8 x2:16:8 x3:24:8 x4:32:8 r0:0:4 r1:8:4 r2:16:4 \
sp:40:8 pc:48:8 a0:56:8 a1:64:8 a6:72:8 a7:80:8 RSI:88:8 currentel:96:8 spsel:104:8 \
daif:112:8 cpsr:120:4 CR0:128:8 CR3:136:8 CR4:144:8";

const fn vn(space: AddressSpaceId, offset: u64, size: u32) -> Varnode {
    Varnode {
        space,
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

fn pi_ram(op: PcodeOp, output: Option<Varnode>, ptr: Varnode, val: Option<Varnode>) -> PcodeInst {
    let mut inputs = vec![vn(CONST, 0, 4), ptr];
    if let Some(v) = val {
        inputs.push(v);
    }
    PcodeInst {
        op,
        output,
        inputs,
        target_space: Some(RAM),
        user_op: None,
    }
}

fn sp(id: AddressSpaceId, name: &str, kind: AddressSpaceKind, addr_bytes: u8) -> SpaceDef {
    SpaceDef {
        id,
        name: name.into(),
        kind,
        addr_bytes,
        wordsize: 1,
        big_endian: false,
        is_default: id == RAM,
    }
}

struct StubDecoder {
    info: IsaInfo,
    digest: [u8; 32],
}

impl StubDecoder {
    fn new(arch: ArchId) -> Arc<Self> {
        let is_32 = matches!(arch, ArchId::Arm | ArchId::Thumb);
        let defs = REG_TABLE
            .split_whitespace()
            .map(|entry| {
                let mut parts = entry.split(':');
                RegisterDef {
                    name: parts.next().expect("name").into(),
                    offset: parts.next().expect("off").parse().expect("u64"),
                    size: parts.next().expect("sz").parse().expect("u32"),
                }
            })
            .collect();
        let tag = match arch {
            ArchId::X86_64 => 0x11,
            ArchId::Aarch64 => 0x22,
            ArchId::Arm => 0x33,
            ArchId::Riscv64 => 0x44,
            _ => 0x55,
        };
        let ab = if is_32 { 4 } else { 8 };
        let info = IsaInfo {
            language_id: format!("w16-stub-{arch:?}"),
            arch,
            endian: Endianness::Little,
            addr_bits: u32::from(ab) * 8,
            max_inst_len: INSN_LEN as u8,
            default_space: RAM,
            register_space: REG,
            const_space: CONST,
            unique_space: UNIQUE,
            unique_base: 0x100,
            unique_mask: 0xFFFF_FFFF,
            spaces: vec![
                sp(RAM, "ram", AddressSpaceKind::Ram, ab),
                sp(CONST, "const", AddressSpaceKind::Constant, 8),
                sp(REG, "register", AddressSpaceKind::Register, 4),
                sp(UNIQUE, "unique", AddressSpaceKind::Unique, 4),
            ],
            registers: RegisterMap::new(REG, defs),
            program_counter: Some("pc".into()),
            stack_pointer: Some("sp".into()),
            context_fields: Vec::new(),
            default_context: ContextState::ZERO,
            noflow_mask: ContextState::ZERO,
            user_ops: vec!["HaltBreakPoint".into()],
        };
        Arc::new(Self {
            info,
            digest: [tag; 32],
        })
    }
}

struct DecodedOp {
    mnemonic: &'static str,
    ops: Vec<PcodeInst>,
}

fn op_of(mnemonic: &'static str, ops: Vec<PcodeInst>) -> DecodedOp {
    DecodedOp { mnemonic, ops }
}

impl Decoder for StubDecoder {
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
        let Some(&opc) = bytes.first() else {
            return Err(SleighError::NoMatch { addr, available: 0 });
        };
        let psz = if self.info.addr_bits == 32 { 4 } else { WORD };
        let r0 = vn(REG, 0, psz);
        let r1 = vn(REG, 8, WORD);
        let r2 = vn(REG, 16, WORD);
        let r3 = vn(REG, 24, WORD);
        let r4 = vn(REG, 32, psz);
        let one = vn(CONST, 1, WORD);
        let zero = vn(CONST, 0, WORD);
        let d = match opc {
            OP_INC => op_of("inc", vec![pi(PcodeOp::IntAdd, Some(r2), vec![r2, one])]),
            OP_LD0 => op_of("ld0", vec![pi_ram(PcodeOp::Load, Some(r1), r0, None)]),
            OP_ST0 => op_of("st0", vec![pi_ram(PcodeOp::Store, None, r0, Some(r1))]),
            OP_LD4 => op_of("ld4", vec![pi_ram(PcodeOp::Load, Some(r3), r4, None)]),
            OP_ST4 => op_of("st4", vec![pi_ram(PcodeOp::Store, None, r4, Some(r2))]),
            OP_LOOP3 => {
                let dst = vn(RAM, addr.offset.wrapping_sub(INSN_LEN * 3), psz);
                let flg = vn(UNIQUE, 0x100, 1);
                let ops = vec![
                    pi(PcodeOp::IntSub, Some(r3), vec![r3, one]),
                    pi(PcodeOp::IntNotEqual, Some(flg), vec![r3, zero]),
                    pi(PcodeOp::CBranch, None, vec![dst, flg]),
                ];
                op_of("loop3", ops)
            }
            OP_XCHG0 => {
                let tmp = vn(UNIQUE, 0x108, WORD);
                let ops = vec![
                    pi_ram(PcodeOp::Load, Some(tmp), r0, None),
                    pi_ram(PcodeOp::Store, None, r0, Some(tmp)),
                ];
                op_of("xchg", ops)
            }
            OP_END => op_of(
                "end",
                vec![pi(PcodeOp::Branch, None, vec![vn(RAM, addr.offset, psz)])],
            ),
            OP_HALT => {
                let mut inst = pi(PcodeOp::CallOther, None, vec![vn(CONST, 0, 4)]);
                inst.user_op = Some(UserOpId(0));
                op_of("hlt", vec![inst])
            }
            _ => op_of("nop", Vec::new()),
        };
        Ok(DecodedInst {
            addr,
            len: INSN_LEN as u8,
            delay_slot_bytes: 0,
            mnemonic: d.mnemonic.into(),
            operands_text: String::new(),
            ops: d.ops,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

fn encode(ops: &[u8]) -> Vec<u8> {
    ops.iter().flat_map(|&op| [op, 0, 0, 0]).collect()
}

fn jit_cfg(t1: bool, t2: bool, t2_thresh: u64, single_vcpu: bool) -> JitConfig {
    let policy = TierPolicy::Deterministic {
        t1_threshold: if t1 { 0 } else { u64::MAX },
        t2_threshold: if t2 { t2_thresh } else { u64::MAX },
    };
    JitConfig {
        enable_t1: t1,
        enable_t2: t2,
        single_vcpu,
        policy,
        ..JitConfig::default()
    }
}

fn kasan_cfg(start: u64, end: u64) -> KasanConfig {
    let mut c = KasanConfig::default();
    (c.region_start, c.region_end) = (start, end);
    c
}

fn ktsan_cfg(start: u64, end: u64) -> KtsanConfig {
    let mut c = KtsanConfig::default();
    (c.watch_start, c.watch_end) = (start, end);
    c
}

fn run_ok(chip: &mut Chip, n: u64) -> SysExit {
    chip.run_instructions(n).expect("run")
}

fn set_r(chip: &mut Chip, name: &str, val: u64) {
    chip.emu_mut().set_reg(name, u128::from(val)).expect(name);
}

fn jit_blocks(chip: &Chip) -> u64 {
    chip.jit().map_or(0, |j| j.stats().jit_blocks_executed())
}

fn disable_priv(chip: &mut Chip) {
    chip.set_priv_guard(PrivGuard {
        enabled: false,
        ..PrivGuard::new()
    });
}

fn make_chip(id: u16, cfg: Option<JitConfig>, prog: &[u8]) -> Chip {
    let ccfg = ChipConfig::new(ChipId(id), format!("cpu{id}"));
    let mut chip = Chip::new(ccfg, StubDecoder::new(ArchId::X86_64)).expect("chip");
    disable_priv(&mut chip);
    chip.map_ram(CODE_BASE, RAM_SIZE, PagePerm::RWX | PagePerm::INIT)
        .expect("ram");
    chip.load_phys(CODE_BASE, &encode(prog)).expect("prog");
    chip.emu_mut().set_pc(Address::new(RAM, CODE_BASE));
    if let Some(jcfg) = cfg {
        chip.set_use_jit_with_config(jcfg).expect("jit");
    }
    chip
}

struct TierMode {
    label: &'static str,
    t1: bool,
    t2: bool,
}

fn seed_kasan_kmsan_kmem(suite: &Arc<Mutex<SysSanitizerSuite>>) {
    let mut g = suite.lock().expect("lock");
    let kasan = g.kasan.as_mut().expect("kasan");
    kasan.poison_local(DATA_BASE, 8, KASAN_SLAB_REDZONE);
    kasan.poison_local(DATA_BASE + 0x100, 8, KASAN_UAF_POISON);
    g.kmsan
        .as_mut()
        .expect("kmsan")
        .mark_uninit(DATA_BASE, 8, KMSAN_ORIGIN);
    let kmem = g.kmemleak.as_mut().expect("kmemleak");
    kmem.add_root(DATA_BASE + 0x400, 0x10);
    assert!(kmem.alloc(DATA_BASE + 0x500, 0x40, CODE_BASE, 1));
    assert!(kmem.alloc(DATA_BASE + 0x600, 0x40, CODE_BASE + 4, 1));
}

#[test]
fn jit_chip_kasan_kmsan_kmemleak_exact_pc_and_no_tlb_bypass() {
    let modes = [
        TierMode {
            label: "t1",
            t1: true,
            t2: false,
        },
        TierMode {
            label: "t2",
            t1: false,
            t2: true,
        },
    ];
    let prog = [OP_INC, OP_LD0, OP_ST0, OP_LD0, OP_LD4, OP_END];
    for mode in modes {
        let mut chip = make_chip(0, Some(jit_cfg(mode.t1, mode.t2, 0, true)), &prog);
        set_r(&mut chip, "x0", DATA_BASE);
        set_r(&mut chip, "x1", 0xabcd_ef01);
        set_r(&mut chip, "x4", DATA_BASE + 0x100);
        // Warm-up populates inline TLB; attaching sanitizers dynamically must flush it.
        assert_eq!(run_ok(&mut chip, 6), SysExit::QuantumLimit);
        assert!(jit_blocks(&chip) > 0);
        let mut cfg = SysSanitizerConfig::from_flags(true, true, false, true);
        cfg.kasan = Some(kasan_cfg(DATA_BASE, DATA_BASE + 0x1000));
        let suite = SysSanitizerSuite::new(cfg).into_shared();
        seed_kasan_kmsan_kmem(&suite);
        chip.load_phys(DATA_BASE + 0x400, &(DATA_BASE + 0x500).to_le_bytes())
            .expect("root");
        chip.attach_sanitizer_suite(Some(Arc::clone(&suite)));
        assert!(chip.jit().is_some(), "{}: JIT dropped", mode.label);
        assert_ne!(
            chip.jit().expect("j").intercept_mask() & INTERCEPT_CALLOTHER,
            0
        );
        for _ in 0..2 {
            chip.emu_mut().set_pc(Address::new(RAM, CODE_BASE));
            assert_eq!(run_ok(&mut chip, 6), SysExit::QuantumLimit);
        }
        let stats = *chip.jit().expect("jit").stats();
        assert!(
            stats.jit_blocks_executed() > 0 && stats.tier0_insns == 0,
            "{stats:?}"
        );
        assert!(stats.tier1_insns + stats.tier2_insns >= 18, "{stats:?}");
        let leaks = chip
            .scan_kmemleak_suite(&suite, &[])
            .expect("scan")
            .expect("rep");
        assert!(leaks.live_count == 2 && leaks.reachable_count == 1);
        assert_eq!(leaks.leaks[0].addr, DATA_BASE + 0x600);
        let rep = suite.lock().expect("lock").report();
        assert!(
            rep.observed_reads == 6 && rep.observed_writes == 2,
            "{rep:?}"
        );
        assert_eq!(rep.kasan_violations.len(), 8, "{rep:?}");
        let v0 = rep.kasan_violations[0];
        assert!(v0.pc == CODE_BASE + 4 && v0.addr == DATA_BASE && v0.size == 8 && !v0.is_write);
        assert_eq!(v0.kind, KasanBugKind::SlabOutOfBounds);
        assert!(rep.kasan_violations[1].pc == CODE_BASE + 8 && rep.kasan_violations[1].is_write);
        assert_eq!(rep.kasan_violations[3].pc, CODE_BASE + 16);
        assert_eq!(rep.kasan_violations[3].kind, KasanBugKind::UseAfterFree);
        assert_eq!(rep.kmsan_violations.len(), 1, "{rep:?}");
        assert_eq!(rep.kmsan_violations[0].pc, CODE_BASE + 4);
        assert_eq!(rep.kmsan_violations[0].origin, KMSAN_ORIGIN);
        chip.attach_sanitizer_suite(None);
        assert_eq!(
            chip.jit().expect("j").intercept_mask() & INTERCEPT_CALLOTHER,
            0
        );
    }

    // Attaching sanitizer suite BEFORE enabling JIT must keep hooks synced and JIT active.
    let mut late = make_chip(9, None, &[OP_INC, OP_LD0, OP_END]);
    let suite = SysSanitizerSuite::from_flags(false, true, false, false).into_shared();
    suite
        .lock()
        .expect("lock")
        .kmsan
        .as_mut()
        .expect("k")
        .mark_uninit(DATA_BASE, 8, 7);
    late.attach_sanitizer_suite(Some(Arc::clone(&suite)));
    late.set_use_jit_with_config(jit_cfg(false, true, 0, true))
        .expect("late jit");
    set_r(&mut late, "x0", DATA_BASE);
    assert_eq!(run_ok(&mut late, 3), SysExit::QuantumLimit);
    assert!(jit_blocks(&late) > 0);
    assert_eq!(
        suite.lock().expect("lock").report().kmsan_violations.len(),
        1
    );
}

#[test]
fn jit_machine_ktsan_cross_vcpu_race_and_atomic_semantics() {
    let mut machine = Machine::new();
    let mut cfg = SysSanitizerConfig::from_flags(false, false, false, true);
    cfg.ktsan = Some(ktsan_cfg(DATA_BASE, DATA_BASE + 0x100));
    let suite = machine.enable_sanitizers(cfg);
    let atomic = encode(&[OP_INC, OP_XCHG0, OP_INC, OP_END]);

    let mut c0 = make_chip(
        0,
        Some(jit_cfg(false, true, 0, false)),
        &[OP_INC, OP_ST0, OP_INC, OP_END],
    );
    let mut c1 = make_chip(
        1,
        Some(jit_cfg(true, false, 0, false)),
        &[OP_INC, OP_LD0, OP_INC, OP_END],
    );
    set_r(&mut c0, "x0", DATA_BASE + 0x10);
    set_r(&mut c0, "x1", 0x42);
    set_r(&mut c1, "x0", DATA_BASE + 0x10);
    c0.load_phys(CODE_BASE + 0x100, &atomic).expect("a0");
    c1.load_phys(CODE_BASE + 0x100, &atomic).expect("a1");
    machine.add_chip(c0).expect("add c0");
    machine.add_chip(c1).expect("add c1");

    for id in [ChipId(0), ChipId(1)] {
        let c = machine.chip_mut(id).expect("c");
        assert_eq!(run_ok(c, 4), SysExit::QuantumLimit);
        assert!(jit_blocks(c) > 0);
    }
    let rep = machine.sanitizer_report().expect("rep").expect("some");
    assert_eq!(rep.ktsan_races.len(), 1);
    let r = &rep.ktsan_races[0];
    assert!(r.first.chip == ChipId(0) && r.second.chip == ChipId(1));
    assert!(r.first.pc == CODE_BASE + 4 && r.second.pc == CODE_BASE + 4);
    assert!(!r.first.is_atomic && !r.second.is_atomic);

    // Atomic `xchg` on DATA_BASE + 0x20 must report `is_atomic == true` with zero new race.
    for id in [ChipId(0), ChipId(1)] {
        let c = machine.chip_mut(id).expect("c");
        set_r(c, "x0", DATA_BASE + 0x20);
        c.emu_mut().set_pc(Address::new(RAM, CODE_BASE + 0x100));
        assert_eq!(run_ok(c, 4), SysExit::QuantumLimit);
    }
    assert_eq!(
        machine
            .sanitizer_report()
            .expect("r2")
            .expect("s")
            .ktsan_races
            .len(),
        1
    );
    let g = suite.lock().expect("lock");
    let hits = g
        .ktsan
        .as_ref()
        .expect("k")
        .events()
        .iter()
        .filter(|e| e.addr == DATA_BASE + 0x20 && e.is_atomic && e.pc == CODE_BASE + 0x104)
        .count();
    drop(g);
    assert_eq!(hits, 4);
    assert_eq!(machine.scan_kmemleak_all().expect("scan").len(), 2);
}

#[test]
fn jit_parallel_mttcg_catches_concurrent_ktsan_race_and_kasan_oob() {
    let mut runner = ParallelMttcg::new();
    let shared = SharedRamRegion::new(SHARED_SIZE);
    runner
        .attach_shared_ram("shared", SHARED_BASE, shared)
        .expect("shared");
    let mut cfg = SysSanitizerConfig::from_flags(false, false, false, true);
    cfg.kasan = Some(kasan_cfg(SHARED_BASE, SHARED_BASE + SHARED_SIZE));
    cfg.ktsan = Some(ktsan_cfg(SHARED_BASE, SHARED_BASE + 0x80));
    let suite = runner.enable_sanitizers(cfg);
    assert!(runner.sanitizer_suite().is_some());
    {
        let mut g = suite.lock().expect("lock");
        let kasan = g.kasan.as_mut().expect("kasan");
        kasan.poison_local(SHARED_BASE + 0x100, 16, KASAN_SLAB_REDZONE);
        let kmem = g.kmemleak.as_mut().expect("kmem");
        assert!(kmem.alloc(DATA_BASE + 0x700, 0x20, CODE_BASE, 1));
    }

    let jcfg = jit_cfg(true, true, 2, false);
    let mut v0 = make_chip(0, Some(jcfg), &[OP_INC, OP_ST0, OP_ST4, OP_LOOP3, OP_HALT]);
    set_r(&mut v0, "x0", SHARED_BASE + 0x10);
    set_r(&mut v0, "x1", 0xdead_beef);
    set_r(&mut v0, "x3", 40);
    set_r(&mut v0, "x4", SHARED_BASE + 0x200);
    let reader = [OP_INC, OP_LD0, OP_ST4, OP_LOOP3, OP_HALT];
    let mut v1 = make_chip(1, Some(jcfg), &reader);
    set_r(&mut v1, "x0", SHARED_BASE + 0x10);
    set_r(&mut v1, "x3", 40);
    set_r(&mut v1, "x4", SHARED_BASE + 0x100);
    let mut v2 = make_chip(2, Some(jcfg), &reader);
    set_r(&mut v2, "x3", 40);
    set_r(&mut v2, "x4", SHARED_BASE + 0x100);

    runner.add_vcpu(0, v0, VcpuState::Running).expect("v0");
    runner.add_vcpu(1, v1, VcpuState::Running).expect("v1");
    runner.add_vcpu(2, v2, VcpuState::Off).expect("v2");
    assert_eq!(runner.psci_cpu_on(2, CODE_BASE, SHARED_BASE + 0x10), 0);

    let mrep = runner.run_rounds(12, 16).expect("rounds");
    assert!(mrep.total_insns >= 300, "{mrep:?}");
    for id in 0..3u32 {
        assert!(jit_blocks(runner.vcpu(id).expect("vcpu")) > 0, "vcpu {id}");
    }
    let srep = runner.sanitizer_report().expect("rep").expect("some");
    assert!(
        srep.ktsan_races
            .iter()
            .any(|r| { r.first.chip != r.second.chip && r.first.addr == SHARED_BASE + 0x10 })
    );
    assert!(srep.kasan_violations.iter().any(|v| {
        v.addr == SHARED_BASE + 0x100
            && v.pc == CODE_BASE + 8
            && v.kind == KasanBugKind::SlabOutOfBounds
            && v.is_write
    }));
    let leaks = runner.scan_kmemleak_all().expect("scan all");
    assert_eq!(leaks.len(), 3);
    assert_eq!(leaks[&ChipId(0)].leaks.len(), 1);
    runner.set_sanitizer_suite(None);
    assert!(runner.sanitizer_report().expect("none").is_none());
}

struct BootSetup {
    machine: Machine,
    entry_pc: u64,
    scratch: u64,
}

struct BootResult {
    exit: SysExit,
    icount: u64,
    x2: u128,
    stored: u64,
    blocks: u64,
}

fn boot_setup(machine: Machine, entry_pc: u64, base: u64) -> BootSetup {
    BootSetup {
        machine,
        entry_pc,
        scratch: base + 0x0010_0000,
    }
}

fn load_boot_target(arch: ArchId, boot_el2: bool) -> BootSetup {
    let dec = StubDecoder::new(arch);
    let rsz = BOOT_RAM_SIZE;
    match arch {
        ArchId::Aarch64 => {
            let mut img = vec![0u8; 0x100];
            img[8..16].copy_from_slice(&0x0008_0000u64.to_le_bytes());
            img[16..24].copy_from_slice(&0x0001_0000u64.to_le_bytes());
            img[0x38..0x3c].copy_from_slice(&ARM64_IMAGE_MAGIC.to_le_bytes());
            let mut m = if boot_el2 {
                aarch64_virt_el2_with_ram(dec, rsz)
            } else {
                aarch64_virt_with_ram(dec, rsz)
            }
            .expect("a64");
            let base = aarch64_virt_map::RAM_BASE;
            let bi = load_aarch64_linux(&mut m, &img, "earlycon", None, base, rsz, boot_el2)
                .expect("load a64");
            boot_setup(m, bi.entry_pc, base)
        }
        ArchId::Arm => {
            let mut m = arm_virt_with_ram(dec, rsz).expect("arm");
            let base = arm_virt_map::RAM_BASE;
            let bi = load_arm_linux(&mut m, &[0u8; 0x100], "earlycon", None, base, rsz)
                .expect("load arm");
            boot_setup(m, bi.entry_pc, base)
        }
        ArchId::Riscv64 => {
            let mut m = riscv64_virt_with_ram(dec, rsz).expect("rv64");
            let base = riscv64_virt_map::RAM_BASE;
            let bi = load_riscv64_linux(&mut m, &[0u8; 0x100], "earlycon", None, base, rsz)
                .expect("load rv64")
                .0;
            boot_setup(m, bi.entry_pc, base)
        }
        ArchId::X86_64 => {
            let mut bz = vec![0u8; 0x800];
            (bz[0x1f1], bz[0x201]) = (1, 0x60);
            bz[0x202..0x206].copy_from_slice(&X86_BZIMAGE_MAGIC.to_le_bytes());
            let mut m = x86_64_pc_with_ram(dec, rsz).expect("x64");
            let bi = load_x86_64_linux(&mut m, &bz, "ttyS0", None, rsz).expect("load x64");
            boot_setup(m, bi.entry_pc, x86_64_pc_map::RAM_BASE)
        }
        other => panic!("unexpected arch {other:?}"),
    }
}

fn run_boot_stub(arch: ArchId, boot_el2: bool, use_jit: bool) -> BootResult {
    let mut setup = load_boot_target(arch, boot_el2);
    let stub = [OP_INC, OP_ST4, OP_INC, OP_LOOP3, OP_HALT];
    let chip = setup.machine.chip_mut(ChipId(0)).expect("chip0");
    disable_priv(chip);
    chip.load_phys(setup.entry_pc, &encode(&stub))
        .expect("stub");
    set_r(chip, "x2", 0);
    set_r(chip, "x3", 16);
    set_r(chip, "x4", setup.scratch);
    chip.emu_mut().set_pc(Address::new(RAM, setup.entry_pc));
    if use_jit {
        chip.set_use_jit_with_config(jit_cfg(true, true, 0, true))
            .expect("jit");
    }
    let exit = chip.run_instructions(256).expect("run stub");
    let mut raw = [0u8; 8];
    chip.read_phys(setup.scratch, &mut raw).expect("read");
    BootResult {
        exit,
        icount: chip.emu().icount(),
        x2: chip.emu().get_reg("x2").expect("x2"),
        stored: u64::from_le_bytes(raw),
        blocks: jit_blocks(chip),
    }
}

struct BootCase {
    name: &'static str,
    arch: ArchId,
    boot_el2: bool,
}

const fn boot_case(name: &'static str, arch: ArchId, boot_el2: bool) -> BootCase {
    BootCase {
        name,
        arch,
        boot_el2,
    }
}

#[test]
fn multi_arch_boot_matrix_tier0_and_jit() {
    let cases = [
        boot_case("aarch64_virt_el1", ArchId::Aarch64, false),
        boot_case("aarch64_virt_el2", ArchId::Aarch64, true),
        boot_case("arm_virt", ArchId::Arm, false),
        boot_case("riscv64_virt", ArchId::Riscv64, false),
        boot_case("x86_64_pc", ArchId::X86_64, false),
    ];
    for c in cases {
        let t0 = run_boot_stub(c.arch, c.boot_el2, false);
        let jit = run_boot_stub(c.arch, c.boot_el2, true);
        let name = c.name;
        assert_eq!(t0.exit, SysExit::Halted, "{name}: t0");
        assert_eq!(jit.exit, SysExit::Halted, "{name}: jit");
        assert_eq!(t0.x2, 32, "{name}: x2");
        assert_eq!(jit.x2, t0.x2, "{name}: x2 parity");
        assert_eq!(jit.stored, 31, "{name}: stored");
        assert_eq!(jit.stored, t0.stored, "{name}: stored parity");
        assert_eq!(jit.icount, t0.icount, "{name}: icount parity");
        assert!(jit.blocks > 0, "{name}: expected jit_blocks > 0");
    }
}
