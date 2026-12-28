// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-13 regression tests for `gndli-emu` UBSan, TSan, SCS, MTE wire snapshot, striped
//! `AsanAndTaint`, `read_call_arg`/`return_from_hook`, and `Emulator.overlay` `fixup_pcode`.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{
    AsanAndTaint, CodeInjector, CpuState, EmuExit, Emulator, EmulatorConfig, LinuxUserEnv,
    MemFaultKind, MteLite, PAGE_SIZE, PacKey, PagePerm, SanitizerConfig, SanitizerKind, SoftMmu,
    SyscallHandler, SyscallKind, Tsan4B, UbKind, UbsanChecker, UserSanitizerKind,
    UserSanitizerSuite, pacia, read_call_arg, return_from_hook,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, ExecutionFidelity, IsaInfo, OverlayEntry, PcodeInst,
    PcodeOp, RegisterDef, RegisterMap, SleighError, SpaceDef, SystemOverlaySpec, UserOpId,
};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);

const CODE_BASE: u64 = 0x1000;
const DATA_BASE: u64 = 0x4000;

fn reg_vn(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: REG_SP,
        offset,
        size,
    }
}

fn const_vn(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST_SP,
        offset,
        size,
    }
}

fn make_isa(arch: ArchId, reg_names: &[&str], user_ops: &[&str]) -> IsaInfo {
    let mut reg_defs = Vec::new();
    for (i, &name) in reg_names.iter().enumerate() {
        reg_defs.push(RegisterDef {
            name: name.to_string(),
            offset: (i as u64) * 8,
            size: 8,
        });
    }
    IsaInfo {
        language_id: format!("w13-emu:{arch:?}:LE:64"),
        arch,
        endian: Endianness::Little,
        addr_bits: 64,
        spaces: vec![
            SpaceDef {
                id: CONST_SP,
                name: "const".into(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                big_endian: false,
                is_default: false,
            },
            SpaceDef {
                id: RAM_SP,
                name: "ram".into(),
                kind: AddressSpaceKind::Ram,
                addr_bytes: 8,
                wordsize: 1,
                big_endian: false,
                is_default: true,
            },
            SpaceDef {
                id: REG_SP,
                name: "register".into(),
                kind: AddressSpaceKind::Register,
                addr_bytes: 4,
                wordsize: 1,
                big_endian: false,
                is_default: false,
            },
            SpaceDef {
                id: UNIQ_SP,
                name: "unique".into(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                big_endian: false,
                is_default: false,
            },
        ],
        default_space: RAM_SP,
        const_space: CONST_SP,
        register_space: REG_SP,
        unique_space: UNIQ_SP,
        registers: RegisterMap::new(REG_SP, reg_defs),
        context_fields: Vec::new(),
        user_ops: user_ops.iter().map(|s| (*s).to_string()).collect(),
        program_counter: reg_names.first().map(|s| (*s).to_string()),
        stack_pointer: None,
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        max_inst_len: 4,
        unique_base: 0,
        unique_mask: 0,
    }
}

struct MiniDecoder {
    info: IsaInfo,
}

impl Decoder for MiniDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x5a; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let op = *bytes
            .first()
            .ok_or(SleighError::NoMatch { addr, available: 0 })?;
        let r0 = reg_vn(8, 8);
        let r1 = reg_vn(16, 8);
        let (mnemonic, ops) = match op {
            // 0x01: Load 8 bytes from [r0] into r1
            0x01 => (
                "LOAD",
                vec![PcodeInst {
                    op: PcodeOp::Load,
                    output: Some(r1),
                    inputs: vec![const_vn(u64::from(RAM_SP.0), 4), r0],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            // 0x02: LOCK XADD / atomic store r1 into [r0]
            0x02 => (
                "LOCK XADD",
                vec![PcodeInst {
                    op: PcodeOp::Store,
                    output: None,
                    inputs: vec![const_vn(u64::from(RAM_SP.0), 4), r0, r1],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            // 0x03: Shift left r0 << r1 -> r0 (triggers UBSan OOB shift when r1 >= 64)
            0x03 => (
                "SHL",
                vec![PcodeInst {
                    op: PcodeOp::IntLeft,
                    output: Some(r0),
                    inputs: vec![r0, r1],
                    target_space: None,
                    user_op: None,
                }],
            ),
            // 0x04: Call next+0 (recursive self-call to test SCS depth cap)
            0x04 => (
                "CALL",
                vec![PcodeInst {
                    op: PcodeOp::Call,
                    output: None,
                    inputs: vec![Varnode {
                        space: RAM_SP,
                        offset: addr.offset,
                        size: 8,
                    }],
                    target_space: None,
                    user_op: None,
                }],
            ),
            // 0x05: CallOther userop #0 (`custom_magic`)
            0x05 => (
                "CUSTOM",
                vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![const_vn(0, 4)],
                    target_space: None,
                    user_op: Some(UserOpId(0)),
                }],
            ),
            // 0x06: Non-atomic store r1 into [r0]
            0x06 => (
                "MOV",
                vec![PcodeInst {
                    op: PcodeOp::Store,
                    output: None,
                    inputs: vec![const_vn(u64::from(RAM_SP.0), 4), r0, r1],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            _ => ("NOP", Vec::new()),
        };
        Ok(DecodedInst {
            addr,
            len: 1,
            mnemonic: mnemonic.to_string(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

struct SharedSuite(Arc<Mutex<UserSanitizerSuite>>);

impl CodeInjector for SharedSuite {
    fn is_active(&self) -> bool {
        self.0.lock().is_ok_and(|g| g.is_active())
    }
    fn on_insn_start(&mut self, addr: Address, decoded: &DecodedInst, cpu: &CpuState) {
        if let Ok(mut g) = self.0.lock() {
            g.on_insn_start(addr, decoded, cpu);
        }
    }
    fn on_arith(&mut self, addr: Address, op: PcodeOp, lhs: u64, rhs: u64, width: u32) {
        if let Ok(mut g) = self.0.lock() {
            g.on_arith(addr, op, lhs, rhs, width);
        }
    }
    fn on_mem_read(&mut self, addr: Address, size: u32) {
        if let Ok(mut g) = self.0.lock() {
            g.on_mem_read(addr, size);
        }
    }
    fn on_mem_read_atomic(&mut self, addr: Address, size: u32, is_atomic: bool) {
        if let Ok(mut g) = self.0.lock() {
            g.on_mem_read_atomic(addr, size, is_atomic);
        }
    }
    fn on_mem_write(&mut self, addr: Address, size: u32) {
        if let Ok(mut g) = self.0.lock() {
            g.on_mem_write(addr, size);
        }
    }
    fn on_mem_write_atomic(&mut self, addr: Address, size: u32, is_atomic: bool) {
        if let Ok(mut g) = self.0.lock() {
            g.on_mem_write_atomic(addr, size, is_atomic);
        }
    }
    fn on_mem_fault(&mut self, pc: Address, addr: Address, size: u32, is_write: bool) {
        if let Ok(mut g) = self.0.lock() {
            g.on_mem_fault(pc, addr, size, is_write);
        }
    }
    fn take_pending_trap(&mut self) -> Option<EmuExit> {
        if let Ok(mut g) = self.0.lock() {
            g.take_pending_trap()
        } else {
            None
        }
    }
}

#[test]
fn ubsan_catches_null_page_fault_and_propagates_trap_on_error() {
    let dec = Arc::new(MiniDecoder {
        info: make_isa(ArchId::X86_64, &["RIP", "R0", "R1"], &[]),
    });
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, CODE_BASE),
            PAGE_SIZE as u64,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, CODE_BASE), &[0x01, 0x03])
        .expect("write code");

    // 1. Unmapped page-0 dereference (`addr == 0`) with trap_on_error = false records NullDeref
    //    while returning the underlying MemFault.
    let suite = Arc::new(Mutex::new(UserSanitizerSuite {
        tsan: None,
        ubsan: Some(UbsanChecker::new()),
        cxx_eh: None,
        active_tid: 1,
    }));
    emu.set_code_injector(Some(Box::new(SharedSuite(Arc::clone(&suite)))));
    emu.set_pc(Address::new(RAM_SP, CODE_BASE));
    emu.set_reg("R0", 0).expect("r0=0");
    let exit = emu.run(1);
    assert!(matches!(
        exit,
        EmuExit::MemFault {
            kind: MemFaultKind::Unmapped,
            ..
        }
    ));
    {
        let g = suite.lock().expect("lock");
        let findings = g.ubsan.as_ref().expect("ub").findings();
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].aux, UbKind::NullDeref as u32);
    }

    // 2. With `trap_on_error = true`, both page-0 deref (offset 0x10) and OOB shift trap cleanly
    //    with `EmuExit::HostTrap` and roll back the faulting instruction atomically.
    {
        let mut g = suite.lock().expect("lock");
        let ub = g.ubsan.as_mut().expect("ub");
        ub.clear_findings();
        ub.set_trap_on_error(true);
    }
    emu.set_pc(Address::new(RAM_SP, CODE_BASE));
    emu.set_reg("R0", 0x10).expect("r0=0x10");
    let exit_null = emu.run(1);
    assert!(matches!(exit_null, EmuExit::HostTrap(ref msg) if msg.contains("UBSan")));
    assert_eq!(emu.pc(), Address::new(RAM_SP, CODE_BASE));

    emu.set_pc(Address::new(RAM_SP, CODE_BASE + 1));
    emu.set_reg("R0", 7).expect("r0=7");
    emu.set_reg("R1", 64).expect("r1=64");
    let exit_shift = emu.run(1);
    assert!(matches!(exit_shift, EmuExit::HostTrap(ref msg) if msg.contains("UBSan")));
    assert_eq!(
        emu.get_reg("R0").expect("r0"),
        7,
        "rolled back on UBSan trap"
    );
    let g = suite.lock().expect("lock");
    let findings = g.ubsan.as_ref().expect("ub").findings();
    assert_eq!(findings.len(), 2);
    assert_eq!(findings[1].aux, UbKind::ShiftOutOfBounds as u32);
}

#[test]
fn tsan_wires_linux_user_threads_futex_and_atomic_flag() {
    // Part A: atomic ops (`LOCK XADD`) pass `is_atomic = true` so concurrent atomic stores do
    // not produce a false-positive race, while plain `MOV` stores across threads DO race.
    let dec = Arc::new(MiniDecoder {
        info: make_isa(ArchId::X86_64, &["RIP", "R0", "R1"], &[]),
    });
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, CODE_BASE),
            PAGE_SIZE as u64,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, DATA_BASE),
            PAGE_SIZE as u64,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map data");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, CODE_BASE), &[0x02, 0x06])
        .expect("write");
    let suite = Arc::new(Mutex::new(UserSanitizerSuite {
        tsan: Some(Tsan4B::new()),
        ubsan: None,
        cxx_eh: None,
        active_tid: 1,
    }));
    emu.set_code_injector(Some(Box::new(SharedSuite(Arc::clone(&suite)))));
    emu.set_reg("R0", u128::from(DATA_BASE)).expect("r0");
    emu.set_reg("R1", 0x11).expect("r1");

    // Thread 1 atomic store at DATA_BASE, then Thread 2 atomic store at DATA_BASE: no race.
    emu.set_pc(Address::new(RAM_SP, CODE_BASE));
    assert_eq!(emu.step_insn(), EmuExit::StepLimit);
    suite.lock().expect("lock").active_tid = 2;
    emu.set_pc(Address::new(RAM_SP, CODE_BASE));
    assert_eq!(emu.step_insn(), EmuExit::StepLimit);
    assert!(
        suite
            .lock()
            .expect("lock")
            .tsan
            .as_ref()
            .expect("tsan")
            .findings()
            .is_empty(),
        "atomic-vs-atomic must not report a data race"
    );

    // Plain store by Thread 1 then Thread 2 at DATA_BASE + 8 without HB: reports DataRace!
    suite.lock().expect("lock").active_tid = 1;
    emu.set_reg("R0", u128::from(DATA_BASE + 8)).expect("r0");
    emu.set_pc(Address::new(RAM_SP, CODE_BASE + 1));
    assert_eq!(emu.step_insn(), EmuExit::StepLimit);
    suite.lock().expect("lock").active_tid = 2;
    emu.set_pc(Address::new(RAM_SP, CODE_BASE + 1));
    assert_eq!(emu.step_insn(), EmuExit::StepLimit);
    assert!(
        suite
            .lock()
            .expect("lock")
            .tsan
            .as_ref()
            .expect("tsan")
            .findings()
            .iter()
            .any(|f| f.kind == UserSanitizerKind::DataRace),
        "plain unsynchronized writes across tids must report DataRace"
    );

    // Part B: LinuxUserEnv cooperative `clone`, `futex`, `sched_yield`, and `exit` synchronize
    // `active_tid` and TSan happens-before edges.
    let isa = make_isa(
        ArchId::X86_64,
        &["RIP", "RAX", "RDI", "RSI", "RDX", "R10", "R8", "R9", "RSP"],
        &[],
    );
    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    mmu.map_range(
        Address::new(RAM_SP, DATA_BASE),
        PAGE_SIZE as u64,
        PagePerm::RW | PagePerm::INIT,
    )
    .expect("map");
    let mut env = LinuxUserEnv::new();
    let tsan_suite = Arc::new(Mutex::new(UserSanitizerSuite {
        tsan: Some(Tsan4B::new()),
        ubsan: None,
        cxx_eh: None,
        active_tid: 1,
    }));
    env.set_user_sanitizers(Some(Arc::clone(&tsan_suite)));
    assert_eq!(
        tsan_suite.lock().expect("lock").active_tid,
        env.active_tid()
    );

    let parent_tid = env.active_tid();
    // Parent writes shared_var before `clone`.
    let shared_addr = Address::new(RAM_SP, DATA_BASE + 0x20);
    tsan_suite
        .lock()
        .expect("lock")
        .tsan
        .as_mut()
        .expect("tsan")
        .record_access(parent_tid, 0x1000, shared_addr, 4, true, false);

    // `clone(CLONE_VM | CLONE_THREAD, stack=0x4f00)` (x86_64 SYS_clone = 56).
    cpu.set_reg(&isa, "RAX", 56).expect("nr");
    cpu.set_reg(&isa, "RDI", 0x0001_0100).expect("flags");
    cpu.set_reg(&isa, "RSI", u128::from(DATA_BASE + 0xf00))
        .expect("stack");
    let _res = env
        .handle_syscall(
            &mut cpu,
            &mut mmu,
            &isa,
            Address::new(RAM_SP, CODE_BASE),
            SyscallKind::Syscall,
            None,
        )
        .expect("clone");
    let child_tid = cpu.get_reg(&isa, "RAX").expect("child") as u32;
    assert_ne!(child_tid, parent_tid);

    // Parent yields (`SYS_sched_yield = 24`) -> switches to child and updates `active_tid`!
    cpu.set_reg(&isa, "RAX", 24).expect("yield");
    let _res = env
        .handle_syscall(
            &mut cpu,
            &mut mmu,
            &isa,
            Address::new(RAM_SP, CODE_BASE + 2),
            SyscallKind::Syscall,
            None,
        )
        .expect("yield");
    assert_eq!(tsan_suite.lock().expect("lock").active_tid, child_tid);

    // Child reads `shared_addr` written before `clone` -> HB established, zero races!
    let race = tsan_suite
        .lock()
        .expect("lock")
        .tsan
        .as_mut()
        .expect("tsan")
        .record_access(child_tid, 0x1004, shared_addr, 4, false, false);
    assert!(race.is_none(), "clone must establish parent->child HB");
}

#[test]
fn scs_set_config_honors_updated_max_depth() {
    let dec = Arc::new(MiniDecoder {
        info: make_isa(ArchId::X86_64, &["RIP", "R0", "R1"], &[]),
    });
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, CODE_BASE),
            PAGE_SIZE as u64,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, CODE_BASE), &[0x04])
        .expect("write");

    let cfg = EmulatorConfig {
        sanitizers: SanitizerConfig {
            shadow_call_stack: true,
            shadow_stack_max_depth: 2,
            ..SanitizerConfig::default()
        },
        ..EmulatorConfig::default()
    };
    emu.set_config(cfg);
    assert_eq!(emu.shadow_stack().max_depth(), 2);

    emu.set_pc(Address::new(RAM_SP, CODE_BASE));
    let exit = emu.run(5);
    assert!(matches!(
        exit,
        EmuExit::SanitizerTrap {
            kind: SanitizerKind::ShadowStackOverflow,
            ..
        }
    ));
    assert_eq!(emu.shadow_stack().depth(), 2);
}

#[test]
fn mte_wire_snapshot_roundtrips_v3_and_reads_legacy_v2() {
    let mut mmu = SoftMmu::new();
    let base = Address::new(RAM_SP, DATA_BASE);
    mmu.map_range(base, PAGE_SIZE as u64, PagePerm::RW | PagePerm::INIT)
        .expect("map");
    mmu.write_bytes(base, b"mte-tag-data").expect("write");
    MteLite::set_enabled(&mut mmu, true);
    MteLite::set_granule_tag(&mut mmu, base, 32, 0x0a);
    MteLite::set_granule_tag(&mut mmu, Address::new(RAM_SP, DATA_BASE + 64), 16, 0x05);

    let snap = mmu.snapshot();
    let dir = std::env::temp_dir();
    let v3_path = dir.join(format!("gndli_w13_mte_v3_{}.snap", std::process::id()));
    SoftMmu::save_snapshot_file(&snap, &v3_path).expect("save v3");
    let loaded = SoftMmu::load_snapshot_file(&v3_path).expect("load v3");
    let _rm = std::fs::remove_file(&v3_path);

    let mut mmu2 = SoftMmu::new();
    mmu2.restore(&loaded);
    assert!(mmu2.mte_enabled());
    assert_eq!(MteLite::get_granule_tag(&mmu2, base), 0x0a);
    assert_eq!(
        MteLite::get_granule_tag(&mmu2, Address::new(RAM_SP, DATA_BASE + 64)),
        0x05
    );
    let tagged = Address::new(RAM_SP, MteLite::tag_pointer(DATA_BASE, 0x0a));
    let mut buf = [0u8; 12];
    mmu2.read_bytes(tagged, &mut buf).expect("matching tag");
    assert_eq!(&buf, b"mte-tag-data");
    let bad_tag = Address::new(RAM_SP, MteLite::tag_pointer(DATA_BASE, 0x03));
    assert!(mmu2.read_bytes(bad_tag, &mut buf).is_err());

    // Backwards-compatible read of a v2 wire snapshot (version == 2, no trailing MTE section).
    #[derive(serde::Serialize)]
    struct LegacyV2 {
        check_uninit: bool,
        strict_wx: bool,
        mmu_mode: u8,
        pages: Vec<(AddressSpaceId, u64, Vec<u8>, Vec<u8>)>,
    }
    let v2_payload = postcard::to_allocvec(&LegacyV2 {
        check_uninit: true,
        strict_wx: false,
        mmu_mode: 0,
        pages: Vec::new(),
    })
    .expect("v2");
    let mut raw = Vec::new();
    raw.extend_from_slice(b"GNDLIMEM");
    raw.extend_from_slice(&2u32.to_le_bytes());
    raw.extend_from_slice(&(v2_payload.len() as u64).to_le_bytes());
    raw.extend_from_slice(&v2_payload);
    let digest = blake3::hash(&raw);
    raw.extend_from_slice(digest.as_bytes());
    let v2_path = dir.join(format!("gndli_w13_mte_v2_{}.snap", std::process::id()));
    std::fs::write(&v2_path, raw).expect("write v2");
    let v2_loaded = SoftMmu::load_snapshot_file(&v2_path).expect("load v2");
    let _rm2 = std::fs::remove_file(&v2_path);
    let mut mmu3 = SoftMmu::new();
    mmu3.restore(&v2_loaded);
    assert!(!mmu3.mte_enabled());
    assert!(mmu3.check_uninit());
}

#[test]
fn striped_asan_and_taint_preserves_semantics_under_concurrency() {
    let plane = Arc::new(AsanAndTaint::new());
    let mut handles = Vec::new();
    for tid in 0..4u64 {
        let p = Arc::clone(&plane);
        handles.push(std::thread::spawn(move || {
            for page_idx in 0..32u64 {
                let addr = ((tid * 32 + page_idx) << 12) + 7;
                let _p1 = p.set_asan_poison_preserving_taint(addr, (page_idx & 1) == 0);
                let _p2 = p.set_taint_preserving_asan(addr, ((tid + 1) & 0x7f) as u8);
            }
        }));
    }
    for h in handles {
        h.join().expect("join");
    }
    assert_eq!(plane.allocated_pages(), 128);
    let snap = plane.snapshot();
    assert_eq!(snap.len(), 128);
    let plane2 = AsanAndTaint::new();
    plane2.restore_from(&snap);
    for tid in 0..4u64 {
        for page_idx in 0..32u64 {
            let addr = ((tid * 32 + page_idx) << 12) + 7;
            assert_eq!(plane2.is_poisoned(addr), (page_idx & 1) == 0);
            assert_eq!(plane2.load_taint(addr), ((tid + 1) & 0x7f) as u8);
        }
    }
}

#[test]
fn mips64_read_call_arg_8_regs_and_aarch64_pac_strip_on_return_from_hook() {
    // MIPS64 N64 `a0..a7` + stack spill index 8.
    let mips_isa = make_isa(
        ArchId::Mips64,
        &[
            "pc", "sp", "v0", "ra", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7",
        ],
        &[],
    );
    let mut mcpu = CpuState::new(&mips_isa);
    let mut mmmu = SoftMmu::new();
    mmmu.map_range(
        Address::new(RAM_SP, DATA_BASE),
        PAGE_SIZE as u64,
        PagePerm::RW | PagePerm::INIT,
    )
    .expect("map");
    mcpu.set_reg(&mips_isa, "sp", u128::from(DATA_BASE))
        .expect("sp");
    for idx in 0..8usize {
        mcpu.set_reg(&mips_isa, &format!("a{idx}"), (0x100 + idx) as u128)
            .expect("arg");
    }
    mmmu.write_int(
        Address::new(RAM_SP, DATA_BASE),
        0x8888,
        8,
        Endianness::Little,
    )
    .expect("spill");
    for idx in 0..8usize {
        assert_eq!(
            read_call_arg(&mcpu, &mut mmmu, &mips_isa, idx).expect("reg arg"),
            (0x100 + idx) as u64
        );
    }
    assert_eq!(
        read_call_arg(&mcpu, &mut mmmu, &mips_isa, 8).expect("stack arg"),
        0x8888
    );

    // MIPS64 with O32-named `t0..t3` alias for `a4..a7`.
    let mips_o32_isa = make_isa(
        ArchId::Mips64,
        &[
            "pc", "sp", "v0", "ra", "a0", "a1", "a2", "a3", "t0", "t1", "t2", "t3",
        ],
        &[],
    );
    let mut ocpu = CpuState::new(&mips_o32_isa);
    ocpu.set_reg(&mips_o32_isa, "t3", 0x7777).expect("t3");
    assert_eq!(
        read_call_arg(&ocpu, &mut mmmu, &mips_o32_isa, 7).expect("a7->t3"),
        0x7777
    );

    // AArch64 `return_from_hook` strips PAC bits from signed `x30`.
    let a64_isa = make_isa(ArchId::Aarch64, &["pc", "sp", "x0", "x30"], &[]);
    let mut acpu = CpuState::new(&a64_isa);
    acpu.pac.keys.apia = PacKey::new(0x1122_3344_5566_7788, 0x99aa_bbcc_ddee_ff00);
    let raw_lr = 0x0000_0000_0040_1234u64;
    let signed_lr = pacia(raw_lr, 0xdead_beef, &acpu.pac);
    assert_ne!(signed_lr, raw_lr);
    acpu.set_reg(&a64_isa, "x30", u128::from(signed_lr))
        .expect("x30");
    let ret_pc = return_from_hook(&mut acpu, &mut mmmu, &a64_isa, Some(42)).expect("ret");
    assert_eq!(ret_pc, Address::new(RAM_SP, raw_lr));
    assert_eq!(acpu.get_reg(&a64_isa, "x0").expect("x0"), 42);
}

#[test]
fn emulator_overlay_splices_fixup_pcode_on_callother() {
    let dec = Arc::new(MiniDecoder {
        info: make_isa(ArchId::X86_64, &["RIP", "R0", "R1"], &["custom_magic"]),
    });
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, CODE_BASE),
            PAGE_SIZE as u64,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, CODE_BASE), &[0x05])
        .expect("write");

    let mut overlay = SystemOverlaySpec::new("test-overlay", 1);
    let _prev = overlay.insert(OverlayEntry {
        id: "ovl.custom.magic".into(),
        name: "custom_magic".into(),
        fidelity: ExecutionFidelity::Behavioral,
        description: "set R0 = 0x1337".into(),
        fixup_pcode: Some(vec![PcodeInst {
            op: PcodeOp::Copy,
            output: Some(reg_vn(8, 8)),
            inputs: vec![const_vn(0x1337, 8)],
            target_space: None,
            user_op: None,
        }]),
    });
    emu.set_overlay(overlay);
    emu.set_pc(Address::new(RAM_SP, CODE_BASE));
    let exit = emu.run(1);
    assert_eq!(exit, EmuExit::StepLimit);
    assert_eq!(emu.get_reg("R0").expect("r0"), 0x1337);
    assert_eq!(
        emu.fidelity()
            .counts()
            .get(&("custom_magic".to_string(), ExecutionFidelity::Behavioral)),
        Some(&1)
    );
}

#[test]
fn ubsan_catches_null_plus_offset_on_guard_page_zero_and_tsan_handles_fast_exit_futex_eagain() {
    // 1. Page 0 mapped `MAP` (no READ/WRITE, guard page): `*(NULL + 0x10)` triggers `NoRead`
    //    and MUST still record UBSan `NullDeref`!
    let dec = Arc::new(MiniDecoder {
        info: make_isa(ArchId::X86_64, &["RIP", "R0", "R1"], &[]),
    });
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, CODE_BASE),
            PAGE_SIZE as u64,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, CODE_BASE), &[0x01])
        .expect("code");
    emu.mmu_mut()
        .map_range(Address::new(RAM_SP, 0), PAGE_SIZE as u64, PagePerm::MAP)
        .expect("map guard page 0");

    let suite = Arc::new(Mutex::new(UserSanitizerSuite {
        tsan: None,
        ubsan: Some(UbsanChecker::new()),
        cxx_eh: None,
        active_tid: 1,
    }));
    emu.set_code_injector(Some(Box::new(SharedSuite(Arc::clone(&suite)))));
    emu.set_pc(Address::new(RAM_SP, CODE_BASE));
    emu.set_reg("R0", 0x10).expect("r0=0x10");
    let exit = emu.run(1);
    assert!(matches!(
        exit,
        EmuExit::MemFault {
            kind: MemFaultKind::NoRead,
            ..
        }
    ));
    let findings = suite
        .lock()
        .expect("lock")
        .ubsan
        .as_ref()
        .expect("ub")
        .findings()
        .to_vec();
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].aux, UbKind::NullDeref as u32);

    // 2. Fast-exit child clears `clear_child_tid` before parent calls `futex(FUTEX_WAIT)`
    //    (causing `EAGAIN` fast path): TSan must still record `on_thread_join` so parent's
    //    subsequent read of child's write does NOT report a false-positive race!
    let isa = make_isa(
        ArchId::X86_64,
        &["RIP", "RAX", "RDI", "RSI", "RDX", "R10", "R8", "R9", "RSP"],
        &[],
    );
    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    mmu.map_range(
        Address::new(RAM_SP, DATA_BASE),
        PAGE_SIZE as u64,
        PagePerm::RW | PagePerm::INIT,
    )
    .expect("map data");
    let mut env = LinuxUserEnv::new();
    let tsan_suite = Arc::new(Mutex::new(UserSanitizerSuite {
        tsan: Some(Tsan4B::new()),
        ubsan: None,
        cxx_eh: None,
        active_tid: 1,
    }));
    env.set_user_sanitizers(Some(Arc::clone(&tsan_suite)));

    let ctid_addr = DATA_BASE + 0x100;
    let payload_addr = Address::new(RAM_SP, DATA_BASE + 0x200);
    // `clone(CLONE_VM | CLONE_THREAD | CLONE_CHILD_SETTID | CLONE_CHILD_CLEARTID)`
    cpu.set_reg(&isa, "RAX", 56).expect("nr");
    cpu.set_reg(&isa, "RDI", 0x0121_0100).expect("flags");
    cpu.set_reg(&isa, "RSI", u128::from(DATA_BASE + 0xf00))
        .expect("stack");
    cpu.set_reg(&isa, "R10", u128::from(ctid_addr))
        .expect("ctid");
    let _res = env
        .handle_syscall(
            &mut cpu,
            &mut mmu,
            &isa,
            Address::new(RAM_SP, CODE_BASE),
            SyscallKind::Syscall,
            None,
        )
        .expect("clone");
    let child_tid = cpu.get_reg(&isa, "RAX").expect("child") as u32;

    // Parent yields -> child runs, writes `payload_addr`, then exits (`SYS_exit = 60`),
    // clearing `*ctid_addr = 0` and switching back to parent BEFORE parent calls `futex`.
    cpu.set_reg(&isa, "RAX", 24).expect("yield");
    let _res = env
        .handle_syscall(
            &mut cpu,
            &mut mmu,
            &isa,
            Address::new(RAM_SP, CODE_BASE + 2),
            SyscallKind::Syscall,
            None,
        )
        .expect("yield");
    assert_eq!(env.active_tid(), child_tid);
    let _r = tsan_suite
        .lock()
        .expect("lock")
        .tsan
        .as_mut()
        .expect("tsan")
        .record_access(child_tid, 0x2000, payload_addr, 4, true, false);
    cpu.set_reg(&isa, "RAX", 60).expect("exit");
    cpu.set_reg(&isa, "RDI", 0).expect("code");
    let _res = env
        .handle_syscall(
            &mut cpu,
            &mut mmu,
            &isa,
            Address::new(RAM_SP, CODE_BASE + 4),
            SyscallKind::Syscall,
            None,
        )
        .expect("child exit");
    let parent_tid = env.active_tid();
    assert_ne!(parent_tid, child_tid);

    // Parent calls `futex(ctid_addr, FUTEX_WAIT, child_tid)` -> sees `*ctid_addr == 0` -> `EAGAIN`!
    cpu.set_reg(&isa, "RAX", 202).expect("futex");
    cpu.set_reg(&isa, "RDI", u128::from(ctid_addr))
        .expect("uaddr");
    cpu.set_reg(&isa, "RSI", 0).expect("FUTEX_WAIT");
    cpu.set_reg(&isa, "RDX", u128::from(child_tid))
        .expect("expected");
    let _res = env
        .handle_syscall(
            &mut cpu,
            &mut mmu,
            &isa,
            Address::new(RAM_SP, CODE_BASE + 6),
            SyscallKind::Syscall,
            None,
        )
        .expect("futex eagain");
    assert_eq!(cpu.get_reg(&isa, "RAX").expect("ret") as i64, -11);

    // Parent reads `payload_addr` written by exited child: HB established via fast-path join!
    let race = tsan_suite
        .lock()
        .expect("lock")
        .tsan
        .as_mut()
        .expect("tsan")
        .record_access(parent_tid, 0x2008, payload_addr, 4, false, false);
    assert!(
        race.is_none(),
        "fast-exit FUTEX_WAIT->EAGAIN must establish child->parent TSan join HB"
    );

    // 3. v3 wire snapshot rejects hostile MTE tag counts exceeding `MAX_SNAPSHOT_MTE_TAGS` before
    //    allocating entries.
    #[derive(serde::Serialize)]
    struct BaseV2 {
        check_uninit: bool,
        strict_wx: bool,
        mmu_mode: u8,
        pages: Vec<(AddressSpaceId, u64, Vec<u8>, Vec<u8>)>,
    }
    let mut payload = postcard::to_allocvec(&BaseV2 {
        check_uninit: false,
        strict_wx: false,
        mmu_mode: 0,
        pages: Vec::new(),
    })
    .expect("base");
    payload.push(1); // mte_enabled = true
    payload.extend_from_slice(&(1_048_577u32).to_le_bytes()); // exceeds MAX_SNAPSHOT_MTE_TAGS
    let mut raw = Vec::new();
    raw.extend_from_slice(b"GNDLIMEM");
    raw.extend_from_slice(&3u32.to_le_bytes());
    raw.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    raw.extend_from_slice(&payload);
    raw.extend_from_slice(blake3::hash(&raw).as_bytes());
    let bad_path =
        std::env::temp_dir().join(format!("gndli_w13_bad_mte_{}.snap", std::process::id()));
    std::fs::write(&bad_path, raw).expect("write");
    let err = SoftMmu::load_snapshot_file(&bad_path).expect_err("reject huge mte_tags");
    let _rm = std::fs::remove_file(&bad_path);
    assert!(err.to_string().contains("exceeds limit"), "err={err}");
}
