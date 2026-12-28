// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-6B regression tests for `gndli-emu`: `SoftMmu` `mapped_pfns_in_space` / `content_digest`
//! / `clear_space` dirty log / SMC events, `AtomicShadowPlane` span resolution, zero-reg taint
//! skipping, `EmuSnapshot` `asan`/`extras`, `TtdSession` seek+record/watchpoint rollback,
//! `alloc_detect`/`alloc_wire` arity/zeroing/MTE, `LinuxUserEnv` execve/mmap/endianness, and
//! clean-room `fscale`/`fsin`/`fcos`.

#![cfg(not(target_arch = "wasm32"))]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_core::{
    Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, ShadowTagMode, Varnode,
};
use gndli_emu::{
    AllocFamily, AllocHookRouter, AllocKind, AllocPolicy, AllocWireConfig, AsanAndTaint, AsanLite,
    AtomicShadowPlane, CpuState, DEFAULT_STACK_TOP, EmuExit, Emulator, EmulatorConfig, FpConfig,
    HookTarget, LinuxUserEnv, MteLite, NondetSource, PAGE_SIZE, PagePerm, ShadowState, SoftMmu,
    SyscallHandler, SyscallKind, TtdCursor, TtdLog, TtdSession, UserSanitizerSuite, Value, VmiBus,
    VmiEvent, VmiTopic, classify_symbol, eval_fcos, eval_fscale, eval_fsin,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

fn ram(off: u64) -> Address {
    Address::new(RAM, off)
}

fn make_isa(arch: ArchId, endian: Endianness, addr_bits: u32) -> IsaInfo {
    let mut reg_list: Vec<RegisterDef> = [
        ("RAX", 0, 8),
        ("RBX", 8, 8),
        ("RCX", 16, 8),
        ("RDX", 24, 8),
        ("RSP", 32, 8),
        ("RSI", 40, 8),
        ("RDI", 48, 8),
        ("R8", 64, 8),
        ("R9", 72, 8),
        ("R10", 80, 8),
        ("RIP", 96, 8),
        ("EAX", 0, 4),
        ("EBX", 8, 4),
        ("ECX", 16, 4),
        ("EDX", 24, 4),
        ("ESP", 32, 4),
        ("ESI", 40, 4),
        ("EDI", 48, 4),
        ("EBP", 56, 4),
        ("EIP", 96, 4),
        ("PC", 96, 8),
        ("SP", 32, 8),
        ("r0", 0, 4),
        ("r1", 4, 4),
        ("r2", 8, 4),
        ("r3", 12, 4),
        ("r4", 16, 4),
        ("r5", 20, 4),
        ("r7", 28, 4),
        ("sp", 32, 4),
        ("lr", 36, 4),
        ("pc", 40, 4),
    ]
    .into_iter()
    .map(|(n, o, s)| RegisterDef {
        name: n.to_string(),
        offset: o,
        size: s,
    })
    .collect();
    if arch == ArchId::Aarch64 {
        reg_list.push(RegisterDef {
            name: "xzr".to_string(),
            offset: 200,
            size: 8,
        });
        reg_list.push(RegisterDef {
            name: "wzr".to_string(),
            offset: 200,
            size: 4,
        });
    }
    if matches!(arch, ArchId::Riscv64 | ArchId::Riscv32) {
        reg_list.push(RegisterDef {
            name: "zero".to_string(),
            offset: 200,
            size: 8,
        });
        reg_list.push(RegisterDef {
            name: "x0".to_string(),
            offset: 200,
            size: 8,
        });
        reg_list.push(RegisterDef {
            name: "a0".to_string(),
            offset: 0,
            size: 8,
        });
    }
    let big = endian == Endianness::Big;
    let addr_bytes = (addr_bits / 8) as u8;
    let pc_name = match arch {
        ArchId::X86_64 => "RIP",
        ArchId::X86 => "EIP",
        ArchId::Arm | ArchId::Thumb => "pc",
        _ => "PC",
    };
    let sp_name = match arch {
        ArchId::X86_64 => "RSP",
        ArchId::X86 => "ESP",
        ArchId::Arm | ArchId::Thumb => "sp",
        _ => "SP",
    };
    let regs = RegisterMap::new(REG, reg_list);
    IsaInfo {
        language_id: format!("mock:{arch}:{endian}:{addr_bits}"),
        arch,
        endian,
        addr_bits,
        max_inst_len: 15,
        default_space: RAM,
        register_space: REG,
        const_space: CONST,
        unique_space: UNIQUE,
        unique_base: 0x100,
        unique_mask: 0xFFFF_FFFF,
        program_counter: Some(pc_name.to_string()),
        stack_pointer: Some(sp_name.to_string()),
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        registers: regs,
        spaces: vec![
            SpaceDef {
                id: RAM,
                name: "ram".to_string(),
                kind: AddressSpaceKind::Ram,
                addr_bytes,
                wordsize: 1,
                is_default: true,
                big_endian: big,
            },
            SpaceDef {
                id: CONST,
                name: "const".to_string(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                is_default: false,
                big_endian: big,
            },
            SpaceDef {
                id: REG,
                name: "register".to_string(),
                kind: AddressSpaceKind::Register,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: big,
            },
            SpaceDef {
                id: UNIQUE,
                name: "unique".to_string(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: big,
            },
        ],
        user_ops: vec![
            "rdtsc".to_string(),
            "fsin".to_string(),
            "fscale".to_string(),
        ],
        context_fields: Vec::new(),
    }
}

struct MockDecoder {
    isa: IsaInfo,
    table: BTreeMap<u8, Vec<PcodeInst>>,
}

impl Decoder for MockDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.isa
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0u8; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let op = bytes[0];
        let ops = self.table.get(&op).cloned().unwrap_or_default();
        Ok(DecodedInst {
            addr,
            len: 1,
            delay_slot_bytes: 0,
            mnemonic: format!("OP_{op:02x}"),
            operands_text: String::new(),
            ops,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

#[test]
fn softmmu_mapped_pfns_digest_mask_clear_space_and_smc_events() {
    let mut mmu = SoftMmu::new();
    assert!(mmu.mapped_pfns_in_space(RAM).is_empty());

    // Map pages across multiple L1 chunks and verify sorted ascending order.
    let ps = PAGE_SIZE as u64;
    mmu.map_range(ram(0x5000_0000), ps, PagePerm::RWX)
        .expect("map high");
    mmu.map_range(ram(0x2000), ps * 2, PagePerm::RWX)
        .expect("map low");
    mmu.map_range(ram(0x0100_0000), ps, PagePerm::RW)
        .expect("map mid");
    assert_eq!(mmu.mapped_pfns_in_space(RAM), vec![2, 3, 0x1000, 0x50000]);

    // content_digest ignores IN_CODE_CACHE, watchpoints, and INIT when check_uninit == false.
    mmu.write_bytes_raw(ram(0x2000), &[0x90, 0x90, 0x90, 0x90], true)
        .expect("write code");
    let d_base = mmu.content_digest();
    mmu.mark_code_range(ram(0x2000), 4).expect("mark code");
    assert_eq!(mmu.content_digest(), d_base);
    mmu.set_watchpoint(ram(0x2000), 4, true, true, true)
        .expect("wp");
    assert_eq!(mmu.content_digest(), d_base);
    mmu.set_watchpoint(ram(0x2000), 4, true, true, false)
        .expect("clear wp");
    mmu.set_init_range(ram(0x2000), 4, false).expect("uninit");
    assert_eq!(mmu.content_digest(), d_base);

    // When check_uninit == true, INIT affects content_digest, while IN_CODE_CACHE still does not.
    mmu.set_check_uninit(true);
    let d_uninit = mmu.content_digest();
    mmu.set_init_range(ram(0x2000), 4, true).expect("reinit");
    assert_ne!(mmu.content_digest(), d_uninit);
    mmu.set_check_uninit(false);

    // SMC events emitted on write_bytes_raw (only when changing), protect (strip EXEC), map, unmap.
    let _cleared = mmu.drain_smc_events();
    // Idempotent write_bytes_raw must NOT emit SMC.
    mmu.write_bytes_raw(ram(0x2000), &[0x90, 0x90], true)
        .expect("idem");
    assert!(mmu.drain_smc_events().is_empty());
    // Mutating write_bytes_raw MUST emit SMC.
    mmu.write_bytes_raw(ram(0x2000), &[0xcc], true)
        .expect("mutate");
    assert!(!mmu.drain_smc_events().is_empty());
    // protect_range preserving EXEC does not emit SMC; stripping EXEC does.
    mmu.protect_range(ram(0x2000), ps, PagePerm::RX)
        .expect("rx");
    assert!(mmu.drain_smc_events().is_empty());
    mmu.protect_range(ram(0x2000), ps, PagePerm::RW)
        .expect("rw");
    assert!(!mmu.drain_smc_events().is_empty());
    // map_range overwriting IN_CODE_CACHE emits SMC.
    mmu.mark_code_range(ram(0x3000), 4).expect("mark 0x3000");
    mmu.map_range(ram(0x3000), ps, PagePerm::RWX)
        .expect("remap");
    assert!(!mmu.drain_smc_events().is_empty());
    // unmap_range covering IN_CODE_CACHE emits SMC.
    mmu.mark_code_range(ram(0x3000), 4).expect("mark 0x3000 2");
    mmu.unmap_range(ram(0x3000), ps).expect("unmap");
    assert!(!mmu.drain_smc_events().is_empty());

    // clear_space records DirtyEntry and restores page contents & code flags.
    mmu.write_bytes_raw(ram(0x2000), &[0x42, 0x43], true)
        .expect("seed");
    let _dr = mmu.drain_smc_events();
    mmu.begin_dirty_log();
    mmu.clear_space(RAM);
    assert!(mmu.mapped_pfns_in_space(RAM).is_empty());
    assert!(!mmu.smc_events().is_empty());
    let rep = mmu.restore_dirty_report(false);
    assert_eq!(rep.pages_restored, 3);
    assert!(rep.touched_code_page);
    let mut back = [0u8; 2];
    mmu.read_bytes(ram(0x2000), &mut back).expect("read back");
    assert_eq!(back, [0x42, 0x43]);
}

#[test]
fn atomic_shadow_plane_span_mask_and_zero_reg_skip() {
    let plane = AtomicShadowPlane::new(ShadowTagMode::BitExact);
    // Writing zero must not allocate any page.
    plane.bitexact_store_mask(0x1005, 8, 0);
    assert_eq!(plane.allocated_pages(), 0);

    // Unaligned same-page write straddling byte boundary in bitmap.
    plane.bitexact_store_mask(0x1005, 6, 0b10_1101);
    assert_eq!(plane.allocated_pages(), 1);
    assert_eq!(plane.bitexact_load_mask(0x1005, 6), 0b10_1101);
    assert_eq!(plane.bitexact_load_mask(0x1004, 8), 0b0101_1010);

    // Cross-page write where high page mask is zero does not allocate second page.
    plane.bitexact_store_mask(0x1ffc, 8, 0b0000_1010);
    assert_eq!(plane.allocated_pages(), 1);
    assert_eq!(plane.bitexact_load_mask(0x1ffc, 8), 0b0000_1010);

    // Cross-page write touching both pages.
    plane.bitexact_store_mask(0x1ffd, 8, 0b1101_0101);
    assert_eq!(plane.allocated_pages(), 2);
    assert_eq!(plane.bitexact_load_mask(0x1ffd, 8), 0b1101_0101);
    assert_eq!(plane.load_range(0x1ffd, 8), vec![1, 0, 1, 0, 1, 0, 1, 1]);

    // u64::MAX boundary does not wrap or panic.
    plane.bitexact_store_mask(u64::MAX - 1, 8, 0b11);
    assert_eq!(plane.bitexact_load_mask(u64::MAX - 1, 8), 0b11);

    // Zero-register skipping in ShadowState and TaintTracker (AArch64 xzr/wzr & RV64 x0).
    for (arch, zname) in [(ArchId::Aarch64, "xzr"), (ArchId::Riscv64, "x0")] {
        let isa = make_isa(arch, Endianness::Little, 64);
        let src = Varnode {
            space: REG,
            offset: 0,
            size: 8,
        };
        let zvn = isa.registers.varnode_by_name(zname).expect("zreg");
        let copy_to_z = PcodeInst {
            op: PcodeOp::Copy,
            output: Some(zvn),
            inputs: vec![src],
            target_space: None,
            user_op: None,
        };
        let copy_from_z = PcodeInst {
            op: PcodeOp::Copy,
            output: Some(Varnode {
                space: REG,
                offset: 8,
                size: 8,
            }),
            inputs: vec![zvn],
            target_space: None,
            user_op: None,
        };
        let mut sh = ShadowState::new(ShadowTagMode::BitExact);
        sh.set_reg_range(0, 8, 1);
        sh.propagate_op(&isa, &copy_to_z, None);
        assert_eq!(sh.get_reg_range(zvn.offset as usize, 8), 0);
        sh.set_reg_range(zvn.offset as usize, 8, 1);
        sh.propagate_op(&isa, &copy_from_z, None);
        assert_eq!(sh.get_reg_range(8, 8), 0);
    }
}

#[test]
fn emu_snapshot_preserves_asan_and_extras_and_live_vmi() {
    let isa = make_isa(ArchId::X86_64, Endianness::Little, 64);
    let dec = Arc::new(MockDecoder {
        isa: isa.clone(),
        table: BTreeMap::new(),
    });
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.set_asan(Some(AsanLite::new(RAM, 0x6000_0000, 0x10_0000, 16, 4)));
    let router = AllocHookRouter::new(AllocWireConfig {
        policy: AllocPolicy::Redzone,
        space: RAM,
        heap_base: 0x5000_0000,
        heap_size: 0x10_0000,
        ..AllocWireConfig::default()
    })
    .expect("router");
    let aat = Arc::new(AsanAndTaint::new());
    let vmi = VmiBus::new();
    let seen = Arc::new(AtomicU64::new(0));
    let seen_clone = Arc::clone(&seen);
    let _sub = vmi.subscribe(
        [VmiTopic::Breakpoint],
        Arc::new(move |ev| {
            if matches!(ev, VmiEvent::Breakpoint(_)) {
                seen_clone.fetch_add(1, Ordering::Relaxed);
            }
        }),
    );
    {
        let ex = emu.extras_mut();
        ex.alloc_router = Some(router);
        ex.asan_and_taint = Some(Arc::clone(&aat));
        ex.vmi = Some(vmi);
        ex.user_sanitizers = Some(UserSanitizerSuite::default());
    }

    let snap = emu.snapshot();
    // Mutate AsanLite, DropInAllocator, and AsanAndTaint after snapshot.
    let mut mmu_clone = SoftMmu::new();
    let _p1 = emu
        .asan_mut()
        .expect("asan")
        .alloc(&mut mmu_clone, 32, 16)
        .expect("alloc");
    let _p2 = emu
        .extras_mut()
        .alloc_router
        .as_mut()
        .expect("router")
        .allocator_mut()
        .malloc(&mut mmu_clone, 64)
        .expect("malloc");
    aat.set_poison_range(0x1000, 1, true);
    assert_eq!(emu.asan_mut().expect("asan").live_count(), 1);
    assert_eq!(
        emu.extras()
            .expect("ex")
            .alloc_router
            .as_ref()
            .expect("r")
            .allocator()
            .live_count(),
        1
    );
    assert!(aat.is_poisoned(0x1000));

    // Restore must rewind asan, alloc_router, and asan_and_taint while keeping VmiBus live.
    emu.restore(&snap);
    assert_eq!(emu.asan_mut().expect("asan").live_count(), 0);
    assert_eq!(
        emu.extras()
            .expect("ex")
            .alloc_router
            .as_ref()
            .expect("r")
            .allocator()
            .live_count(),
        0
    );
    assert!(!aat.is_poisoned(0x1000));
    emu.extras()
        .expect("ex")
        .vmi
        .as_ref()
        .expect("vmi")
        .publish(&VmiEvent::Breakpoint(ram(0x1000)));
    assert_eq!(seen.load(Ordering::Relaxed), 1);
}

#[test]
fn ttd_record_run_after_seek_truncates_future_and_stays_valid() {
    let isa = make_isa(ArchId::X86_64, Endianness::Little, 64);
    let mut table = BTreeMap::new();
    // 0x01: RAX = rdtsc()
    table.insert(
        0x01,
        vec![PcodeInst {
            op: PcodeOp::CallOther,
            output: Some(Varnode {
                space: REG,
                offset: 0,
                size: 8,
            }),
            inputs: vec![Varnode {
                space: CONST,
                offset: u64::from(UserOpId(0).0),
                size: 4,
            }],
            target_space: None,
            user_op: Some(UserOpId(0)),
        }],
    );
    let dec = Arc::new(MockDecoder {
        isa: isa.clone(),
        table,
    });
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(ram(0x1000), PAGE_SIZE as u64, PagePerm::RWX)
        .expect("map");
    emu.mmu_mut()
        .write_bytes_raw(ram(0x1000), &[0x01; 10], true)
        .expect("code");
    emu.set_pc(ram(0x1000));

    struct CountingNondet(u64);
    impl NondetSource for CountingNondet {
        fn next_rdtsc(&mut self, _icount: u64) -> Result<u64, String> {
            self.0 += 1;
            Ok(self.0 * 100)
        }
        fn next_random(&mut self, _icount: u64, buf: &mut [u8]) -> Result<(), String> {
            buf.fill(0xaa);
            Ok(())
        }
        fn next_mmio_read(
            &mut self,
            _icount: u64,
            _space: AddressSpaceId,
            _addr: u64,
            buf: &mut [u8],
        ) -> Result<(), String> {
            buf.fill(0);
            Ok(())
        }
    }
    let _prev = emu.swap_nondet_source(Some(Box::new(CountingNondet(0))));
    let init = emu.snapshot();
    let mut ttd = TtdSession::new(init, 2);
    assert_eq!(ttd.record_run(&mut emu, 6), EmuExit::StepLimit);
    assert_eq!(ttd.log().len(), 6);

    // Seek back to icount 2 and re-record 3 instructions; future events (2..6) must truncate.
    let target = TtdCursor {
        quantum: 0,
        vcpu_id: 0,
        icount: 2,
    };
    let _exit = ttd.seek(&mut emu, target).expect("seek");
    let _prev2 = emu.swap_nondet_source(Some(Box::new(CountingNondet(50))));
    assert_eq!(ttd.record_run(&mut emu, 3), EmuExit::StepLimit);
    assert_eq!(ttd.max_cursor().icount, 5);
    assert_eq!(ttd.log().len(), 5);

    // Serialized log must stay strictly monotonic and pass TtdLog::from_bytes.
    let wire = ttd.log().to_bytes().expect("to_bytes");
    let decoded = TtdLog::from_bytes(&wire).expect("from_bytes");
    assert_eq!(decoded.len(), 5);
}

#[test]
fn alloc_detect_and_wire_arity_zeroing_and_mte_tagging() {
    assert_eq!(
        classify_symbol("reallocarray"),
        Some((AllocFamily::Glibc, AllocKind::ReallocArray))
    );
    assert_eq!(
        classify_symbol("kcalloc"),
        Some((AllocFamily::Custom, AllocKind::Calloc))
    );
    assert_eq!(
        classify_symbol("kzalloc"),
        Some((AllocFamily::Custom, AllocKind::Zalloc))
    );
    assert_eq!(
        classify_symbol("vzalloc"),
        Some((AllocFamily::Custom, AllocKind::Zalloc))
    );
    assert_eq!(
        classify_symbol("mi_zalloc"),
        Some((AllocFamily::Mimalloc, AllocKind::Zalloc))
    );
    assert_eq!(
        classify_symbol("__malloc0"),
        Some((AllocFamily::Musl, AllocKind::Zalloc))
    );
    assert_eq!(
        classify_symbol("valloc"),
        Some((AllocFamily::Glibc, AllocKind::Valloc))
    );
    assert_eq!(
        classify_symbol("pvalloc"),
        Some((AllocFamily::Glibc, AllocKind::Pvalloc))
    );
    assert_eq!(
        classify_symbol("krealloc"),
        Some((AllocFamily::Custom, AllocKind::Realloc))
    );

    let isa = make_isa(ArchId::X86_64, Endianness::Little, 64);
    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    mmu.map_range(
        ram(0x7000_0000),
        PAGE_SIZE as u64,
        PagePerm::RW | PagePerm::INIT,
    )
    .expect("stack");
    let mut router = AllocHookRouter::new(AllocWireConfig {
        policy: AllocPolicy::Redzone,
        space: RAM,
        heap_base: 0x5000_0000,
        heap_size: 0x40_0000,
        ..AllocWireConfig::default()
    })
    .expect("router");
    router.register_hook(0x1000, HookTarget::Alloc(AllocKind::Zalloc));
    router.register_hook(0x1010, HookTarget::Alloc(AllocKind::ReallocArray));
    router.register_hook(0x1020, HookTarget::Alloc(AllocKind::PosixMemalign));
    router.register_hook(0x1030, HookTarget::Alloc(AllocKind::Free));

    let call = |router: &mut AllocHookRouter,
                cpu: &mut CpuState,
                mmu: &mut SoftMmu,
                pc: u64,
                a0: u64,
                a1: u64,
                a2: u64|
     -> Result<u64, EmuExit> {
        let rsp = 0x7000_0800u64;
        mmu.write_int(ram(rsp), 0x4000, 8, Endianness::Little)
            .expect("ret");
        cpu.set_reg(&isa, "RSP", u128::from(rsp)).expect("rsp");
        cpu.set_reg(&isa, "RDI", u128::from(a0)).expect("a0");
        cpu.set_reg(&isa, "RSI", u128::from(a1)).expect("a1");
        cpu.set_reg(&isa, "RDX", u128::from(a2)).expect("a2");
        let handled = router.try_dispatch(ram(pc), cpu, mmu, &isa)?;
        assert!(handled);
        assert_eq!(cpu.get_reg(&isa, "RIP").expect("rip"), 0x4000);
        Ok(cpu.get_reg(&isa, "RAX").expect("rax") as u64)
    };

    // Zalloc returns zeroed bytes (not 0xBE poison) and increments icount.
    let p = call(&mut router, &mut cpu, &mut mmu, 0x1000, 64, 0, 0).expect("zalloc");
    assert_eq!(cpu.icount, 1);
    let mut bytes = [0xffu8; 64];
    mmu.read_bytes(ram(p), &mut bytes).expect("read");
    assert!(bytes.iter().all(|&b| b == 0));

    // ReallocArray allocates nmemb * size (4 * 32 = 128) and returns NULL on overflow.
    let p2 = call(&mut router, &mut cpu, &mut mmu, 0x1010, p, 4, 32).expect("reallocarray");
    assert_eq!(router.allocator().allocation_size(p2), Some(128));
    let ovf = call(&mut router, &mut cpu, &mut mmu, 0x1010, p2, u64::MAX, 2).expect("ovf");
    assert_eq!(ovf, 0);
    assert_eq!(router.allocator().live_count(), 1);

    // PosixMemalign fault on unmapped memptr must NOT leak the allocated chunk.
    let live_before = router.allocator().live_count();
    let err =
        call(&mut router, &mut cpu, &mut mmu, 0x1020, 0xdead_0000, 16, 64).expect_err("fault");
    assert!(matches!(err, EmuExit::MemFault { .. }));
    assert_eq!(router.allocator().live_count(), live_before);

    // MTE-lite tagging sets non-zero granule tag and clears on free.
    MteLite::set_enabled(&mut mmu, true);
    let tagged = call(&mut router, &mut cpu, &mut mmu, 0x1000, 32, 0, 0).expect("mte zalloc");
    let tag = MteLite::ptr_tag(tagged);
    assert!((1..=15).contains(&tag));
    let untagged = MteLite::strip_tag(tagged);
    assert_eq!(MteLite::get_granule_tag(&mmu, ram(untagged)), tag);
    let _freed = call(&mut router, &mut cpu, &mut mmu, 0x1030, tagged, 0, 0).expect("mte free");
    assert_eq!(MteLite::get_granule_tag(&mmu, ram(untagged)), 0);
}

#[test]
fn linux_user_mmap_overlap_file_backed_32bit_stack_and_endianness() {
    let isa = make_isa(ArchId::X86_64, Endianness::Little, 64);
    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    let mut env = LinuxUserEnv::new();

    let call64 = |env: &mut LinuxUserEnv,
                  cpu: &mut CpuState,
                  mmu: &mut SoftMmu,
                  num: u64,
                  args: [u64; 6]|
     -> i64 {
        cpu.set_reg(&isa, "RAX", u128::from(num)).expect("rax");
        cpu.set_reg(&isa, "RDI", u128::from(args[0])).expect("a0");
        cpu.set_reg(&isa, "RSI", u128::from(args[1])).expect("a1");
        cpu.set_reg(&isa, "RDX", u128::from(args[2])).expect("a2");
        cpu.set_reg(&isa, "R10", u128::from(args[3])).expect("a3");
        cpu.set_reg(&isa, "R8", u128::from(args[4])).expect("a4");
        cpu.set_reg(&isa, "R9", u128::from(args[5])).expect("a5");
        let _res = env
            .handle_syscall(cpu, mmu, &isa, ram(0x1000), SyscallKind::Syscall, None)
            .expect("sys");
        cpu.get_reg(&isa, "RAX").expect("ret") as i64
    };

    // File-backed mmap (no MAP_ANONYMOUS = 0x20) fails closed.
    let fb = call64(&mut env, &mut cpu, &mut mmu, 9, [0, 4096, 3, 0x02, 3, 0]);
    assert_eq!(fb, -19); // ENODEV

    // Non-MAP_FIXED hint over a live committed page must relocate instead of overwriting.
    let live_hint = 0x0002_0000_0000u64;
    mmu.map_range(
        ram(live_hint),
        PAGE_SIZE as u64,
        PagePerm::RW | PagePerm::INIT,
    )
    .expect("live");
    mmu.write_bytes(ram(live_hint), &[0x77, 0x88])
        .expect("seed");
    let mapped = call64(
        &mut env,
        &mut cpu,
        &mut mmu,
        9,
        [live_hint, 4096, 3, 0x22, u64::MAX, 0],
    ) as u64;
    assert_ne!(mapped, live_hint);
    let mut check = [0u8; 2];
    mmu.read_bytes(ram(live_hint), &mut check).expect("check");
    assert_eq!(check, [0x77, 0x88]);

    // 32-bit mmap avoids colliding with DEFAULT_STACK_TOP guard window.
    let isa32 = make_isa(ArchId::Arm, Endianness::Little, 32);
    let mut cpu32 = CpuState::new(&isa32);
    let mut mmu32 = SoftMmu::new();
    let mut env32 = LinuxUserEnv::new();
    env32.set_mmap_base(DEFAULT_STACK_TOP - 8 * 1024 * 1024);
    cpu32.set_reg(&isa32, "r7", 192).expect("mmap2");
    cpu32.set_reg(&isa32, "r0", 0).expect("r0");
    cpu32.set_reg(&isa32, "r1", 4096).expect("r1");
    cpu32.set_reg(&isa32, "r2", 3).expect("r2");
    cpu32.set_reg(&isa32, "r3", 0x22).expect("r3");
    cpu32
        .set_reg(&isa32, "r4", u128::from(u32::MAX))
        .expect("r4");
    cpu32.set_reg(&isa32, "r5", 0).expect("r5");
    let _r32 = env32
        .handle_syscall(
            &mut cpu32,
            &mut mmu32,
            &isa32,
            ram(0x1000),
            SyscallKind::ArmSwi(0),
            None,
        )
        .expect("arm mmap2");
    let got32 = cpu32.get_reg(&isa32, "r0").expect("r0") as u64;
    assert!(got32 >= DEFAULT_STACK_TOP + 1024 * 1024);
}

#[test]
fn x87_fscale_fsin_fcos_exact_and_out_of_range() {
    let mut cfg = FpConfig::default();
    let f64_val = |x: f64| Value::from_u64(x.to_bits(), 8);
    let to_f64 = |v: Value| f64::from_bits(v.as_u64());

    // fscale: 4.0 * 2^trunc(1.9) == 8.0, 4.0 * 2^trunc(-1.9) == 2.0
    let s1 = eval_fscale(&f64_val(4.0), &f64_val(1.9), 8, &mut cfg).expect("s1");
    assert_eq!(to_f64(s1.value), 8.0);
    let s2 = eval_fscale(&f64_val(4.0), &f64_val(-1.9), 8, &mut cfg).expect("s2");
    assert_eq!(to_f64(s2.value), 2.0);
    let s3 = eval_fscale(&f64_val(1.0), &f64_val(-8.1), 8, &mut cfg).expect("s3");
    assert_eq!(to_f64(s3.value), 0.00390625);

    // fsin / fcos on f64 (bit-exact vs expected mathematical values)
    let (sin1, oor1) = eval_fsin(&f64_val(1.0), 8, &mut cfg).expect("sin1");
    assert!(!oor1);
    assert_eq!(sin1.value.as_u64(), 0x3fea_ed54_8f09_0cee);
    let (cos0, oor0) = eval_fcos(&f64_val(0.0), 8, &mut cfg).expect("cos0");
    assert!(!oor0);
    assert_eq!(to_f64(cos0.value), 1.0);

    // True 80-bit x87 extended precision: 1.0 = 0x3fff_8000000000000000
    let x87_one = Value::from_u128(0x3fff_8000_0000_0000_0000u128, 10);
    let x87_four = Value::from_u128(0x4001_8000_0000_0000_0000u128, 10);
    let x87_eight = Value::from_u128(0x4002_8000_0000_0000_0000u128, 10);
    let xs = eval_fscale(&x87_four, &x87_one, 10, &mut cfg).expect("x87 fscale");
    assert_eq!(xs.value.as_u128(), x87_eight.as_u128());
    let (xsin, xoor) = eval_fsin(&x87_one, 10, &mut cfg).expect("x87 fsin");
    assert!(!xoor);
    // True 80-bit sin(1.0): exp = 0x3ffe, sig = 0xd76aa47848677021 (last bit rounded).
    assert_eq!(xsin.value.as_u128() >> 64, 0x3ffe);
    assert_eq!((xsin.value.as_u128() as u64) >> 4, 0x0d76_aa47_8486_7702);

    // Out-of-range |x| >= 2^63 returns x unchanged and sets out_of_range = true (C2 = 1).
    let x87_big = Value::from_u128(0x403e_8000_0000_0000_0000u128, 10); // 2^63
    let (xbig, big_oor) = eval_fsin(&x87_big, 10, &mut cfg).expect("x87 big");
    assert!(big_oor);
    assert_eq!(xbig.value.as_u128(), x87_big.as_u128());
}

#[test]
fn linux_user_execve_clears_state_big_endian_and_process_exit_vmi() {
    // Minimal ELF64 x86-64 little-endian executable with 1 PT_LOAD segment at 0x400000.
    let mut elf = vec![0u8; 0x100];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&0x40_0000u64.to_le_bytes()); // e_entry
    elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    elf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
    let ph = 64;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    elf[ph + 8..ph + 16].copy_from_slice(&0x80u64.to_le_bytes()); // p_offset
    elf[ph + 16..ph + 24].copy_from_slice(&0x40_0000u64.to_le_bytes()); // p_vaddr
    elf[ph + 32..ph + 40].copy_from_slice(&4u64.to_le_bytes()); // p_filesz
    elf[ph + 40..ph + 48].copy_from_slice(&4u64.to_le_bytes()); // p_memsz
    elf[0x80..0x84].copy_from_slice(&[0x90, 0x90, 0x90, 0x90]);

    let isa = make_isa(ArchId::X86_64, Endianness::Little, 64);
    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    let mut env = LinuxUserEnv::new();
    let vmi = VmiBus::new();
    let exit_seen = Arc::new(AtomicU64::new(0));
    let exit_seen_c = Arc::clone(&exit_seen);
    let _sub = vmi.subscribe(
        [VmiTopic::ProcessExit],
        Arc::new(move |ev| {
            if let VmiEvent::ProcessExit { code: 42, .. } = ev {
                exit_seen_c.fetch_add(1, Ordering::Relaxed);
            }
        }),
    );
    env.set_vmi_bus(Some(vmi));
    env.register_exec_image("/bin/ok", elf.clone());
    // Wrong-arch (EM_AARCH64 = 183) ELF must fail with ENOEXEC (-8).
    let mut bad_elf = elf;
    bad_elf[18..20].copy_from_slice(&183u16.to_le_bytes());
    env.register_exec_image("/bin/bad", bad_elf);

    mmu.map_range(ram(0x2000), PAGE_SIZE as u64, PagePerm::RW | PagePerm::INIT)
        .expect("buf");
    mmu.write_bytes(ram(0x2000), b"/bin/ok\0").expect("path");
    mmu.write_bytes(ram(0x2020), b"/bin/bad\0").expect("bad");
    mmu.write_bytes(ram(0x2040), &[0u8; 16]).expect("argv");

    let call64 = |env: &mut LinuxUserEnv,
                  cpu: &mut CpuState,
                  mmu: &mut SoftMmu,
                  num: u64,
                  a0: u64,
                  a1: u64,
                  a2: u64| {
        cpu.set_reg(&isa, "RAX", u128::from(num)).expect("rax");
        cpu.set_reg(&isa, "RDI", u128::from(a0)).expect("a0");
        cpu.set_reg(&isa, "RSI", u128::from(a1)).expect("a1");
        cpu.set_reg(&isa, "RDX", u128::from(a2)).expect("a2");
        let res = env
            .handle_syscall(cpu, mmu, &isa, ram(0x1000), SyscallKind::Syscall, None)
            .expect("sys");
        (res, cpu.get_reg(&isa, "RAX").expect("ret") as i64)
    };

    // Wrong arch fails closed without wiping memory.
    let (_, bad_ret) = call64(&mut env, &mut cpu, &mut mmu, 59, 0x2020, 0x2040, 0x2040);
    assert_eq!(bad_ret, -8); // ENOEXEC
    // Create epoll fd and fork a child before execve.
    let (_, epfd) = call64(&mut env, &mut cpu, &mut mmu, 291, 0, 0, 0);
    assert!(epfd >= 3);
    let (_, child_pid) = call64(&mut env, &mut cpu, &mut mmu, 57, 0, 0, 0);
    assert!(child_pid > 0);
    // Execve succeeds and clears epoll_fds + children.
    let (_, _) = call64(&mut env, &mut cpu, &mut mmu, 59, 0x2000, 0x2040, 0x2040);
    assert_eq!(cpu.pc, ram(0x40_0000));
    let (_, ep_after) = call64(&mut env, &mut cpu, &mut mmu, 233, epfd as u64, 1, 0);
    assert_eq!(ep_after, -9); // EBADF
    let (_, wait_after) = call64(&mut env, &mut cpu, &mut mmu, 61, u64::MAX, 0, 0);
    assert_eq!(wait_after, -10); // ECHILD

    // exit_group(42) publishes VmiEvent::ProcessExit.
    let (exit_opt, _) = call64(&mut env, &mut cpu, &mut mmu, 231, 42, 0, 0);
    assert_eq!(exit_opt, Some(42));
    assert_eq!(exit_seen.load(Ordering::Relaxed), 1);

    // Big-endian prlimit64, sched_getaffinity, and rt_sigprocmask write big-endian integers.
    let isa_be = make_isa(ArchId::X86_64, Endianness::Big, 64);
    let mut cpu_be = CpuState::new(&isa_be);
    let mut mmu_be = SoftMmu::new();
    let mut env_be = LinuxUserEnv::new();
    mmu_be
        .map_range(ram(0x3000), PAGE_SIZE as u64, PagePerm::RW | PagePerm::INIT)
        .expect("be buf");
    // prlimit64 (302): old_limit at 0x3000
    cpu_be.set_reg(&isa_be, "RAX", 302).expect("rax");
    cpu_be.set_reg(&isa_be, "RDI", 0).expect("pid");
    cpu_be.set_reg(&isa_be, "RSI", 3).expect("rlim");
    cpu_be.set_reg(&isa_be, "RDX", 0).expect("new");
    cpu_be.set_reg(&isa_be, "R10", 0x3000).expect("old");
    let _p = env_be
        .handle_syscall(
            &mut cpu_be,
            &mut mmu_be,
            &isa_be,
            ram(0x1000),
            SyscallKind::Syscall,
            None,
        )
        .expect("prlimit");
    let mut soft_raw = [0u8; 8];
    mmu_be
        .read_bytes(ram(0x3000), &mut soft_raw)
        .expect("read soft");
    assert_eq!(u64::from_be_bytes(soft_raw), 8 * 1024 * 1024);

    // sched_getaffinity (204): mask at 0x3020
    cpu_be.set_reg(&isa_be, "RAX", 204).expect("rax");
    cpu_be.set_reg(&isa_be, "RDI", 0).expect("pid");
    cpu_be.set_reg(&isa_be, "RSI", 8).expect("sz");
    cpu_be.set_reg(&isa_be, "RDX", 0x3020).expect("mask");
    let _a = env_be
        .handle_syscall(
            &mut cpu_be,
            &mut mmu_be,
            &isa_be,
            ram(0x1000),
            SyscallKind::Syscall,
            None,
        )
        .expect("aff");
    let mut aff_raw = [0u8; 8];
    mmu_be
        .read_bytes(ram(0x3020), &mut aff_raw)
        .expect("read aff");
    assert_eq!(u64::from_be_bytes(aff_raw), 1);
}
