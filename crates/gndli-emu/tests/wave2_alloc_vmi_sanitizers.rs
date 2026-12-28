//! Wave-2 integration & regression tests for `G29` `alloc_wire` (13 fast `mem*`/`str*`, 7-ISA
//! `return_from_hook`, `Preload` `ET_DYN` confinement & `AT_SECURE`, runtime `page_size()`,
//! stack redzones, `--deep-alloc-detect`), user-mode sanitizers (`Tsan4B`, `UbsanChecker`,
//! `LsanScanner`, `CxxEhBudget`), `G23` (`AsanAndTaint` CAS, lock-free `ViolationRing`, `VmiBus`),
//! paged `exec_tlb` execute-only soundness, and AArch64 `.sla` v4 `STLXP`/`NEON_uaddlv` fixes.

use std::sync::{Arc, Mutex};
use std::thread;

use gndli_core::{Address, AddressSpaceId, DEFAULT_RAM_SPACE, Endianness, ShadowTagMode};
use gndli_emu::{
    ASAN_POISON_BIT, AllocHookRouter, AllocKind, AllocPolicy, AllocWireConfig, AsanAndTaint,
    CpuState, CxxEhBudget, DropInAllocator, DropInAllocatorMode, EmuExit, Emulator, FastMemOp,
    HookTarget, LinuxUserEnv, LsanScanner, MemFaultKind, PagePerm, SanitizerKind, SoftMmu,
    StrippedFnHint, SyscallHandler, SyscallKind, Tsan4B, UbKind, UbsanChecker, UserSanitizerKind,
    UserSanitizerSuite, VaAccess, VaTranslation, VaTranslator, ViolationCode, ViolationRecord,
    ViolationRing, VmiBus, VmiEvent, VmiTopic, deep_detect_allocators, guest_bzero, guest_memchr,
    guest_memcmp, guest_memcpy, guest_memmove, guest_memset, guest_strchr, guest_strcmp,
    guest_strcpy, guest_strlen, guest_strncmp, guest_strncpy, guest_strnlen, return_from_hook,
    validate_confined_preload_path, validate_preload_et_dyn,
};
use gndli_sleigh::{LanguageRegistry, PcodeOp};

fn load_isa(lang: &str) -> Option<Arc<gndli_sleigh::CompiledIsa>> {
    let sla = std::env::var_os("GONDELI_GHIDRA_SLA_DIR")
        .or_else(|| std::env::var_os("GONDELI_SLEIGH_DIR"))?;
    let mut reg = LanguageRegistry::new();
    reg.scan_processors_dir(std::path::Path::new(&sla))
        .expect("scan sla dir");
    let isa = reg
        .load_language_with_config(lang, None, false)
        .expect("load isa");
    Some(Arc::new(isa))
}

struct ExecOnlyTranslator;

impl VaTranslator for ExecOnlyTranslator {
    fn is_enabled(&self) -> bool {
        true
    }

    fn translate(
        &self,
        _space: AddressSpaceId,
        vaddr: u64,
        access: VaAccess,
        _phys_read: gndli_emu::PhysReadCallback<'_>,
        _phys_write: gndli_emu::PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        // VA 0x2000 maps to PA 0x8000 as execute-only (`R=0, W=0, X=1`).
        if (vaddr & !0xfff) == 0x2000 {
            if access != VaAccess::Exec {
                return Err(MemFaultKind::PermissionDenied);
            }
            return Ok(VaTranslation {
                paddr: 0x8000 | (vaddr & 0xfff),
                page_size: 4_096,
                writable: false,
                executable: true,
            });
        }
        Ok(VaTranslation {
            paddr: vaddr,
            page_size: 4_096,
            writable: true,
            executable: true,
        })
    }
}

#[test]
fn exec_tlb_does_not_bypass_execute_only_read_and_mark_code_flush_once() {
    let mut mmu = SoftMmu::new();
    let sp = DEFAULT_RAM_SPACE;
    let rwx = PagePerm::MAP | PagePerm::READ | PagePerm::WRITE | PagePerm::EXEC | PagePerm::INIT;
    mmu.map_range(Address::new(sp, 0x8000), 0x1000, rwx)
        .expect("map");
    mmu.write_phys_raw(Address::new(sp, 0x8000), &[0x1f, 0x20, 0x03, 0xd5])
        .expect("write");
    mmu.set_translator(Some(Arc::new(ExecOnlyTranslator)));
    mmu.set_paging_enabled(true);

    // Fetch succeeds and populates `exec_tlb`.
    let mut buf = [0u8; 4];
    let n = mmu
        .fetch_bytes_mut(Address::new(sp, 0x2000), &mut buf, true)
        .expect("exec fetch");
    assert_eq!(n, 4);
    assert_eq!(buf, [0x1f, 0x20, 0x03, 0xd5]);

    // Data read via `read_bytes_ro` and `fast_page_read` must still fail (no exec->read leak).
    let mut rbuf = [0u8; 4];
    assert!(
        mmu.read_bytes_ro(Address::new(sp, 0x2000), &mut rbuf)
            .is_err()
    );
    assert!(mmu.fast_page_read(sp, 0x2000 >> 12).is_none());

    // `mark_code_range` flushes write TLB only on `0 -> 1` transition for the physical page.
    let ep0 = mmu.tlb_epoch();
    mmu.mark_code_range(Address::new(sp, 0x2000), 4)
        .expect("mark 1");
    let ep1 = mmu.tlb_epoch();
    assert_ne!(ep0, ep1);
    mmu.mark_code_range(Address::new(sp, 0x2004), 4)
        .expect("mark 2 same page");
    assert_eq!(ep1, mmu.tlb_epoch());
}

#[test]
fn fast_mem_13_ops_and_stack_redzones_and_preload_validation() {
    let mut mmu = SoftMmu::new();
    let sp = AddressSpaceId(0);
    let rw = PagePerm::MAP | PagePerm::READ | PagePerm::WRITE | PagePerm::INIT;
    mmu.map_range(Address::new(sp, 0x10000), 0x4000, rw)
        .expect("map");
    mmu.write_bytes(Address::new(sp, 0x10000), b"hello_world\0")
        .expect("w");

    assert_eq!(guest_strlen(&mut mmu, sp, 0x10000).unwrap(), 11);
    assert_eq!(guest_strnlen(&mut mmu, sp, 0x10000, 5).unwrap(), 5);
    assert_eq!(guest_strnlen(&mut mmu, sp, 0x10000, 64).unwrap(), 11);
    assert_eq!(
        guest_strcpy(&mut mmu, sp, 0x11000, 0x10000).unwrap(),
        0x11000
    );
    assert_eq!(guest_strcmp(&mut mmu, sp, 0x10000, 0x11000).unwrap(), 0);
    assert_eq!(guest_strncmp(&mut mmu, sp, 0x10000, 0x11000, 5).unwrap(), 0);
    assert_eq!(
        guest_strncpy(&mut mmu, sp, 0x12000, 0x10000, 5).unwrap(),
        0x12000
    );
    let mut tmp = [0u8; 8];
    mmu.read_bytes(Address::new(sp, 0x12000), &mut tmp).unwrap();
    assert_eq!(&tmp[..5], b"hello");
    assert!(guest_strcmp(&mut mmu, sp, 0x10000, 0x12000).unwrap() > 0);
    assert_eq!(
        guest_memchr(&mut mmu, sp, 0x10000, b'w', 11).unwrap(),
        0x10006
    );
    assert_eq!(guest_memchr(&mut mmu, sp, 0x10000, b'z', 11).unwrap(), 0);
    assert_eq!(guest_strchr(&mut mmu, sp, 0x10000, b'w').unwrap(), 0x10006);
    assert_eq!(guest_strchr(&mut mmu, sp, 0x10000, 0).unwrap(), 0x1000b);
    assert_eq!(guest_strchr(&mut mmu, sp, 0x10000, b'z').unwrap(), 0);
    guest_memcpy(&mut mmu, sp, 0x13000, 0x10000, 12).unwrap();
    guest_memmove(&mut mmu, sp, 0x13002, 0x13000, 10).unwrap();
    assert_ne!(guest_memcmp(&mut mmu, sp, 0x13000, 0x10000, 10).unwrap(), 0);
    guest_memset(&mut mmu, sp, 0x13000, 0xaa, 8).unwrap();
    guest_bzero(&mut mmu, sp, 0x13000, 4).unwrap();
    mmu.read_bytes(Address::new(sp, 0x13000), &mut tmp).unwrap();
    assert_eq!(tmp, [0, 0, 0, 0, 0xaa, 0xaa, 0xaa, 0xaa]);

    // Preload path confinement & ET_DYN check & AT_SECURE denial.
    assert!(validate_confined_preload_path("/lib/libwrap.so").is_ok());
    assert!(validate_confined_preload_path("").is_err());
    assert!(validate_confined_preload_path("../evil.so").is_err());
    assert!(validate_confined_preload_path("/lib//evil.so").is_err());
    assert!(validate_confined_preload_path("/lib/a\0b.so").is_err());
    let mut elf = vec![0u8; 64];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELF64
    elf[5] = 1; // LE
    elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    assert!(validate_preload_et_dyn(&elf).is_err());
    elf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
    assert!(validate_preload_et_dyn(&elf).is_ok());

    let mut cfg = AllocWireConfig {
        policy: AllocPolicy::Preload {
            path: "/lib/libwrap.so".into(),
        },
        secure: true,
        ..AllocWireConfig::default()
    };
    assert!(cfg.validate().is_err());
    cfg.secure = false;
    cfg.page_size = 16_384;
    let mut router = AllocHookRouter::new(cfg).expect("valid preload cfg");
    assert_eq!(router.page_size(), 16_384);
    router.attach_preload_image("/lib/libwrap.so", elf).unwrap();
    assert!(router.preload_image().is_some());

    // Invalid page_size rejected.
    let bad_cfg = AllocWireConfig {
        page_size: 12_000,
        ..AllocWireConfig::default()
    };
    assert!(bad_cfg.validate().is_err());

    // Stack redzones + Tier-2 stripped deep detect.
    let mut rz_cfg = AllocWireConfig {
        deep_alloc_detect: true,
        ..AllocWireConfig::default()
    };
    rz_cfg.page_size = 65_536;
    let mut rz = AllocHookRouter::new(rz_cfg).unwrap();
    rz.stack_redzones_mut()
        .push_frame(&mut mmu, 0x12000, 0x40, 16)
        .unwrap();
    assert_eq!(rz.stack_redzones().depth(), 1);
    assert!(
        mmu.read_bytes(Address::new(sp, 0x11ff8), &mut tmp[..1])
            .is_err()
    );
    let (kind, _) = rz.classify_fault(Address::new(sp, 0x11ff8)).unwrap();
    assert_eq!(kind, SanitizerKind::AsanOutOfBounds);
    assert!(rz.stack_redzones_mut().pop_frame(&mut mmu).unwrap());
    assert!(
        mmu.read_bytes(Address::new(sp, 0x11ff8), &mut tmp[..1])
            .is_ok()
    );

    let hints = vec![
        StrippedFnHint {
            addr: 0x401000,
            arg_count: 1,
            calls_brk_or_mmap: true,
            aligns_size_16: true,
            returns_value: true,
            ..StrippedFnHint::default()
        },
        StrippedFnHint {
            addr: 0x401100,
            arg_count: 2,
            multiplies_first_two_args: true,
            zeroes_result: true,
            returns_value: true,
            ..StrippedFnHint::default()
        },
        StrippedFnHint {
            addr: 0x401200,
            arg_count: 1,
            null_guard_arg0: true,
            reads_negative_header: true,
            returns_value: false,
            ..StrippedFnHint::default()
        },
    ];
    let deep = deep_detect_allocators(sp, &hints);
    assert_eq!(deep.len(), 3);
    assert_eq!(deep[0].kind, AllocKind::Malloc);
    assert_eq!(deep[1].kind, AllocKind::Calloc);
    assert_eq!(deep[2].kind, AllocKind::Free);
    assert_eq!(rz.install_deep_hints(&hints).len(), 3);
}

#[test]
fn user_sanitizers_tsan_ubsan_lsan_and_cxx_eh() {
    let sp = AddressSpaceId(0);
    let mut tsan = Tsan4B::new();
    tsan.on_thread_create(1, 2);
    // Unsynchronized W-W race.
    assert!(
        tsan.record_access(1, 0x100, Address::new(sp, 0x5000), 4, true, false)
            .is_none()
    );
    let race = tsan.record_access(2, 0x200, Address::new(sp, 0x5000), 4, true, false);
    assert!(race.is_some());
    assert_eq!(race.unwrap().kind, UserSanitizerKind::DataRace);
    // Disjoint bytes in same 4B granule -> no race.
    assert!(
        tsan.record_access(1, 0x100, Address::new(sp, 0x5004), 1, true, false)
            .is_none()
    );
    assert!(
        tsan.record_access(2, 0x200, Address::new(sp, 0x5005), 1, true, false)
            .is_none()
    );
    // Atomic-atomic -> no race.
    assert!(
        tsan.record_access(1, 0x100, Address::new(sp, 0x5008), 4, true, true)
            .is_none()
    );
    assert!(
        tsan.record_access(2, 0x200, Address::new(sp, 0x5008), 4, true, true)
            .is_none()
    );
    // Mutex-synchronized -> no race.
    assert!(
        tsan.record_access(1, 0x100, Address::new(sp, 0x5010), 4, true, false)
            .is_none()
    );
    tsan.on_mutex_unlock(1, 0x9000);
    tsan.on_mutex_lock(2, 0x9000);
    assert!(
        tsan.record_access(2, 0x200, Address::new(sp, 0x5010), 4, true, false)
            .is_none()
    );
    // Thread join -> no race.
    assert!(
        tsan.record_access(2, 0x200, Address::new(sp, 0x5020), 4, true, false)
            .is_none()
    );
    tsan.on_thread_join(1, 2);
    assert!(
        tsan.record_access(1, 0x100, Address::new(sp, 0x5020), 4, false, false)
            .is_none()
    );

    let mut ub = UbsanChecker::new();
    assert!(
        !ub.check_signed_add(0x10, i64::from(i32::MAX), 1, 32)
            .unwrap()
    );
    assert!(
        !ub.check_signed_sub(0x11, i64::from(i32::MIN), 1, 32)
            .unwrap()
    );
    assert!(
        !ub.check_signed_mul(0x12, i64::from(i32::MAX), 2, 32)
            .unwrap()
    );
    assert!(!ub.check_shift(0x13, 32, 32).unwrap());
    assert!(!ub.check_shift(0x14, -1, 32).unwrap());
    assert!(!ub.check_div(0x15, 10, 0, 32, true).unwrap());
    assert!(
        !ub.check_div(0x16, i64::from(i32::MIN), -1, 32, true)
            .unwrap()
    );
    assert!(!ub.check_pointer(0x17, 0, 4).unwrap());
    assert!(!ub.check_pointer(0x18, 0x1002, 4).unwrap());
    assert!(ub.check_pointer(0x19, 0x1004, 4).unwrap());
    assert_eq!(ub.findings().len(), 9);
    assert_eq!(ub.findings()[0].aux, UbKind::SignedAddOverflow as u32);

    // LSan conservative mark-and-sweep.
    let mut mmu = SoftMmu::new();
    let rw = PagePerm::MAP | PagePerm::READ | PagePerm::WRITE | PagePerm::INIT;
    mmu.map_range(Address::new(sp, 0x10000), 0x1000, rw)
        .unwrap();
    let mut alloc = DropInAllocator::new(sp, 0x200000, 0x100000, DropInAllocatorMode::Redzone);
    let p_reg = alloc.malloc(&mut mmu, 32).unwrap();
    let p_trans = alloc.malloc(&mut mmu, 64).unwrap();
    let p_stack = alloc.malloc(&mut mmu, 48).unwrap();
    let p_leak = alloc.malloc(&mut mmu, 24).unwrap();
    mmu.write_bytes(
        Address::new(sp, p_reg),
        &p_trans.wrapping_add(8).to_le_bytes(),
    )
    .unwrap();
    mmu.write_bytes(Address::new(sp, 0x10000), &p_stack.to_le_bytes())
        .unwrap();
    let report = LsanScanner::scan(
        &alloc,
        &mmu,
        &[p_reg],
        &[(sp, 0x10000, 0x100)],
        8,
        Endianness::Little,
    );
    assert_eq!(report.total_live, 4);
    assert_eq!(report.reachable, 3);
    assert_eq!(report.leaks.len(), 1);
    assert_eq!(report.leaks[0].ptr, p_leak);
    assert_eq!(report.leaked_bytes, 24);

    // CxxEhBudget.
    let mut eh = CxxEhBudget::new(2, 3, 2);
    eh.enter_throw(0x1).unwrap();
    eh.step_unwind(0x2).unwrap();
    eh.enter_throw(0x3).unwrap();
    assert!(eh.enter_throw(0x4).is_err()); // depth
    eh.enter_catch();
    eh.enter_throw(0x5).unwrap();
    assert!(eh.enter_throw(0x6).is_err()); // throws
    eh.step_unwind(0x7).unwrap();
    assert!(eh.step_unwind(0x8).is_err()); // steps
    eh.reset();
    assert_eq!(eh.active_depth(), 0);

    let ring = ViolationRing::new(16);
    let suite = UserSanitizerSuite {
        tsan: Some(tsan),
        ubsan: Some(ub),
        cxx_eh: Some(eh),
        active_tid: 1,
    };
    assert!(suite.flush_into_ring(&ring) >= 10);
}

#[test]
fn asan_and_taint_cas_preserves_poison_violation_ring_and_vmi_bus() {
    let plane = Arc::new(AsanAndTaint::new());
    plane.set_asan_poison_preserving_taint(0x1234, true);
    plane.set_taint_preserving_asan(0x1234, 0xFF); // masked to 0x7F, preserves 0x80
    assert_eq!(plane.load_raw(0x1234), 0xFF);
    plane.clear_taint_preserving_asan(0x1234);
    assert_eq!(plane.load_raw(0x1234), ASAN_POISON_BIT);
    plane.or_taint_preserving_asan(0x1234, 0x15);
    plane.set_asan_poison_preserving_taint(0x1234, false);
    assert_eq!(plane.load_raw(0x1234), 0x15);

    // Concurrent CAS stress: taint thread sets/clears 0x7F, poison bit stays strictly 0x80.
    plane.set_asan_poison_preserving_taint(0x2000, true);
    let p1 = Arc::clone(&plane);
    let p2 = Arc::clone(&plane);
    let t1 = thread::spawn(move || {
        for i in 0u32..5_000 {
            let _prev = p1.set_taint_preserving_asan(0x2000, (i & 0x7F) as u8);
        }
    });
    let t2 = thread::spawn(move || {
        for i in 0u32..5_000 {
            let _prev = p2.or_taint_preserving_asan(0x2000, ((i * 3) & 0x7F) as u8);
            assert!(p2.is_poisoned(0x2000));
        }
    });
    t1.join().unwrap();
    t2.join().unwrap();
    assert!(plane.is_poisoned(0x2000));

    // Bounded lock-free ViolationRing FIFO + overflow drop counter + MPSC.
    let ring = Arc::new(ViolationRing::new(4));
    assert_eq!(ring.capacity(), 4);
    for i in 0..6u64 {
        let ok = ring.try_push(ViolationRecord {
            code: ViolationCode::TaintSink,
            addr: i,
            ..ViolationRecord::default()
        });
        assert_eq!(ok, i < 4);
    }
    assert_eq!(ring.dropped(), 2);
    let drained = ring.drain_up_to(10);
    let addrs: Vec<u64> = drained.iter().map(|r| r.addr).collect();
    assert_eq!(addrs, vec![0, 1, 2, 3]);

    // VmiBus deterministic ordering + topic filter + unsubscribe inside callback (no deadlock).
    let bus = VmiBus::new();
    let order = Arc::new(Mutex::new(Vec::new()));
    let o1 = Arc::clone(&order);
    let _id1 = bus.subscribe(
        [VmiTopic::Breakpoint],
        Arc::new(move |_| o1.lock().unwrap().push(1)),
    );
    let o2 = Arc::clone(&order);
    let bus_clone = bus.clone();
    let id2_slot = Arc::new(Mutex::new(None));
    let id2_slot_c = Arc::clone(&id2_slot);
    let id2 = bus.subscribe(
        [],
        Arc::new(move |_| {
            o2.lock().unwrap().push(2);
            if let Some(id) = *id2_slot_c.lock().unwrap() {
                let _removed = bus_clone.unsubscribe(id);
            }
        }),
    );
    *id2_slot.lock().unwrap() = Some(id2);
    bus.publish(&VmiEvent::Breakpoint(Address::new(DEFAULT_RAM_SPACE, 0x10)));
    bus.publish(&VmiEvent::Breakpoint(Address::new(DEFAULT_RAM_SPACE, 0x20)));
    assert_eq!(*order.lock().unwrap(), vec![1, 2, 1]);
}

#[test]
fn real_sla_aarch64_stlxp_uaddlv_and_x86_alloc_router_and_vmi_syscall() {
    if let Some(a64) = load_isa("AARCH64:LE:64:v8A") {
        // 1. 64-bit `stlxp w0, x1, x2, [x3]` = 0xc820_8861 must add +8 (not +4) for Rt2 store.
        let stlxp: u32 = 0xc820_8861;
        let dec = a64
            .decode(
                Address::new(a64.info().default_space, 0x1000),
                &stlxp.to_le_bytes(),
                a64.default_context(),
            )
            .expect("decode stlxp");
        let const_sp = a64.info().const_space;
        let has_add8 = dec.ops.iter().any(|op| {
            op.op == PcodeOp::IntAdd
                && op
                    .inputs
                    .get(1)
                    .is_some_and(|c| c.space == const_sp && c.offset == 8)
        });
        assert!(has_add8, "64-bit stlxp missing +8 offset: {:?}", dec.ops);

        // 2. `uaddlv h0, v0.8b` (0x2e30_3800) must zero upper bytes of q0 and clear shadow.
        let mut emu = Emulator::from_compiled_isa(Arc::clone(&a64));
        let sp = a64.info().default_space;
        let rwx =
            PagePerm::MAP | PagePerm::READ | PagePerm::WRITE | PagePerm::EXEC | PagePerm::INIT;
        emu.mmu_mut()
            .map_range(Address::new(sp, 0x1000), 0x1000, rwx)
            .unwrap();
        // `cnt v0.8b, v0.8b` (0x0e205800), `uaddlv h0, v0.8b` (0x2e303800)
        let mut code = Vec::new();
        code.extend_from_slice(&0x0e20_5800u32.to_le_bytes());
        code.extend_from_slice(&0x2e30_3800u32.to_le_bytes());
        emu.mmu_mut()
            .write_bytes(Address::new(sp, 0x1000), &code)
            .unwrap();
        emu.set_pc(Address::new(sp, 0x1000));
        emu.set_reg("q0", 0xdead_beef_cafe_babe_ffff_ffff_ffff_ffffu128)
            .unwrap();
        emu.set_shadow_mode(ShadowTagMode::BitExact);
        let q0 = a64.info().registers.varnode_by_name("q0").unwrap();
        emu.shadow_mut().set_reg_range(q0.offset as usize, 16, 1);
        assert_eq!(emu.run(2), EmuExit::StepLimit);
        let q0_val = emu.get_reg("q0").unwrap();
        assert_eq!(
            q0_val, 64,
            "uaddlv must zero upper bytes of q0, got {q0_val:#x}"
        );
        assert_eq!(
            emu.shadow_mut().get_reg_range(q0.offset as usize + 2, 14),
            0
        );

        // 3. AArch64 `return_from_hook`.
        let mut cpu = CpuState::new(a64.info());
        cpu.set_reg(a64.info(), "x30", 0x4020).unwrap();
        let next = return_from_hook(&mut cpu, emu.mmu_mut(), a64.info(), Some(0x1234)).unwrap();
        assert_eq!(next.offset, 0x4020);
        assert_eq!(cpu.get_reg(a64.info(), "x0").unwrap(), 0x1234);
    }

    if let Some(x64) = load_isa("x86:LE:64:default") {
        let mut emu = Emulator::from_compiled_isa(Arc::clone(&x64));
        let sp = x64.info().default_space;
        let rw = PagePerm::MAP | PagePerm::READ | PagePerm::WRITE | PagePerm::INIT;
        emu.mmu_mut()
            .map_range(Address::new(sp, 0x70000), 0x1000, rw)
            .unwrap();
        emu.mmu_mut()
            .map_range(Address::new(sp, 0x1000), 0x1000, rw | PagePerm::EXEC)
            .unwrap();
        // `hlt` at 0x1010; fake `malloc` at 0x2000; fake `strlen` at 0x2100.
        emu.mmu_mut()
            .write_bytes(Address::new(sp, 0x1010), &[0xf4])
            .unwrap();
        emu.mmu_mut()
            .write_bytes(Address::new(sp, 0x70800), &0x1010u64.to_le_bytes())
            .unwrap();
        emu.set_reg("RSP", 0x70800).unwrap();
        emu.set_reg("RDI", 32).unwrap();
        emu.set_pc(Address::new(sp, 0x2000));

        let mut router = AllocHookRouter::new(AllocWireConfig::default()).unwrap();
        router.register_hook(0x2000, HookTarget::Alloc(AllocKind::Malloc));
        router.register_hook(0x2100, HookTarget::FastMem(FastMemOp::Strlen));
        emu.install_alloc_router(router);
        assert!(emu.has_alloc_router());
        assert_eq!(emu.run(10), EmuExit::Halted);
        let ptr = emu.get_reg("RAX").unwrap() as u64;
        assert!(ptr >= 0x5000_0000);
        assert_eq!(emu.get_reg("RSP").unwrap(), 0x70808);
        assert_eq!(
            emu.extras()
                .unwrap()
                .alloc_router
                .as_ref()
                .unwrap()
                .dispatch_count(),
            1
        );

        // Self-returning hook respects `max_insns` budget (no infinite loop).
        emu.mmu_mut()
            .write_bytes(Address::new(sp, 0x707f8), &0x2000u64.to_le_bytes())
            .unwrap();
        // `malloc` pops RSP so point to 0x2000 repeatedly by filling stack:
        for i in 0..8u64 {
            emu.mmu_mut()
                .write_bytes(Address::new(sp, 0x70700 + i * 8), &0x2000u64.to_le_bytes())
                .unwrap();
        }
        emu.cpu_mut().halted = false;
        emu.set_reg("RSP", 0x70700).unwrap();
        emu.set_reg("RDI", 8).unwrap();
        emu.set_pc(Address::new(sp, 0x2000));
        assert_eq!(emu.run(3), EmuExit::StepLimit);

        // `LinuxUserEnv` runtime page_size + VmiGuestSyscall emission.
        let mut env = LinuxUserEnv::new();
        assert_eq!(env.page_size(), 4096);
        env.set_page_size(16_384).unwrap();
        assert_eq!(env.page_size(), 16_384);
        assert!(env.set_page_size(3000).is_err());
        env.set_secure(true);
        assert!(env.is_secure());
        let bus = VmiBus::new();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_c = Arc::clone(&seen);
        bus.subscribe(
            [VmiTopic::GuestSyscall],
            Arc::new(move |ev| {
                if let VmiEvent::GuestSyscall(sc) = ev {
                    seen_c.lock().unwrap().push((sc.num, sc.ret));
                }
            }),
        );
        env.set_vmi_bus(Some(bus));
        let mut cpu = CpuState::new(x64.info());
        cpu.set_reg(x64.info(), "RAX", 39).unwrap(); // getpid on x86_64
        let _exit = env
            .handle_syscall(
                &mut cpu,
                emu.mmu_mut(),
                x64.info(),
                Address::new(sp, 0x1000),
                SyscallKind::Syscall,
                None,
            )
            .unwrap();
        assert_eq!(*seen.lock().unwrap(), vec![(39, Some(1000))]);
    }
}

#[test]
fn review_479_regressions_ubsan_tsan_lsan_fortify_and_hot_isa() {
    // MAJOR #5: narrow div-by-zero with nonzero upper bits in `den`.
    let mut ub = UbsanChecker::new();
    assert!(!ub.check_div(0x1, 10, 0x1_0000_0000, 32, true).unwrap());
    assert!(!ub.check_div(0x2, 10, 0x1_0000, 16, false).unwrap());
    assert!(!ub.check_div(0x3, 10, 0x100, 8, false).unwrap());
    assert!(ub.check_div(0x4, 10, 0x1_0000_0002, 32, false).unwrap());
    assert_eq!(ub.findings().len(), 3);
    assert!(
        ub.findings()
            .iter()
            .all(|f| f.aux == UbKind::DivByZero as u32)
    );

    // MINOR: TSan atomic write does not overwrite an earlier non-atomic write from the same tid.
    let sp = AddressSpaceId(0);
    let mut tsan = Tsan4B::new();
    tsan.on_thread_create(1, 2);
    assert!(
        tsan.record_access(1, 0x10, Address::new(sp, 0x6000), 4, true, false)
            .is_none()
    );
    assert!(
        tsan.record_access(1, 0x14, Address::new(sp, 0x6000), 4, true, true)
            .is_none()
    );
    assert!(
        tsan.record_access(2, 0x20, Address::new(sp, 0x6000), 4, false, false)
            .is_some()
    );

    // MINOR: LSan scans neighbor words across an unmapped/redzone byte in the same 4 KiB page.
    let mut mmu = SoftMmu::new();
    let rw = PagePerm::MAP | PagePerm::READ | PagePerm::WRITE | PagePerm::INIT;
    mmu.map_range(Address::new(sp, 0x20000), 0x1000, rw)
        .unwrap();
    let mut alloc = DropInAllocator::new(sp, 0x300000, 0x100000, DropInAllocatorMode::Redzone);
    let p_keep = alloc.malloc(&mut mmu, 32).unwrap();
    mmu.write_bytes(Address::new(sp, 0x20010), &p_keep.to_le_bytes())
        .unwrap();
    mmu.protect_range(Address::new(sp, 0x20000), 8, PagePerm::empty())
        .unwrap();
    let rep = LsanScanner::scan(
        &alloc,
        &mmu,
        &[],
        &[(sp, 0x20000, 0x100)],
        8,
        Endianness::Little,
    );
    assert_eq!(rep.reachable, 1);
    assert!(rep.leaks.is_empty());

    // MINOR: fortified `*_chk` aliases are excluded so guest `dstlen` checks remain active.
    assert_eq!(FastMemOp::classify("__memcpy_chk"), None);
    assert_eq!(FastMemOp::classify("__memmove_chk"), None);
    assert_eq!(FastMemOp::classify("__memset_chk"), None);
    assert_eq!(FastMemOp::classify("memcpy"), Some(FastMemOp::Memcpy));

    // MAJOR #1: AArch64 `LDRAA`/`LDRAB` (bit 21 == 1) must NOT match `hot_isa` LDR/STR.
    if let Some(a64) = load_isa("AARCH64:LE:64:v8A") {
        let hot = a64.with_hot_isa(true);
        let ctx = hot.default_context();
        let addr = Address::new(hot.info().default_space, 0x1000);
        for word in [0xf820_0400u32, 0xf860_0400, 0xb820_0400, 0xb860_0400] {
            assert!(
                hot.decode_hot_only(addr, &word.to_le_bytes(), ctx)
                    .is_none(),
                "word {word:#010x} (bit 21 == 1) must not hit hot_isa"
            );
        }
        // Valid pre/post-index `str`/`ldr` (bit 21 == 0) still hit `hot_isa`.
        for word in [0xf81f_0fe0u32, 0xf841_07e0] {
            assert!(
                hot.decode_hot_only(addr, &word.to_le_bytes(), ctx)
                    .is_some()
            );
        }
    }

    // MAJOR #2: x86_64 `CALL RSP` (`ff d4`) jumps to original `RSP` (not `RSP - 8`), and
    // near-`u64::MAX` `decode_hot_only` never panics in debug mode.
    if let Some(x64) = load_isa("x86:LE:64:default") {
        let hot = x64.with_hot_isa(true);
        let ctx = hot.default_context();
        let dsp = hot.info().default_space;
        let dec = hot
            .decode_hot_only(Address::new(dsp, 0x1000), &[0xff, 0xd4], ctx)
            .expect("call rsp hot hit");
        let rsp_vn = hot.info().registers.varnode_by_name("RSP").unwrap();
        let call_ind = dec.ops.iter().find(|o| o.op == PcodeOp::CallInd).unwrap();
        assert_ne!(
            call_ind.inputs[0], rsp_vn,
            "CALL RSP must copy RSP before decrement"
        );
        let _hi = hot.decode_hot_only(Address::new(dsp, u64::MAX - 2), &[0x48, 0x89, 0xc3], ctx);
    }
}
