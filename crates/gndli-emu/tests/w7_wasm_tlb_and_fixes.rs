// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-7 regression tests for `gndli-emu`: `SoftMmu::resolve_wasm_tlb_page` soundness,
//! x87 `fsin`/`fcos` standalone `C2` synchronization, MTE granule tag preservation across
//! failing `realloc`/`reallocarray`, and CoW `page_pool` snapshot/clone isolation.

#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use gndli_core::{
    Address, AddressSpaceId, AddressSpaceKind, AlignedVpn, ArchId, Endianness, MmuMode,
};
use gndli_emu::{
    AllocHookRouter, AllocKind, AllocPolicy, AllocWireConfig, CpuState, DefaultUserOpHandler,
    EmuExit, Emulator, FidelityTracker, HookTarget, MemFaultKind, MteLite, PAGE_SHIFT, PAGE_SIZE,
    PagePerm, PhysReadCallback, PhysWriteCallback, SoftMmu, UserOpContext, UserOpHandler,
    UserOpOutcome, VaAccess, VaTranslation, VaTranslator, Value, WasmTlbPage,
};
use gndli_sleigh::{
    ContextState, IsaInfo, LanguageRegistry, RegisterDef, RegisterMap, SpaceDef, UserOpId,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

fn ram(off: u64) -> Address {
    Address::new(RAM, off)
}

fn vpn_of(addr: u64) -> AlignedVpn {
    AlignedVpn::from_va(addr)
}

fn make_x86_64_isa() -> IsaInfo {
    let reg_list: Vec<RegisterDef> = [
        ("RAX", 0, 8),
        ("RBX", 8, 8),
        ("RCX", 16, 8),
        ("RDX", 24, 8),
        ("RSP", 32, 8),
        ("RSI", 40, 8),
        ("RDI", 48, 8),
        ("RIP", 96, 8),
        ("C2", 128, 1),
        ("FPUStatusWord", 136, 2),
    ]
    .into_iter()
    .map(|(name, offset, size)| RegisterDef {
        name: name.to_string(),
        offset,
        size,
    })
    .collect();
    IsaInfo {
        language_id: "mock:x86_64:w7".to_string(),
        arch: ArchId::X86_64,
        endian: Endianness::Little,
        addr_bits: 64,
        max_inst_len: 15,
        default_space: RAM,
        register_space: REG,
        const_space: CONST,
        unique_space: UNIQUE,
        unique_base: 0x100,
        unique_mask: 0xffff_ffff,
        program_counter: Some("RIP".to_string()),
        stack_pointer: Some("RSP".to_string()),
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        registers: RegisterMap::new(REG, reg_list),
        spaces: vec![
            SpaceDef {
                id: RAM,
                name: "ram".to_string(),
                kind: AddressSpaceKind::Ram,
                addr_bytes: 8,
                wordsize: 1,
                is_default: true,
                big_endian: false,
            },
            SpaceDef {
                id: CONST,
                name: "const".to_string(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: REG,
                name: "register".to_string(),
                kind: AddressSpaceKind::Register,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: UNIQUE,
                name: "unique".to_string(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
        ],
        user_ops: vec!["fsin".to_string(), "fcos".to_string()],
        context_fields: Vec::new(),
    }
}

#[test]
fn wasm_tlb_page_basic_perms_cow_and_snapshots() {
    let mut mmu = SoftMmu::new();

    // Unmapped page and out-of-range VPN.
    assert!(mmu.resolve_wasm_tlb_page(RAM, 0x10, false).is_none());
    assert!(mmu.resolve_wasm_tlb_page(RAM, 0x10, true).is_none());
    let bad_vpn = (u64::MAX >> PAGE_SHIFT) + 1;
    assert!(mmu.resolve_wasm_tlb_page(RAM, bad_vpn, false).is_none());
    assert!(mmu.resolve_wasm_tlb_page(RAM, bad_vpn, true).is_none());

    // RO page: read succeeds, write fails, read_tlb not populated.
    let ro_va = 0x1_0000u64;
    mmu.map_range(ram(ro_va), PAGE_SIZE as u64, PagePerm::R | PagePerm::INIT)
        .expect("map ro");
    let ro = mmu
        .resolve_wasm_tlb_page(RAM, ro_va >> PAGE_SHIFT, false)
        .expect("ro read");
    assert!(ro.readable);
    assert!(!ro.writable);
    assert!(ro.host_mut_ptr.is_null());
    assert_eq!(ro.tlb_epoch, mmu.tlb_epoch());
    assert!(!mmu.has_read_tlb_entry(RAM, vpn_of(ro_va), MmuMode::USER));
    assert!(
        mmu.resolve_wasm_tlb_page(RAM, ro_va >> PAGE_SHIFT, true)
            .is_none()
    );

    // Two RW pages initially share the same zero page; write resolution must NOT break CoW.
    let rw_a = 0x2_0000u64;
    let rw_b = 0x2_1000u64;
    mmu.map_range(ram(rw_a), (PAGE_SIZE * 2) as u64, PagePerm::RW)
        .expect("map rw");
    let ra_before = mmu
        .resolve_wasm_tlb_page(RAM, rw_a >> PAGE_SHIFT, false)
        .expect("rw_a read");
    let rb_before = mmu
        .resolve_wasm_tlb_page(RAM, rw_b >> PAGE_SHIFT, false)
        .expect("rw_b read");
    assert_eq!(ra_before.host_ptr, rb_before.host_ptr);
    assert!(
        mmu.resolve_wasm_tlb_page(RAM, rw_a >> PAGE_SHIFT, true)
            .is_none()
    );
    let ra_still = mmu
        .resolve_wasm_tlb_page(RAM, rw_a >> PAGE_SHIFT, false)
        .expect("rw_a still shared");
    assert_eq!(ra_still.host_ptr, rb_before.host_ptr);

    // After write_bytes breaks CoW, rw_a resolves as readable + writable.
    mmu.write_bytes(ram(rw_a), &[0x42, 0x99]).expect("write a");
    let wa: WasmTlbPage = mmu
        .resolve_wasm_tlb_page(RAM, rw_a >> PAGE_SHIFT, true)
        .expect("rw_a write");
    assert!(wa.readable);
    assert!(wa.writable);
    assert!(!wa.host_mut_ptr.is_null());
    assert_eq!(wa.host_ptr, wa.host_mut_ptr.cast_const());
    assert_ne!(wa.host_ptr, rb_before.host_ptr);
    assert_eq!(wa.tlb_epoch, mmu.tlb_epoch());

    // Write-only page resolves with readable == false, writable == true once private.
    let wo_va = 0x3_0000u64;
    mmu.map_range(
        ram(wo_va),
        PAGE_SIZE as u64,
        PagePerm::MAP | PagePerm::WRITE,
    )
    .expect("map wo");
    mmu.write_bytes(ram(wo_va), &[0x7f]).expect("write wo");
    assert!(
        mmu.resolve_wasm_tlb_page(RAM, wo_va >> PAGE_SHIFT, false)
            .is_none()
    );
    let wo = mmu
        .resolve_wasm_tlb_page(RAM, wo_va >> PAGE_SHIFT, true)
        .expect("wo write");
    assert!(!wo.readable);
    assert!(wo.writable);
    assert!(!wo.host_mut_ptr.is_null());

    // Snapshot shares L1Chunk and bumps tlb_epoch; resolve write must return None without
    // invalidating read_tlb or breaking CoW.
    let mut byte = [0u8; 1];
    mmu.read_bytes(ram(rw_a), &mut byte).expect("prime rtlb");
    assert!(mmu.has_read_tlb_entry(RAM, vpn_of(rw_a), MmuMode::USER));
    let ep_before_snap = mmu.tlb_epoch();
    let snap = mmu.snapshot();
    assert!(mmu.tlb_epoch() > ep_before_snap);
    assert!(
        mmu.resolve_wasm_tlb_page(RAM, rw_a >> PAGE_SHIFT, true)
            .is_none()
    );
    assert!(mmu.has_read_tlb_entry(RAM, vpn_of(rw_a), MmuMode::USER));
    assert_eq!(
        mmu.resolve_wasm_tlb_page(RAM, rw_a >> PAGE_SHIFT, false)
            .expect("read after snap")
            .host_ptr,
        wa.host_ptr
    );

    // Even after breaking L1Chunk CoW via a sibling page (rw_b), rw_a's PageData is still
    // shared with `snap`, so write resolution must return None.
    mmu.write_bytes(ram(rw_b), &[0x11]).expect("write b");
    assert!(
        mmu.resolve_wasm_tlb_page(RAM, rw_a >> PAGE_SHIFT, true)
            .is_none()
    );

    // Writing rw_a breaks PageData CoW; write succeeds with a new backing pointer and `snap`
    // retains the original byte.
    mmu.write_bytes(ram(rw_a), &[0xaa]).expect("write a2");
    let wa2 = mmu
        .resolve_wasm_tlb_page(RAM, rw_a >> PAGE_SHIFT, true)
        .expect("rw_a write2");
    assert_ne!(wa2.host_ptr, wa.host_ptr);

    // Cached read_tlb entry on an already-private page is dropped so write succeeds.
    mmu.read_bytes(ram(rw_a), &mut byte).expect("prime rtlb2");
    assert!(mmu.has_read_tlb_entry(RAM, vpn_of(rw_a), MmuMode::USER));
    let wa3 = mmu
        .resolve_wasm_tlb_page(RAM, rw_a >> PAGE_SHIFT, true)
        .expect("rw_a write3");
    assert_eq!(wa3.host_ptr, wa2.host_ptr);
    assert!(!mmu.has_read_tlb_entry(RAM, vpn_of(rw_a), MmuMode::USER));

    // Snapshot data is untouched.
    mmu.restore(&snap);
    mmu.read_bytes(ram(rw_a), &mut byte).expect("read restored");
    assert_eq!(byte[0], 0x42);

    // Unmap bumps tlb_epoch.
    let ep_before_unmap = mmu.tlb_epoch();
    mmu.unmap_range(ram(rw_a), PAGE_SIZE as u64).expect("unmap");
    assert!(mmu.tlb_epoch() > ep_before_unmap);
}

#[test]
fn wasm_tlb_page_dirty_log_code_watch_uninit_and_mte() {
    let mut mmu = SoftMmu::new();
    let va = 0x10_0000u64;
    let vpn = va >> PAGE_SHIFT;
    mmu.map_range(ram(va), PAGE_SIZE as u64, PagePerm::RWX | PagePerm::INIT)
        .expect("map");
    mmu.write_bytes(ram(va), &[0xde, 0xad]).expect("seed");
    assert!(mmu.resolve_wasm_tlb_page(RAM, vpn, true).is_some());

    // Active dirty_log rejects write before first write_bytes, accepts after, and restores cleanly.
    mmu.begin_dirty_log();
    assert!(mmu.resolve_wasm_tlb_page(RAM, vpn, false).is_some());
    assert!(mmu.resolve_wasm_tlb_page(RAM, vpn, true).is_none());
    assert!(mmu.dirty_log().is_empty());
    mmu.write_bytes(ram(va), &[0xbe, 0xef]).expect("dirty w");
    assert!(mmu.resolve_wasm_tlb_page(RAM, vpn, true).is_some());
    let ep = mmu.tlb_epoch();
    assert_eq!(mmu.restore_dirty(true), 1);
    assert!(mmu.tlb_epoch() > ep);
    assert!(mmu.resolve_wasm_tlb_page(RAM, vpn, true).is_none());
    let mut buf = [0u8; 2];
    mmu.read_bytes(ram(va), &mut buf).expect("restored");
    assert_eq!(buf, [0xde, 0xad]);
    mmu.stop_dirty_log();

    // IN_CODE_CACHE: read succeeds, write returns None.
    mmu.write_bytes(ram(va), &[0x90]).expect("make priv");
    mmu.mark_code_range(ram(va), 1).expect("mark code");
    assert!(mmu.resolve_wasm_tlb_page(RAM, vpn, false).is_some());
    assert!(mmu.resolve_wasm_tlb_page(RAM, vpn, true).is_none());
    mmu.clear_code_range(ram(va), 1).expect("clear code");

    // READ_WATCH: read returns None; write succeeds with readable == false.
    mmu.set_watchpoint(ram(va), 1, true, false, true)
        .expect("rwatch");
    assert!(mmu.resolve_wasm_tlb_page(RAM, vpn, false).is_none());
    let rw_watched = mmu.resolve_wasm_tlb_page(RAM, vpn, true).expect("w ok");
    assert!(!rw_watched.readable);
    assert!(rw_watched.writable);
    mmu.set_watchpoint(ram(va), 1, true, false, false)
        .expect("clear rwatch");

    // WRITE_WATCH: read succeeds, write returns None.
    mmu.set_watchpoint(ram(va), 1, false, true, true)
        .expect("wwatch");
    assert!(mmu.resolve_wasm_tlb_page(RAM, vpn, false).is_some());
    assert!(mmu.resolve_wasm_tlb_page(RAM, vpn, true).is_none());
    mmu.set_watchpoint(ram(va), 1, false, true, false)
        .expect("clear wwatch");

    // check_uninit: write always None; read allowed only when fully INIT.
    mmu.set_check_uninit(true);
    assert!(mmu.resolve_wasm_tlb_page(RAM, vpn, false).is_some());
    assert!(mmu.resolve_wasm_tlb_page(RAM, vpn, true).is_none());
    mmu.set_init_range(ram(va), 1, false).expect("uninit");
    assert!(mmu.resolve_wasm_tlb_page(RAM, vpn, false).is_none());
    mmu.set_check_uninit(false);

    // mte_enabled: both read and write return None.
    mmu.set_mte_enabled(true);
    assert!(mmu.resolve_wasm_tlb_page(RAM, vpn, false).is_none());
    assert!(mmu.resolve_wasm_tlb_page(RAM, vpn, true).is_none());
}

struct TestPager {
    require_ad_write: AtomicBool,
    ad_write_attempts: AtomicUsize,
}

impl VaTranslator for TestPager {
    fn is_enabled(&self) -> bool {
        true
    }

    fn translate(
        &self,
        _space: AddressSpaceId,
        vaddr: u64,
        access: VaAccess,
        _phys_read: PhysReadCallback<'_>,
        phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        let vpn = vaddr >> PAGE_SHIFT;
        let off = vaddr & (PAGE_SIZE as u64 - 1);
        if self.require_ad_write.load(Ordering::Relaxed) {
            self.ad_write_attempts.fetch_add(1, Ordering::Relaxed);
            phys_write(0x50_0000, &[1])?;
        }
        match vpn {
            // VPN 0x100 -> PA 0x200_000 (RW)
            0x100 => Ok(VaTranslation {
                paddr: 0x20_0000 | off,
                page_size: PAGE_SIZE as u64,
                writable: true,
                executable: false,
            }),
            // VPN 0x101 -> PA 0x20_1000 (RO)
            0x101 => Ok(VaTranslation {
                paddr: 0x20_1000 | off,
                page_size: PAGE_SIZE as u64,
                writable: false,
                executable: false,
            }),
            // VPN 0x102 -> PA 0x20_2000 (write-only)
            0x102 => match access {
                VaAccess::Write => Ok(VaTranslation {
                    paddr: 0x20_2000 | off,
                    page_size: PAGE_SIZE as u64,
                    writable: true,
                    executable: false,
                }),
                VaAccess::Read => Err(MemFaultKind::NoRead),
                VaAccess::Exec => Err(MemFaultKind::NoExec),
            },
            _ => Err(MemFaultKind::Unmapped),
        }
    }
}

#[test]
fn wasm_tlb_page_paging_no_ad_mutation_and_write_only() {
    let mut mmu = SoftMmu::new();
    for pa in [0x20_0000u64, 0x20_1000, 0x20_2000, 0x50_0000] {
        mmu.map_range(ram(pa), PAGE_SIZE as u64, PagePerm::RW | PagePerm::INIT)
            .expect("map pa");
        mmu.write_bytes(ram(pa), &[0x55]).expect("make priv");
    }
    let pager = Arc::new(TestPager {
        require_ad_write: AtomicBool::new(false),
        ad_write_attempts: AtomicUsize::new(0),
    });
    mmu.set_translator(Some(Arc::clone(&pager) as Arc<dyn VaTranslator>));

    let rw = mmu
        .resolve_wasm_tlb_page(RAM, 0x100, true)
        .expect("paged rw");
    assert!(rw.readable && rw.writable);

    assert!(mmu.resolve_wasm_tlb_page(RAM, 0x101, false).is_some());
    assert!(mmu.resolve_wasm_tlb_page(RAM, 0x101, true).is_none());

    let wo = mmu
        .resolve_wasm_tlb_page(RAM, 0x102, true)
        .expect("paged wo");
    assert!(!wo.readable && wo.writable);

    // Overflow VPN must never wrap to 0x100.
    let wrapped_vpn = ((u64::MAX >> PAGE_SHIFT) + 1) | 0x100;
    assert!(mmu.resolve_wasm_tlb_page(RAM, wrapped_vpn, true).is_none());

    // Requiring an A/D-bit write causes resolve_wasm_tlb_page to return None without mutating RAM.
    pager.require_ad_write.store(true, Ordering::Relaxed);
    assert!(mmu.resolve_wasm_tlb_page(RAM, 0x100, true).is_none());
    assert_eq!(mmu.page_data_slice(RAM, 0x500).expect("pt")[0], 0x55);
    assert!(pager.ad_write_attempts.load(Ordering::Relaxed) >= 1);
}

#[test]
fn x87_fsin_fcos_updates_c2_alongside_fpu_status_word() {
    let isa = make_x86_64_isa();
    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    let mut fidelity = FidelityTracker::default();
    let mut handler = DefaultUserOpHandler;

    let x87_one = Value::from_u128(0x3fff_8000_0000_0000_0000u128, 10);
    let x87_big = Value::from_u128(0x403e_8000_0000_0000_0000u128, 10); // 2^63

    for (idx, name) in [(0u32, "fsin"), (1u32, "fcos")] {
        // Pre-populate unrelated status word bits (e.g. C3 = bit 14, IE = bit 0).
        let base_sw = (1u128 << 14) | 1u128;
        cpu.set_reg(&isa, "FPUStatusWord", base_sw).expect("sw");
        cpu.set_reg(&isa, "C2", 0).expect("c2");

        // Out-of-range |x| >= 2^63 sets both FPUStatusWord.C2 (bit 10) and standalone C2 = 1.
        let mut ctx = UserOpContext {
            cpu: &mut cpu,
            mmu: &mut mmu,
            isa: &isa,
            addr: ram(0x1000),
            next_addr: ram(0x1002),
            syscalls: None,
            nondet: None,
            fidelity: &mut fidelity,
            arg_varnodes: &[],
        };
        let out = handler
            .handle(UserOpId(idx), name, &[x87_big], Some(10), &mut ctx)
            .expect("big");
        assert!(matches!(out, UserOpOutcome::Continue(Some(_))));
        assert_eq!(
            cpu.get_reg(&isa, "FPUStatusWord").expect("sw"),
            base_sw | (1u128 << 10)
        );
        assert_eq!(cpu.get_reg(&isa, "C2").expect("c2"), 1);

        // In-range |x| < 2^63 clears both FPUStatusWord.C2 and standalone C2 = 0.
        let mut ctx = UserOpContext {
            cpu: &mut cpu,
            mmu: &mut mmu,
            isa: &isa,
            addr: ram(0x1002),
            next_addr: ram(0x1004),
            syscalls: None,
            nondet: None,
            fidelity: &mut fidelity,
            arg_varnodes: &[],
        };
        let out = handler
            .handle(UserOpId(idx), name, &[x87_one], Some(10), &mut ctx)
            .expect("one");
        assert!(matches!(out, UserOpOutcome::Continue(Some(_))));
        assert_eq!(cpu.get_reg(&isa, "FPUStatusWord").expect("sw"), base_sw);
        assert_eq!(cpu.get_reg(&isa, "C2").expect("c2"), 0);
    }
}

#[test]
fn alloc_wire_realloc_preserves_mte_tag_on_failure_and_updates_on_success() {
    let isa = make_x86_64_isa();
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
        heap_size: 0x1_0000,
        ..AllocWireConfig::default()
    })
    .expect("router");
    router.register_hook(0x1000, HookTarget::Alloc(AllocKind::Zalloc));
    router.register_hook(0x1010, HookTarget::Alloc(AllocKind::Realloc));
    router.register_hook(0x1020, HookTarget::Alloc(AllocKind::ReallocArray));

    MteLite::set_enabled(&mut mmu, true);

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
        assert!(router.try_dispatch(ram(pc), cpu, mmu, &isa)?);
        Ok(cpu.get_reg(&isa, "RAX").expect("rax") as u64)
    };

    let p1 = call(&mut router, &mut cpu, &mut mmu, 0x1000, 32, 0, 0).expect("zalloc");
    let tag1 = MteLite::ptr_tag(p1);
    let raw1 = MteLite::strip_tag(p1);
    assert!((1..=15).contains(&tag1));
    assert_eq!(MteLite::get_granule_tag(&mmu, ram(raw1)), tag1);
    assert_eq!(MteLite::get_granule_tag(&mmu, ram(raw1 + 16)), tag1);
    mmu.write_bytes(ram(p1), &[0xca, 0xfe, 0xba, 0xbe])
        .expect("write tagged");

    // Failing realloc (heap exhausted -> Err) must keep old block's MTE tags intact.
    let err = call(&mut router, &mut cpu, &mut mmu, 0x1010, p1, 0x10_0000, 0).expect_err("oom");
    assert!(matches!(err, EmuExit::HostTrap(_)));
    assert_eq!(router.allocator().allocation_size(raw1), Some(32));
    assert_eq!(MteLite::get_granule_tag(&mmu, ram(raw1)), tag1);
    assert_eq!(MteLite::get_granule_tag(&mmu, ram(raw1 + 16)), tag1);
    let mut check = [0u8; 4];
    mmu.read_bytes(ram(p1), &mut check)
        .expect("tagged read still valid");
    assert_eq!(check, [0xca, 0xfe, 0xba, 0xbe]);

    // Failing reallocarray (OOM -> Err) keeps old tags intact.
    let err2 = call(&mut router, &mut cpu, &mut mmu, 0x1020, p1, 0x1_0000, 16).expect_err("oom2");
    assert!(matches!(err2, EmuExit::HostTrap(_)));
    assert_eq!(MteLite::get_granule_tag(&mmu, ram(raw1)), tag1);

    // Overflowing reallocarray (returns Ok(0)) keeps old tags intact.
    let ovf = call(&mut router, &mut cpu, &mut mmu, 0x1020, p1, u64::MAX, 2).expect("ovf");
    assert_eq!(ovf, 0);
    assert_eq!(MteLite::get_granule_tag(&mmu, ram(raw1)), tag1);

    // Successful realloc clears old granules, tags new granules, and preserves payload.
    let p2 = call(&mut router, &mut cpu, &mut mmu, 0x1010, p1, 64, 0).expect("grow");
    let tag2 = MteLite::ptr_tag(p2);
    let raw2 = MteLite::strip_tag(p2);
    assert!((1..=15).contains(&tag2));
    assert_ne!(raw2, raw1);
    assert_eq!(MteLite::get_granule_tag(&mmu, ram(raw1)), 0);
    assert_eq!(MteLite::get_granule_tag(&mmu, ram(raw1 + 16)), 0);
    for off in (0..64u64).step_by(16) {
        assert_eq!(MteLite::get_granule_tag(&mmu, ram(raw2 + off)), tag2);
    }
    let mut check2 = [0u8; 4];
    mmu.read_bytes(ram(p2), &mut check2).expect("read p2");
    assert_eq!(check2, [0xca, 0xfe, 0xba, 0xbe]);

    // realloc(ptr, 0) frees the allocation and clears its granule tags.
    let freed = call(&mut router, &mut cpu, &mut mmu, 0x1010, p2, 0, 0).expect("free");
    assert_eq!(freed, 0);
    assert!(!router.allocator().is_live(raw2));
    for off in (0..64u64).step_by(16) {
        assert_eq!(MteLite::get_granule_tag(&mmu, ram(raw2 + off)), 0);
    }

    // realloc(NULL, 32) allocates and tags a fresh block.
    let p3 = call(&mut router, &mut cpu, &mut mmu, 0x1010, 0, 32, 0).expect("malloc via realloc");
    let tag3 = MteLite::ptr_tag(p3);
    assert!((1..=15).contains(&tag3));
    assert_eq!(
        MteLite::get_granule_tag(&mmu, ram(MteLite::strip_tag(p3))),
        tag3
    );
}

#[test]
fn cow_page_pool_preserves_snapshot_clone_and_zero_isolation() {
    let mut mmu = SoftMmu::new();
    let base = 0x1000_0000u64;
    let pages = 300usize; // exceeds MAX_PAGE_POOL (256)
    mmu.map_range(ram(base), (pages * PAGE_SIZE) as u64, PagePerm::RW)
        .expect("map");
    let snap = mmu.snapshot();

    // Populate the pool across dirty_restore(true).
    mmu.begin_dirty_log();
    for p in 0..pages {
        mmu.write_bytes(ram(base + (p * PAGE_SIZE) as u64), &[0xaa; 16])
            .expect("write aa");
    }
    assert_eq!(mmu.restore_dirty(true), pages);
    for p in 0..pages {
        let mut b = [0u8; 16];
        mmu.read_bytes(ram(base + (p * PAGE_SIZE) as u64), &mut b)
            .expect("read 0");
        assert_eq!(b, [0u8; 16]);
    }

    // Clone must not share recycled pool pages; writes must stay isolated.
    let mut cloned = mmu.clone();
    for p in 0..pages {
        mmu.write_bytes(ram(base + (p * PAGE_SIZE) as u64), &[0xbb; 16])
            .expect("write bb");
        cloned
            .write_bytes(ram(base + (p * PAGE_SIZE) as u64), &[0xcc; 16])
            .expect("write cc");
    }
    for p in 0..pages {
        let mut orig_b = [0u8; 16];
        let mut clone_b = [0u8; 16];
        mmu.read_bytes(ram(base + (p * PAGE_SIZE) as u64), &mut orig_b)
            .expect("read orig");
        cloned
            .read_bytes(ram(base + (p * PAGE_SIZE) as u64), &mut clone_b)
            .expect("read clone");
        assert_eq!(orig_b, [0xbb; 16]);
        assert_eq!(clone_b, [0xcc; 16]);
    }
    mmu.restore(&snap);
    let mut snap_b = [0u8; 16];
    mmu.read_bytes(ram(base), &mut snap_b).expect("snap");
    assert_eq!(snap_b, [0u8; 16]);

    // Newly materialized unmapped page must not inherit stale bytes from the recycle pool.
    mmu.begin_dirty_log();
    mmu.write_bytes(ram(base), &[0xdd; 64]).expect("dirty dd");
    assert_eq!(mmu.restore_dirty(true), 1);
    let scratch = 0x2000_0000u64;
    mmu.write_bytes_raw(ram(scratch), &[0x12], true)
        .expect("fresh page");
    let raw_data = mmu
        .page_data_slice(RAM, scratch >> PAGE_SHIFT)
        .expect("slice");
    assert_eq!(raw_data[0], 0x12);
    assert!(raw_data[1..].iter().all(|&b| b == 0));
}

#[test]
fn real_x86_64_fsin_fnstsw_syncs_c2() {
    let Some(dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let path = PathBuf::from(dir);
    if !path.is_dir() {
        return;
    }
    let mut reg = LanguageRegistry::new();
    if reg.scan_processors_dir(&path).expect("scan") == 0 {
        return;
    }
    let isa = Arc::new(
        reg.load_language("x86:LE:64:default", Some("gcc"))
            .expect("load x86_64"),
    );
    let sp = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(isa);
    emu.mmu_mut()
        .map_range(Address::new(sp, 0x1_0000), 0x1000, PagePerm::RWX)
        .expect("map");
    // 0x10000: fsin (d9 fe); fnstsw ax (df e0)
    emu.mmu_mut()
        .write_bytes_raw(Address::new(sp, 0x1_0000), &[0xd9, 0xfe, 0xdf, 0xe0], true)
        .expect("code");

    // 1. Out-of-range ST0 = 2^63 -> C2 = 1 and AX bit 10 = 1.
    emu.set_reg("C2", 0).expect("clear c2");
    emu.set_reg("ST0", 0x403e_8000_0000_0000_0000u128)
        .expect("st0 big");
    emu.set_pc(Address::new(sp, 0x1_0000));
    assert_eq!(emu.run(2), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("C2").expect("c2"), 1);
    assert_ne!(emu.get_reg("AX").expect("ax") & (1u128 << 10), 0);

    // 2. In-range ST0 = 1.0 -> C2 = 0 and AX bit 10 = 0.
    emu.set_reg("ST0", 0x3fff_8000_0000_0000_0000u128)
        .expect("st0 one");
    emu.set_pc(Address::new(sp, 0x1_0000));
    assert_eq!(emu.run(2), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("C2").expect("c2"), 0);
    assert_eq!(emu.get_reg("AX").expect("ax") & (1u128 << 10), 0);
}
