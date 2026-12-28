//! Offline integration tests for Gondeli v2-Apex `gndli-emu` features:
//! - `P0-5`: Per-mode `SoftMmu` (`NB_MMU_MODES = 16`), `AlignedVpn`, `MemSnapshot`, `Emulator::mmu_mode`
//! - `P1-1`: Safe `AtomicShadowPlane`, `ShadowLabelDag`, `ShadowState`, Kleene cancellation, `Send + Sync`
//! - `P1-3`: `DropInAllocator` (`Native`, `Redzone`, `GuardPage`, `GuardPageUnderflow`), fast `mem*`/`str*`, `AllocScanner`
//! - `P1-9`: Go/C++ usermode syscalls (`PROT_NONE`, `sched_getaffinity`, signals, `epoll`/`pipe2`, `ARM32` `AT_HWCAP`, cooperative `clone`/`futex`)

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gndli_core::{
    Address, AddressSpaceId, AddressSpaceKind, AlignedVpn, ArchId, Endianness, MmuMode,
    NB_MMU_MODES, ShadowTagMode, Varnode,
};
use gndli_emu::{
    AT_HWCAP, AT_NULL, AllocFamily, AllocKind, AllocOverrideTable, AllocScanner, AtomicShadowPlane,
    BITEXACT_PAGE_BYTES, CpuState, DropInAllocator, DropInAllocatorConfig, DropInAllocatorMode,
    EmuError, EmuExit, Emulator, EmulatorConfig, LABEL_PAGE_WORDS, LinuxUserEnv, MemFaultKind,
    PAGE_SIZE, POISON_FREED, POISON_REDZONE, POISON_UNINIT, PagePerm, PhysReadCallback,
    PhysWriteCallback, SanitizerKind, ShadowLabelDag, ShadowPageSnapshot, ShadowPlaneSnapshot,
    ShadowState, SoftMmu, SyscallHandler, SyscallKind, VaAccess, VaTranslation, VaTranslator,
    classify_symbol, guest_memcmp, guest_memcpy, guest_memmove, guest_memset, guest_strcmp,
    guest_strcpy, guest_strlen, parse_alloc_fn_spec,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

fn vn(space: AddressSpaceId, offset: u64, size: u32) -> Varnode {
    Varnode {
        space,
        offset,
        size,
    }
}

fn pcode(op: PcodeOp, output: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op,
        output,
        inputs,
        target_space: None,
        user_op: None,
    }
}

fn mock_isa(arch: ArchId) -> IsaInfo {
    let addr_bytes: u8 = if matches!(arch, ArchId::Arm | ArchId::Thumb) {
        4
    } else {
        8
    };
    let defs = vec![
        RegisterDef {
            name: "RAX".into(),
            offset: 0,
            size: 8,
        },
        RegisterDef {
            name: "RDI".into(),
            offset: 8,
            size: 8,
        },
        RegisterDef {
            name: "RSI".into(),
            offset: 16,
            size: 8,
        },
        RegisterDef {
            name: "RDX".into(),
            offset: 24,
            size: 8,
        },
        RegisterDef {
            name: "R10".into(),
            offset: 32,
            size: 8,
        },
        RegisterDef {
            name: "R8".into(),
            offset: 40,
            size: 8,
        },
        RegisterDef {
            name: "R9".into(),
            offset: 48,
            size: 8,
        },
        RegisterDef {
            name: "RSP".into(),
            offset: 56,
            size: 8,
        },
        RegisterDef {
            name: "PC".into(),
            offset: 64,
            size: 8,
        },
        RegisterDef {
            name: "FS_OFFSET".into(),
            offset: 72,
            size: 8,
        },
        RegisterDef {
            name: "r13".into(),
            offset: 56,
            size: 4,
        },
        RegisterDef {
            name: "r7".into(),
            offset: 0,
            size: 4,
        },
        RegisterDef {
            name: "r0".into(),
            offset: 8,
            size: 4,
        },
        RegisterDef {
            name: "r1".into(),
            offset: 16,
            size: 4,
        },
        RegisterDef {
            name: "r2".into(),
            offset: 24,
            size: 4,
        },
        RegisterDef {
            name: "r3".into(),
            offset: 32,
            size: 4,
        },
        RegisterDef {
            name: "r4".into(),
            offset: 40,
            size: 4,
        },
        RegisterDef {
            name: "r5".into(),
            offset: 48,
            size: 4,
        },
    ];
    IsaInfo {
        language_id: format!("mock:{arch}"),
        arch,
        endian: Endianness::Little,
        addr_bits: u32::from(addr_bytes) * 8,
        spaces: vec![
            SpaceDef {
                id: RAM,
                name: "ram".into(),
                kind: AddressSpaceKind::Ram,
                addr_bytes,
                wordsize: 1,
                is_default: true,
                big_endian: false,
            },
            SpaceDef {
                id: CONST,
                name: "const".into(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: REG,
                name: "register".into(),
                kind: AddressSpaceKind::Register,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: UNIQUE,
                name: "unique".into(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
        ],
        default_space: RAM,
        const_space: CONST,
        register_space: REG,
        unique_space: UNIQUE,
        registers: RegisterMap::new(REG, defs),
        context_fields: Vec::new(),
        user_ops: Vec::new(),
        program_counter: Some("PC".into()),
        stack_pointer: Some("RSP".into()),
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        max_inst_len: 4,
        unique_base: 0,
        unique_mask: 0,
    }
}

struct DummyDecoder(IsaInfo);

impl Decoder for DummyDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.0
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0u8; 32]
    }

    fn decode(
        &self,
        addr: Address,
        _bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        Ok(DecodedInst {
            addr,
            len: 1,
            delay_slot_bytes: 0,
            mnemonic: "NOP".into(),
            operands_text: String::new(),
            ops: Vec::new(),
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

struct ModePager {
    user_pa: Mutex<u64>,
    kernel_pa: Mutex<u64>,
    walks: AtomicUsize,
}

impl VaTranslator for ModePager {
    fn is_enabled(&self) -> bool {
        true
    }

    fn translate(
        &self,
        _space: AddressSpaceId,
        _vaddr: u64,
        _access: VaAccess,
        _phys_read: PhysReadCallback<'_>,
        _phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        Err(MemFaultKind::Unmapped)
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
        self.walks.fetch_add(1, Ordering::Relaxed);
        if (vaddr & !0xfff) != 0x1000 {
            return Err(MemFaultKind::Unmapped);
        }
        let base = if mode == MmuMode::KERNEL {
            *self.kernel_pa.lock().expect("lock")
        } else if mode == MmuMode::USER {
            *self.user_pa.lock().expect("lock")
        } else {
            return Err(MemFaultKind::Unmapped);
        };
        Ok(VaTranslation {
            paddr: base | (vaddr & 0xfff),
            page_size: 4096,
            writable: true,
            executable: true,
        })
    }
}

#[test]
fn softmmu_per_mode_tlb_isolation_and_shootdown() {
    assert_eq!(NB_MMU_MODES, 16);
    let mut mmu = SoftMmu::new();
    mmu.map_range(
        Address::new(RAM, 0x10_000),
        0x3000,
        PagePerm::RWX | PagePerm::INIT,
    )
    .expect("map");
    mmu.write_phys_raw(Address::new(RAM, 0x10_000), &[0x11, 0x22])
        .expect("write user");
    mmu.write_phys_raw(Address::new(RAM, 0x11_000), &[0xaa, 0xbb])
        .expect("write kernel");
    mmu.write_phys_raw(Address::new(RAM, 0x12_000), &[0x77, 0x88])
        .expect("write alt");

    let pager = Arc::new(ModePager {
        user_pa: Mutex::new(0x10_000),
        kernel_pa: Mutex::new(0x11_000),
        walks: AtomicUsize::new(0),
    });
    mmu.set_translator(Some(pager.clone()));
    let vpn = AlignedVpn::new(0x1000).expect("aligned");
    let mut buf = [0u8; 2];

    // Read VA 0x1000 in USER mode.
    mmu.set_mmu_mode(MmuMode::USER);
    mmu.read_bytes(Address::new(RAM, 0x1000), &mut buf)
        .expect("user read");
    assert_eq!(buf, [0x11, 0x22]);
    assert!(mmu.has_read_tlb_entry(RAM, vpn, MmuMode::USER));

    // Switch to KERNEL mode: bumps tlb_epoch, must NOT hit USER's TLB entry, and must NOT flush USER's entry!
    let ep_before = mmu.tlb_epoch();
    mmu.set_mmu_mode(MmuMode::KERNEL);
    assert!(mmu.tlb_epoch() > ep_before);
    assert!(mmu.has_read_tlb_entry(RAM, vpn, MmuMode::USER));
    mmu.read_bytes(Address::new(RAM, 0x1000), &mut buf)
        .expect("kernel read");
    assert_eq!(buf, [0xaa, 0xbb]);
    assert!(mmu.has_read_tlb_entry(RAM, vpn, MmuMode::KERNEL));

    // Switch back to USER: hits cached TLB without an extra page-table walk!
    let walks_before = pager.walks.load(Ordering::Relaxed);
    mmu.set_mmu_mode(MmuMode::USER);
    mmu.read_bytes(Address::new(RAM, 0x1000), &mut buf)
        .expect("user cached");
    assert_eq!(buf, [0x11, 0x22]);
    assert_eq!(pager.walks.load(Ordering::Relaxed), walks_before);

    // Remap USER to 0x12_000 and shoot down only USER mode; KERNEL stays cached.
    *pager.user_pa.lock().expect("lock") = 0x12_000;
    mmu.invalidate_vpn_in_mode(MmuMode::USER, vpn);
    assert!(!mmu.has_read_tlb_entry(RAM, vpn, MmuMode::USER));
    assert!(mmu.has_read_tlb_entry(RAM, vpn, MmuMode::KERNEL));
    mmu.read_bytes(Address::new(RAM, 0x1000), &mut buf)
        .expect("user remapped");
    assert_eq!(buf, [0x77, 0x88]);

    // Global `invalidate_vpn` clears both modes.
    mmu.invalidate_vpn(vpn);
    assert!(!mmu.has_read_tlb_entry(RAM, vpn, MmuMode::USER));
    assert!(!mmu.has_read_tlb_entry(RAM, vpn, MmuMode::KERNEL));

    // Snapshot preserves `mmu_mode`.
    mmu.set_mmu_mode(MmuMode::HYP);
    let snap = mmu.snapshot();
    mmu.set_mmu_mode(MmuMode::ROOT);
    assert_eq!(mmu.current_mmu_mode(), MmuMode::ROOT);
    mmu.restore(&snap);
    assert_eq!(mmu.current_mmu_mode(), MmuMode::HYP);
}

#[test]
fn emulator_mmu_mode_and_shadow_accessors() {
    let dec = Arc::new(DummyDecoder(mock_isa(ArchId::X86_64)));
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    assert_eq!(emu.mmu_mode(), MmuMode::USER);
    assert_eq!(emu.shadow_mode(), ShadowTagMode::Off);
    assert_eq!(emu.reg_shadow_nonzero_mask(), 0);

    emu.set_mmu_mode(MmuMode::KERNEL);
    emu.set_shadow_mode(ShadowTagMode::LabelU32);
    let lbl = emu.shadow_mut().dag.alloc_leaf(1).expect("leaf");
    emu.shadow_mut().set_reg_range(8, 8, lbl);
    assert_eq!(emu.reg_shadow_nonzero_mask(), 1 << 1);

    let snap = emu.snapshot();
    emu.set_mmu_mode(MmuMode::USER);
    emu.shadow_mut().set_reg_range(8, 8, 0);
    assert_eq!(emu.reg_shadow_nonzero_mask(), 0);

    emu.restore(&snap);
    assert_eq!(emu.mmu_mode(), MmuMode::KERNEL);
    assert_eq!(emu.shadow_mode(), ShadowTagMode::LabelU32);
    assert_eq!(emu.reg_shadow_nonzero_mask(), 1 << 1);
}

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn shadow_plane_modes_dag_kleene_and_multithread() {
    assert_send_sync::<AtomicShadowPlane>();
    assert_send_sync::<ShadowState>();

    // Off mode: 0 allocs.
    let mut off = ShadowState::new(ShadowTagMode::Off);
    off.set_mem_range(0x1000, 64, 7);
    off.set_reg_range(0, 16, 7);
    assert_eq!(off.plane.allocated_pages(), 0);
    assert_eq!(off.plane.allocated_chunks(), 0);
    assert_eq!(off.plane.allocated_bytes(), 0);
    assert!(off.reg_shadow.is_empty());
    assert_eq!(off.reg_shadow_nonzero_mask(), 0);

    // BitExact: 1 bit per byte, 512 B/page, zero store does not allocate.
    let plane = AtomicShadowPlane::new(ShadowTagMode::BitExact);
    plane.store(0x2000, 0);
    assert_eq!(plane.allocated_pages(), 0);
    plane.store(0x2000, 42);
    plane.store(0x2007, 1);
    assert_eq!(plane.allocated_pages(), 1);
    assert_eq!(plane.allocated_bytes(), 512);
    assert_eq!(plane.load(0x2000), 1);
    assert_eq!(plane.load(0x2001), 0);
    assert_eq!(plane.load(0x2007), 1);
    plane.store(0x2000, 0);
    assert_eq!(plane.load(0x2000), 0);
    assert_eq!(plane.load(0x2007), 1);

    // LabelU32 DAG dedup & cap.
    let mut dag = ShadowLabelDag::with_capacity_limit(4);
    let a = dag.alloc_leaf(1).expect("a");
    let b = dag.alloc_leaf(2).expect("b");
    let ab = dag.union(a, b).expect("ab");
    assert_eq!(dag.union(b, a).expect("ba"), ab);
    assert!(dag.contains(ab, a) && dag.contains(ab, b));
    let c = dag.alloc_leaf(3).expect("c");
    assert!(dag.is_full());
    assert!(dag.union(ab, c).is_err());

    // Kleene cancellation & overflow bucket 63 + snapshot/restore.
    let isa = mock_isa(ArchId::X86_64);
    let mut st = ShadowState::new(ShadowTagMode::LabelU32);
    let l1 = st.dag.alloc_leaf(10).expect("l1");
    let l2 = st.dag.alloc_leaf(20).expect("l2");
    let rx = vn(REG, 0, 8);
    let ry = vn(REG, 8, 8);
    let rz = vn(REG, 16, 8);
    st.set_reg_range(0, 8, l1);
    st.set_reg_range(8, 8, l2);
    st.set_reg_byte(600, l1);
    assert_eq!(st.reg_shadow_nonzero_mask(), 0b11 | (1u64 << 63));
    st.propagate_op(&isa, &pcode(PcodeOp::IntXor, Some(rz), vec![rx, ry]), None);
    let merged = st.get_reg_byte(16);
    assert!(st.dag.contains(merged, l1) && st.dag.contains(merged, l2));
    // `rz = rz ^ rz` clears shadow tag.
    st.propagate_op(&isa, &pcode(PcodeOp::IntXor, Some(rz), vec![rz, rz]), None);
    assert_eq!(st.get_reg_range(16, 8), 0);
    assert_eq!(st.reg_shadow_nonzero_mask() & (1 << 2), 0);
    // `rx = rx & 0` clears shadow tag.
    st.propagate_op(
        &isa,
        &pcode(PcodeOp::IntAnd, Some(rx), vec![rx, vn(CONST, 0, 8)]),
        None,
    );
    assert_eq!(st.get_reg_range(0, 8), 0);
    st.set_mem_range(0x4000, 2, l2);
    let snap = st.snapshot();
    st.set_mem_range(0x4000, 2, 0);
    st.set_reg_byte(600, 0);
    st.restore(&snap);
    assert_eq!(st.plane.load(0x4000), l2);
    assert_eq!(st.get_reg_byte(600), l1);

    // 4-thread concurrent adjacent-bit writes.
    let shared = Arc::new(AtomicShadowPlane::new(ShadowTagMode::BitExact));
    std::thread::scope(|s| {
        for tid in 0..4u64 {
            let p = Arc::clone(&shared);
            s.spawn(move || {
                for i in 0..256u64 {
                    p.store(0x1000 + i * 4 + tid, 1);
                }
            });
        }
    });
    for i in 0..1024u64 {
        assert_eq!(shared.load(0x1000 + i), 1);
    }
    assert_eq!(shared.allocated_pages(), 1);
}

#[test]
fn dropin_allocator_modes_poison_quarantine_and_fast_mem() {
    let pc = Address::new(RAM, 0x100);
    let mut mmu = SoftMmu::new();

    // GuardPage traps on exact `+0` OOB write (both aligned and unaligned sizes).
    let mut gp = DropInAllocator::new(RAM, 0x10_0000, 0x10_0000, DropInAllocatorMode::GuardPage);
    for sz in [13u64, 16, 4096] {
        let p = gp.malloc(&mut mmu, sz).expect("gp malloc");
        mmu.write_bytes(Address::new(RAM, p + sz - 1), &[0x42])
            .expect("last in-bounds byte");
        let oob = Address::new(RAM, p + sz);
        assert!(
            mmu.write_bytes(oob, &[0x99]).is_err(),
            "size {sz} +0 OOB must trap"
        );
        assert!(matches!(
            gp.classify_fault(oob),
            Some((SanitizerKind::AsanOutOfBounds, _))
        ));
    }

    // GuardPageUnderflow traps on `-1` underflow.
    let mut gpu = DropInAllocator::new(
        RAM,
        0x30_0000,
        0x10_0000,
        DropInAllocatorMode::GuardPageUnderflow,
    );
    let p = gpu.malloc(&mut mmu, 32).expect("gpu malloc");
    assert_eq!(p % (PAGE_SIZE as u64), 0);
    assert!(mmu.write_bytes(Address::new(RAM, p - 1), &[1]).is_err());
    mmu.write_bytes(Address::new(RAM, p), &[1])
        .expect("first byte ok");

    // Redzone: poison bytes, FIFO quarantine eviction, coalescing freelist, double-free.
    let cfg = DropInAllocatorConfig {
        mode: DropInAllocatorMode::Redzone,
        redzone: 16,
        quarantine_limit: 2,
        quarantine_bytes_limit: 1024 * 1024,
        poison: true,
    };
    let mut rz = DropInAllocator::with_config(RAM, 0x50_0000, 0x1_0000, cfg);
    let initial_free = rz.free_bytes();
    let a = rz.malloc(&mut mmu, 24).expect("a");
    let b = rz.calloc(&mut mmu, 4, 8).expect("b");
    let mut byte = [0u8; 1];
    mmu.read_bytes(Address::new(RAM, a), &mut byte)
        .expect("read uninit");
    assert_eq!(byte[0], POISON_UNINIT);
    mmu.read_phys_raw(Address::new(RAM, a - 1), &mut byte)
        .expect("raw redzone");
    assert_eq!(byte[0], POISON_REDZONE);
    assert!(mmu.write_bytes(Address::new(RAM, a + 24), &[0]).is_err());
    mmu.read_bytes(Address::new(RAM, b), &mut byte)
        .expect("read calloc");
    assert_eq!(byte[0], 0);

    rz.free(&mut mmu, a, pc).expect("free a");
    mmu.read_phys_raw(Address::new(RAM, a), &mut byte)
        .expect("raw freed");
    assert_eq!(byte[0], POISON_FREED);
    assert!(mmu.read_bytes(Address::new(RAM, a), &mut byte).is_err());
    assert!(matches!(
        rz.free(&mut mmu, a, pc),
        Err(EmuExit::SanitizerTrap {
            kind: SanitizerKind::AsanDoubleFree,
            ..
        })
    ));
    let c = rz.malloc(&mut mmu, 24).expect("c");
    rz.free(&mut mmu, b, pc).expect("free b");
    assert_eq!(rz.quarantine_count(), 2);
    rz.free(&mut mmu, c, pc).expect("free c");
    assert_eq!(rz.quarantine_count(), 2); // oldest `a` evicted
    assert_eq!(rz.flush_quarantine(), 2);
    assert_eq!(rz.free_block_count(), 1); // coalesced back into a single block
    assert_eq!(rz.free_bytes(), initial_free);

    // Fast mem*/str* helpers (including overlapping memmove and redzone-adjacent strlen).
    let buf = rz.malloc(&mut mmu, 64).expect("buf");
    guest_memset(&mut mmu, RAM, buf, b'A', 10).expect("memset");
    mmu.write_bytes(Address::new(RAM, buf + 10), b"\0")
        .expect("nul");
    assert_eq!(guest_strlen(&mut mmu, RAM, buf).expect("strlen"), 10);
    guest_memmove(&mut mmu, RAM, buf + 2, buf, 5).expect("memmove overlap");
    let dst = rz.malloc(&mut mmu, 64).expect("dst");
    guest_memcpy(&mut mmu, RAM, dst, buf, 11).expect("memcpy");
    assert_eq!(
        guest_memcmp(&mut mmu, RAM, dst, buf, 11).expect("memcmp"),
        0
    );
    mmu.write_bytes(Address::new(RAM, buf), b"hello\0")
        .expect("str");
    guest_strcpy(&mut mmu, RAM, dst, buf).expect("strcpy");
    assert_eq!(guest_strcmp(&mut mmu, RAM, dst, buf).expect("strcmp"), 0);
}

#[test]
fn alloc_detect_tier1_and_overrides() {
    assert_eq!(
        classify_symbol("malloc@@GLIBC_2.2.5"),
        Some((AllocFamily::Glibc, AllocKind::Malloc))
    );
    assert_eq!(
        classify_symbol("je_calloc"),
        Some((AllocFamily::Jemalloc, AllocKind::Calloc))
    );
    assert_eq!(
        classify_symbol("mi_free"),
        Some((AllocFamily::Mimalloc, AllocKind::Free))
    );
    assert_eq!(
        classify_symbol("scudo_malloc"),
        Some((AllocFamily::Scudo, AllocKind::Malloc))
    );
    assert_eq!(
        classify_symbol("TCMallocInternalNew"),
        Some((AllocFamily::Tcmalloc, AllocKind::New))
    );
    assert_eq!(
        classify_symbol("_Znwm"),
        Some((AllocFamily::Glibc, AllocKind::New))
    );
    assert_eq!(
        classify_symbol("_ZdlPv"),
        Some((AllocFamily::Glibc, AllocKind::Delete))
    );
    assert_eq!(
        classify_symbol("__kmalloc"),
        Some((AllocFamily::Custom, AllocKind::Kmalloc))
    );
    assert_eq!(
        classify_symbol("kfree"),
        Some((AllocFamily::Custom, AllocKind::Kfree))
    );
    assert_eq!(
        classify_symbol("vmalloc"),
        Some((AllocFamily::Custom, AllocKind::Vmalloc))
    );

    let mut table = AllocOverrideTable::new();
    let parsed = parse_alloc_fn_spec("my_alloc=malloc:custom").expect("spec");
    assert_eq!(parsed.kind, AllocKind::Malloc);
    table.insert(parsed);
    table
        .parse_and_insert("0x401234=free:custom")
        .expect("addr spec");
    assert!(parse_alloc_fn_spec("bad_spec").is_err());

    let scanner = AllocScanner::with_overrides(table);
    let syms = [
        ("__libc_malloc_impl", Address::new(RAM, 0x1000)),
        ("malloc", Address::new(RAM, 0x1100)),
        ("my_alloc", Address::new(RAM, 0x1200)),
    ];
    let hits = scanner.scan(RAM, syms);
    // musl marker upgrades plain `malloc` to `AllocFamily::Musl`.
    assert!(
        hits.iter()
            .any(|h| h.name == "malloc" && h.family == AllocFamily::Musl)
    );
    assert!(hits.iter().any(|h| h.name == "my_alloc" && h.is_override));
    assert!(
        hits.iter()
            .any(|h| h.addr.offset == 0x401234 && h.kind == AllocKind::Free && h.is_override)
    );
}

#[test]
fn linux_user_go_syscalls_and_arm32_hwcap() {
    // ARM32 AT_HWCAP includes VFP (1<<6) | VFPv3 (1<<13).
    let arm_isa = mock_isa(ArchId::Arm);
    let mut arm_cpu = CpuState::new(&arm_isa);
    let mut arm_mmu = SoftMmu::new();
    arm_mmu
        .map_range(
            Address::new(RAM, 0x7ffe_0000),
            0x2_0000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("arm stack");
    let mut arm_env = LinuxUserEnv::new();
    let sp = arm_env
        .setup_initial_stack(
            &mut arm_cpu,
            &mut arm_mmu,
            &arm_isa,
            0x7fff_f000,
            &["p"],
            &[],
            &[],
        )
        .expect("stack");
    // Skip argc(1), argv[0], NULL, NULL -> auxv pairs.
    let mut cur = sp + 16;
    let mut hwcap = None;
    loop {
        let k = arm_mmu
            .read_int(Address::new(RAM, cur), 4, Endianness::Little)
            .expect("k") as u64;
        let v = arm_mmu
            .read_int(Address::new(RAM, cur + 4), 4, Endianness::Little)
            .expect("v") as u64;
        if k == AT_NULL {
            break;
        }
        if k == AT_HWCAP {
            hwcap = Some(v);
        }
        cur += 8;
    }
    assert_eq!(hwcap.expect("AT_HWCAP") & (1 << 13), 1 << 13);

    // x86_64 lazy PROT_NONE reservation (512 MiB) + mprotect commit + sched_getaffinity + epoll/pipe2.
    let isa = mock_isa(ArchId::X86_64);
    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    mmu.map_range(
        Address::new(RAM, 0x10_0000),
        0x4000,
        PagePerm::RW | PagePerm::INIT,
    )
    .expect("scratch");
    let mut env = LinuxUserEnv::new();
    let call = |env: &mut LinuxUserEnv,
                cpu: &mut CpuState,
                mmu: &mut SoftMmu,
                num: u64,
                args: [u64; 6]|
     -> i64 {
        cpu.set_reg(&isa, "RAX", u128::from(num)).expect("rax");
        cpu.set_reg(&isa, "RDI", u128::from(args[0])).expect("rdi");
        cpu.set_reg(&isa, "RSI", u128::from(args[1])).expect("rsi");
        cpu.set_reg(&isa, "RDX", u128::from(args[2])).expect("rdx");
        cpu.set_reg(&isa, "R10", u128::from(args[3])).expect("r10");
        cpu.set_reg(&isa, "R8", u128::from(args[4])).expect("r8");
        cpu.set_reg(&isa, "R9", u128::from(args[5])).expect("r9");
        assert_eq!(
            env.handle_syscall(
                cpu,
                mmu,
                &isa,
                Address::new(RAM, 0x1000),
                SyscallKind::Syscall,
                None,
            )
            .expect("syscall"),
            None
        );
        cpu.get_reg(&isa, "RAX").expect("ret") as i64
    };

    // mmap(NULL, 512 MiB, PROT_NONE, MAP_PRIVATE|MAP_ANON, -1, 0) -> 0 pages materialized!
    let pages_before = mmu.mapped_page_count();
    let base = call(
        &mut env,
        &mut cpu,
        &mut mmu,
        9,
        [0, 512 * 1024 * 1024, 0, 0x22, u64::MAX, 0],
    );
    assert!(base > 0x1_0000_0000);
    assert_eq!(mmu.mapped_page_count(), pages_before);
    // mprotect commits 1 page inside the reservation.
    assert_eq!(
        call(
            &mut env,
            &mut cpu,
            &mut mmu,
            10,
            [base as u64 + 0x2000, 4096, 3, 0, 0, 0]
        ),
        0
    );
    mmu.write_bytes(Address::new(RAM, base as u64 + 0x2000), &[0x5a])
        .expect("committed page writable");
    // munmap drops the whole 512 MiB reservation cleanly.
    assert_eq!(
        call(
            &mut env,
            &mut cpu,
            &mut mmu,
            11,
            [base as u64, 512 * 1024 * 1024, 0, 0, 0, 0]
        ),
        0
    );

    // sched_getaffinity -> returns 8 and sets bit 0 (1 CPU).
    assert_eq!(
        call(
            &mut env,
            &mut cpu,
            &mut mmu,
            204,
            [0, 64, 0x10_0000, 0, 0, 0]
        ),
        8
    );
    let mut b = [0u8; 1];
    mmu.read_bytes(Address::new(RAM, 0x10_0000), &mut b)
        .expect("mask");
    assert_eq!(b[0], 1);

    // epoll_create1 + pipe2 + close.
    let epfd = call(&mut env, &mut cpu, &mut mmu, 291, [0, 0, 0, 0, 0, 0]);
    assert!(epfd >= 3);
    assert_eq!(
        call(
            &mut env,
            &mut cpu,
            &mut mmu,
            293,
            [0x10_0010, 0, 0, 0, 0, 0]
        ),
        0
    );
    let rfd = mmu
        .read_int(Address::new(RAM, 0x10_0010), 4, Endianness::Little)
        .expect("rfd") as i32;
    let wfd = mmu
        .read_int(Address::new(RAM, 0x10_0014), 4, Endianness::Little)
        .expect("wfd") as i32;
    assert_eq!(wfd, rfd + 1);
    assert_eq!(
        call(
            &mut env,
            &mut cpu,
            &mut mmu,
            3,
            [epfd as u64, 0, 0, 0, 0, 0]
        ),
        0
    );

    // tgkill(1000, 1000, SIGURG=23) does not abort process.
    assert_eq!(
        call(&mut env, &mut cpu, &mut mmu, 234, [1000, 1000, 23, 0, 0, 0]),
        0
    );

    // clone(CLONE_VM|CLONE_THREAD) spawns cooperative thread and futex WAIT switches to it!
    let ctid = call(
        &mut env,
        &mut cpu,
        &mut mmu,
        56,
        [0x10100, 0x10_3000, 0, 0, 0, 0],
    );
    assert!(ctid > 1000);
    mmu.write_int(Address::new(RAM, 0x10_0020), 0, 4, Endianness::Little)
        .expect("futex word");
    let _switch = call(
        &mut env,
        &mut cpu,
        &mut mmu,
        202,
        [0x10_0020, 0, 0, 0, 0, 0],
    );
    // Now running the child thread (RAX == 0, RSP == 0x10_3000)!
    assert_eq!(cpu.get_reg(&isa, "RAX").expect("child rax"), 0);
    assert_eq!(cpu.get_reg(&isa, "RSP").expect("child rsp"), 0x10_3000);
    assert_eq!(call(&mut env, &mut cpu, &mut mmu, 186, [0; 6]), ctid);
    // Child writes 1 and wakes parent.
    mmu.write_int(Address::new(RAM, 0x10_0020), 1, 4, Endianness::Little)
        .expect("wake word");
    assert_eq!(
        call(
            &mut env,
            &mut cpu,
            &mut mmu,
            202,
            [0x10_0020, 1, 1, 0, 0, 0]
        ),
        1
    );
    // Child exits -> switches back to parent instead of terminating process!
    cpu.set_reg(&isa, "RAX", 60).expect("exit");
    cpu.set_reg(&isa, "RDI", 0).expect("code");
    let res = env
        .handle_syscall(
            &mut cpu,
            &mut mmu,
            &isa,
            Address::new(RAM, 0x2000),
            SyscallKind::Syscall,
            None,
        )
        .expect("child exit");
    assert_eq!(res, None);
    assert_eq!(call(&mut env, &mut cpu, &mut mmu, 186, [0; 6]), 1000);
}

struct FaultAfterMutDecoder(IsaInfo);

impl Decoder for FaultAfterMutDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.0
    }

    fn spec_digest(&self) -> [u8; 32] {
        [1u8; 32]
    }

    fn decode(
        &self,
        addr: Address,
        _bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let rdi = vn(REG, 8, 8);
        let rsp = vn(REG, 56, 8);
        let tmp = vn(UNIQUE, 0, 8);
        let mut store = pcode(
            PcodeOp::Store,
            None,
            vec![vn(CONST, 0, 4), vn(CONST, 0x2000, 8), rdi],
        );
        store.target_space = Some(RAM);
        let mut load = pcode(PcodeOp::Load, Some(rdi), vec![vn(CONST, 0, 4), rsp]);
        load.target_space = Some(RAM);
        Ok(DecodedInst {
            addr,
            len: 1,
            delay_slot_bytes: 0,
            mnemonic: "LEAVE".into(),
            operands_text: String::new(),
            ops: vec![
                pcode(PcodeOp::Copy, Some(tmp), vec![rdi]),
                pcode(PcodeOp::Copy, Some(rsp), vec![tmp]),
                store,
                load,
            ],
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

#[test]
fn audit_regressions_shadow_restore_rollback_realloc_and_snap_mode() {
    use std::collections::BTreeMap;

    // 1. AtomicShadowPlane::restore rejects mismatched variant, wrong length, and Off-with-pages atomically.
    let mut plane = AtomicShadowPlane::new(ShadowTagMode::LabelU32);
    plane.store(0x1000, 99);
    let mut bad_pages = BTreeMap::new();
    bad_pages.insert(
        0,
        ShadowPageSnapshot::Label(vec![0x1234_5678; LABEL_PAGE_WORDS]),
    );
    assert!(matches!(
        plane.restore(&ShadowPlaneSnapshot {
            mode: ShadowTagMode::BitExact,
            pages: bad_pages,
        }),
        Err(EmuError::Codec(_))
    ));
    let mut short_pages = BTreeMap::new();
    short_pages.insert(
        0,
        ShadowPageSnapshot::BitExact(vec![0u8; BITEXACT_PAGE_BYTES - 1]),
    );
    assert!(matches!(
        plane.restore(&ShadowPlaneSnapshot {
            mode: ShadowTagMode::BitExact,
            pages: short_pages,
        }),
        Err(EmuError::Codec(_))
    ));
    let mut off_pages = BTreeMap::new();
    off_pages.insert(
        0,
        ShadowPageSnapshot::BitExact(vec![0u8; BITEXACT_PAGE_BYTES]),
    );
    assert!(matches!(
        plane.restore(&ShadowPlaneSnapshot {
            mode: ShadowTagMode::Off,
            pages: off_pages,
        }),
        Err(EmuError::Codec(_))
    ));
    assert_eq!(plane.mode(), ShadowTagMode::LabelU32);
    assert_eq!(plane.load(0x1000), 99);

    // 2. Emulator fault rollback reverts reg/mem shadow tags, reg_shadow_nonzero_mask, and unique_shadow.
    let mut emu = Emulator::new(
        Arc::new(FaultAfterMutDecoder(mock_isa(ArchId::X86_64))),
        EmulatorConfig::default(),
    );
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x2000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code+ram");
    emu.set_pc(Address::new(RAM, 0x1000));
    emu.set_reg("RDI", 0x5000).expect("rdi");
    emu.set_reg("RSP", 0x1800).expect("rsp");
    emu.set_shadow_mode(ShadowTagMode::LabelU32);
    let lbl = emu.shadow_mut().dag.alloc_leaf(1).expect("leaf");
    emu.shadow_mut().set_reg_range(8, 8, lbl);
    let mask_before = emu.reg_shadow_nonzero_mask();
    assert_eq!(mask_before, 1 << 1);
    assert!(matches!(
        emu.step_insn(),
        EmuExit::MemFault {
            kind: MemFaultKind::Unmapped,
            ..
        }
    ));
    assert_eq!(emu.get_reg("RSP").expect("rsp"), 0x1800);
    assert_eq!(emu.shadow_mut().get_reg_range(56, 8), 0);
    assert_eq!(emu.shadow().plane.load(0x2000), 0);
    assert_eq!(emu.reg_shadow_nonzero_mask(), mask_before);
    // Confirm unique_shadow was cleared on rollback (reading UNIQUE(0) into RDX yields 0).
    let isa = mock_isa(ArchId::X86_64);
    emu.shadow_mut().propagate_op(
        &isa,
        &pcode(PcodeOp::Copy, Some(vn(REG, 24, 8)), vec![vn(UNIQUE, 0, 8)]),
        None,
    );
    assert_eq!(emu.shadow_mut().get_reg_range(24, 8), 0);

    // 3. ShadowState::restore recomputes reg_shadow_nonzero_mask accurately even if perturbed.
    let mut st = ShadowState::new(ShadowTagMode::LabelU32);
    let l1 = st.dag.alloc_leaf(7).expect("l1");
    st.set_reg_byte(16, l1);
    st.reg_shadow_nonzero_mask = 0;
    let snap = st.snapshot();
    st.set_reg_byte(16, 0);
    st.restore(&snap);
    assert_eq!(st.reg_shadow_nonzero_mask(), 1 << 2);

    // 4. DropInAllocator::realloc preserves per-byte PagePerm::INIT under MSan.
    let mut mmu = SoftMmu::new();
    mmu.set_check_uninit(true);
    let mut alloc = DropInAllocator::new(RAM, 0x20_0000, 0x10_0000, DropInAllocatorMode::Redzone);
    let p = alloc.malloc(&mut mmu, 16).expect("malloc");
    mmu.write_bytes(Address::new(RAM, p), &[1, 2, 3, 4])
        .expect("init first 4");
    let q = alloc
        .realloc(&mut mmu, p, 32, Address::new(RAM, 0x100))
        .expect("realloc");
    let mut out = [0u8; 4];
    mmu.read_bytes(Address::new(RAM, q), &mut out)
        .expect("initialized bytes stay readable");
    assert_eq!(out, [1, 2, 3, 4]);
    let mut uninit = [0u8; 1];
    assert!(matches!(
        mmu.read_bytes(Address::new(RAM, q + 4), &mut uninit),
        Err(gndli_emu::MemAccessFault::Fault {
            kind: MemFaultKind::Uninitialized,
            ..
        })
    ));

    // 5. On-disk snapshot file preserves mmu_mode and rejects invalid mmu_mode >= 16.
    let mut smmu = SoftMmu::new();
    smmu.set_mmu_mode(MmuMode::HYP);
    let msnap = smmu.snapshot();
    let path = std::env::temp_dir().join("gndli_emu_mmumode_snap.bin");
    SoftMmu::save_snapshot_file(&msnap, &path).expect("save");
    let loaded = SoftMmu::load_snapshot_file(&path).expect("load");
    let mut smmu2 = SoftMmu::new();
    smmu2.restore(&loaded);
    assert_eq!(smmu2.current_mmu_mode(), MmuMode::HYP);
    // Tampering mmu_mode byte to 16 (with recomputed BLAKE3 tag) is rejected.
    let mut raw = std::fs::read(&path).expect("read");
    let body_end = raw.len() - 32;
    raw[22] = 16; // check_uninit (20), strict_wx (21), mmu_mode (22)
    let new_tag = blake3::hash(&raw[..body_end]);
    raw[body_end..].copy_from_slice(new_tag.as_bytes());
    std::fs::write(&path, raw).expect("write bad mode");
    assert!(matches!(
        SoftMmu::load_snapshot_file(&path),
        Err(EmuError::Codec(_))
    ));
    let _rm = std::fs::remove_file(&path);
}
