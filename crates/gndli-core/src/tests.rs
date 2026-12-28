//! Comprehensive unit and property-style tests for `gndli-core`.

use std::sync::{Arc, Mutex};

use crate::*;

fn prov(note: &str) -> Provenance {
    Provenance::certain(ProvenanceKind::Loader, note)
}

fn ram_addr(offset: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, offset)
}

fn ram_range(start: u64, end: u64) -> AddrRange {
    AddrRange::new(DEFAULT_RAM_SPACE, start, end).expect("valid test range")
}

#[derive(Clone, Default)]
struct SharedMemoryWal {
    inner: Arc<Mutex<MemoryWal>>,
    fail_next_append: Arc<Mutex<bool>>,
}

impl SharedMemoryWal {
    fn snapshot_bytes(&self) -> Vec<u8> {
        self.inner.lock().expect("lock wal").raw_bytes().to_vec()
    }

    fn set_fail_next_append(&self, fail: bool) {
        *self.fail_next_append.lock().expect("lock fail flag") = fail;
    }
}

impl WalSink for SharedMemoryWal {
    fn append(&mut self, record: &WalRecord) -> Result<(), ProgramError> {
        let mut fail = self.fail_next_append.lock().expect("lock fail flag");
        if *fail {
            *fail = false;
            return Err(ProgramError::Io(std::io::Error::other(
                "injected WAL append failure",
            )));
        }
        drop(fail);
        self.inner.lock().expect("lock wal").append(record)
    }

    fn replay(&self) -> Result<Vec<WalRecord>, ProgramError> {
        self.inner.lock().expect("lock wal").replay()
    }
}

#[test]
fn smoke_metadata_and_error_bounds() {
    fn assert_send_sync_static<T: Send + Sync + 'static>() {}
    assert_send_sync_static::<ProgramError>();
    assert_send_sync_static::<ProgramDb>();
    assert_send_sync_static::<ProgramView>();

    assert_eq!(CRATE_NAME, "gndli-core");
    assert_eq!(LAYER, 0);
    assert!(!crate_version().is_empty());
    assert!(DIRECT_DEPS.is_empty());
}

#[test]
fn ids_ranges_varnodes_confidence_and_endian() {
    let err = AddrRange::new(DEFAULT_RAM_SPACE, 0x20, 0x10).expect_err("reversed range");
    assert!(matches!(err, ProgramError::InvalidRange { .. }));

    let ovf = AddrRange::from_len(DEFAULT_RAM_SPACE, u64::MAX - 4, 8).expect_err("overflow");
    assert!(matches!(ovf, ProgramError::AddressOverflow { .. }));

    let r1 = ram_range(0x100, 0x200);
    let r2 = ram_range(0x180, 0x280);
    let adj = ram_range(0x200, 0x300);
    let empty = ram_range(0x150, 0x150);
    let other_space = AddrRange::new(AddressSpaceId(1), 0x100, 0x200).expect("range");

    assert_eq!(r1.len(), 0x100);
    assert!(!r1.is_empty());
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert!(r1.contains(ram_addr(0x100)));
    assert!(!r1.contains(ram_addr(0x200)));
    assert!(r1.overlaps(r2));
    assert_eq!(r1.intersect(r2), Some(ram_range(0x180, 0x200)));
    assert!(!r1.overlaps(adj));
    assert!(!r1.overlaps(empty));
    assert!(!r1.overlaps(other_space));
    assert!(r1.contains_range(ram_range(0x120, 0x1f0)));
    assert!(!r1.contains_range(r2));

    let vn_err = Varnode::new(DEFAULT_RAM_SPACE, 0, 0).expect_err("zero varnode");
    assert!(matches!(vn_err, ProgramError::InvalidVarnodeSize { .. }));

    // Constant-space varnodes must accept u64::MAX without failing new().
    let const_vn = Varnode::new(AddressSpaceId(3), u64::MAX, 8).expect("const u64::MAX");
    assert_eq!(const_vn.end_offset(), None);
    assert!(const_vn.to_range().is_err());
    let const_vn2 = Varnode::new(AddressSpaceId(3), u64::MAX - 1, 4).expect("const overlap");
    assert!(const_vn.overlaps(const_vn2));

    let eax = Varnode::new(AddressSpaceId(1), 0, 4).expect("eax");
    let ah = Varnode::new(AddressSpaceId(1), 1, 1).expect("ah");
    let rbx = Varnode::new(AddressSpaceId(1), 8, 8).expect("rbx");
    assert!(eax.overlaps(ah));
    assert!(!eax.overlaps(rbx));
    assert_eq!(eax.end_offset(), Some(4));

    assert!(Confidence::new(0).is_ok());
    assert!(Confidence::new(10_000).is_ok());
    assert!(matches!(
        Confidence::new(10_001),
        Err(ProgramError::InvalidConfidence(10_001))
    ));
    assert_eq!(Confidence::new_clamped(42_000), Confidence::MAX);
    assert_eq!(Confidence(7_525).to_string(), "75.25%");

    assert_eq!(
        Endianness::Little.read_u32(Endianness::Little.write_u32(0x1234_5678)),
        0x1234_5678
    );
    assert_eq!(Endianness::Big.write_u16(0x1234), [0x12, 0x34]);
    assert_eq!(Endianness::Little.write_u64(1)[0], 1);

    assert_eq!(ArchId::Mips32.default_pointer_bytes(), Some(4));
    assert_eq!(ArchId::Mips64.default_pointer_bytes(), Some(8));
    assert_eq!(ArchId::Custom(99).to_string(), "custom(99)");
    assert!(ram_addr(0x1000).try_add(u64::MAX).is_err());
    assert!(SpaceInfo::ram(DEFAULT_RAM_SPACE, "", 8, Endianness::Little, true).is_err());
    assert!(
        SpaceInfo::new(
            DEFAULT_RAM_SPACE,
            "r",
            AddressSpaceKind::Ram,
            0,
            1,
            false,
            true
        )
        .is_err()
    );
    assert!(
        SpaceInfo::new(
            DEFAULT_RAM_SPACE,
            "r",
            AddressSpaceKind::Ram,
            8,
            0,
            false,
            true
        )
        .is_err()
    );

    let p = prov("unit");
    let json = serde_json::to_string(&p).expect("serialize prov");
    let back: Provenance = serde_json::from_str(&json).expect("deserialize prov");
    assert_eq!(p, back);
}

#[test]
fn memory_segments_bss_uninit_overlap_and_patch() {
    let mut mem = MemoryImage::new();

    // Empty segment rejected.
    let empty_seg = Segment::zero_filled(ram_range(0x1000, 0x1000), Perms::RW, ".empty", prov("t"));
    assert!(matches!(
        empty_seg,
        Err(ProgramError::InvalidSegment { .. })
    ));

    // Text [0x1000, 0x1004)
    let text = Segment::initialized(
        ram_range(0x1000, 0x1004),
        Perms::RX,
        ".text",
        Some(0),
        vec![0x90, 0x48, 0x89, 0xe5],
        prov("elf"),
    )
    .expect("text");
    mem.add_segment(text).expect("add text");
    assert_eq!(mem.permissions_at(ram_addr(0x1000)), Some(Perms::RX));
    assert_eq!(Perms::RX.to_string(), "r-x");

    // Overlapping segment rejected.
    let overlap =
        Segment::zero_filled(ram_range(0x1002, 0x1010), Perms::RW, ".ov", prov("elf")).expect("ov");
    assert!(matches!(
        mem.add_segment(overlap),
        Err(ProgramError::OverlappingSegment { .. })
    ));

    // Data + .bss tail [0x1004, 0x100c): 2 init bytes, 6 zero-filled bytes.
    let data_bss = Segment::new(
        ram_range(0x1004, 0x100c),
        Perms::RW,
        ".data",
        Some(4),
        true,
        vec![0xaa, 0xbb],
        prov("elf"),
    )
    .expect("data_bss");
    mem.add_segment(data_bss).expect("add data_bss");

    // Cross-segment read across .text + .data + .bss tail.
    let bytes = mem.read_bytes(ram_addr(0x1002), 8).expect("cross read");
    assert_eq!(bytes, vec![0x89, 0xe5, 0xaa, 0xbb, 0x00, 0x00, 0x00, 0x00]);
    assert_eq!(
        mem.read_u16(ram_addr(0x1004), Endianness::Little)
            .expect("u16"),
        0xbbaa
    );
    assert_eq!(
        mem.read_u16(ram_addr(0x1004), Endianness::Big)
            .expect("u16 be"),
        0xaabb
    );

    // Non-zero-filled uninitialized tail [0x2000, 0x2008): 2 init bytes, 6 non-zero uninit.
    let uninit = Segment::new(
        ram_range(0x2000, 0x2008),
        Perms::RW,
        ".mmio",
        None,
        false,
        vec![0x11, 0x22],
        prov("board"),
    )
    .expect("uninit");
    mem.add_segment(uninit).expect("add uninit");

    assert_eq!(
        mem.read_bytes(ram_addr(0x2000), 2).expect("init"),
        vec![0x11, 0x22]
    );
    let err = mem
        .read_bytes(ram_addr(0x2000), 3)
        .expect_err("uninit tail");
    assert!(matches!(err, ProgramError::Unmapped(a) if a == ram_addr(0x2002)));
    assert_eq!(mem.read_available(ram_addr(0x2000), 16), vec![0x11, 0x22]);

    // Unmapped gap & huge read length must not OOM.
    let err_gap = mem.read_bytes(ram_addr(0x100a), 4).expect_err("gap");
    assert!(matches!(err_gap, ProgramError::Unmapped(a) if a == ram_addr(0x100c)));
    let err_huge = mem
        .read_bytes(ram_addr(0x1000), usize::MAX)
        .expect_err("huge");
    assert!(matches!(err_huge, ProgramError::Unmapped(_)));

    // Patch into RX .text and into .bss tail.
    mem.patch_bytes(ram_addr(0x1000), &[0xcc])
        .expect("patch rx");
    assert_eq!(mem.read_u8(ram_addr(0x1000)).expect("u8"), 0xcc);
    mem.write_bytes(ram_addr(0x1008), &[0xde, 0xad])
        .expect("write bss");
    let seg = mem.segment_at(ram_addr(0x1008)).expect("seg");
    assert_eq!(seg.initialized_len, 6);
    assert_eq!(
        mem.read_bytes(ram_addr(0x1004), 8).expect("bss"),
        vec![0xaa, 0xbb, 0, 0, 0xde, 0xad, 0, 0]
    );

    // Writing past initialized_len leaving a gap in non-zero-fill fails atomically.
    let err_patch = mem
        .patch_bytes(ram_addr(0x2004), &[0xff])
        .expect_err("gap patch");
    assert!(matches!(err_patch, ProgramError::Unmapped(a) if a == ram_addr(0x2002)));

    // Atomic cross-segment write failure leaves first segment untouched.
    let before = mem.read_bytes(ram_addr(0x100a), 2).expect("before");
    let err_cross = mem
        .patch_bytes(ram_addr(0x100a), &[1, 2, 3, 4])
        .expect_err("cross fail");
    assert!(matches!(err_cross, ProgramError::Unmapped(_)));
    assert_eq!(mem.read_bytes(ram_addr(0x100a), 2).expect("after"), before);

    // JSON roundtrip exercises visit_seq for Arc<[u8]>.
    let json = serde_json::to_string(&mem).expect("json");
    let back: MemoryImage = serde_json::from_str(&json).expect("from json");
    assert_eq!(mem, back);
}

#[test]
fn types_self_referential_cycles_layout_and_removal() {
    let mut ts = TypeStore::new();
    let i32_a = ts
        .intern(TypeDef::Int {
            bits: 32,
            signed: true,
        })
        .expect("i32");
    let i32_b = ts
        .intern(TypeDef::Int {
            bits: 32,
            signed: true,
        })
        .expect("i32 dup");
    assert_eq!(i32_a, i32_b);

    let i8_t = ts
        .intern(TypeDef::Int {
            bits: 8,
            signed: true,
        })
        .expect("i8");
    let void_t = ts.intern(TypeDef::Void).expect("void");
    assert_eq!(ts.size_of(void_t).expect("void size"), None);
    assert_eq!(ts.size_of(i32_a).expect("i32 size"), Some(4));
    assert_eq!(ts.align_of(i32_a).expect("i32 align"), Some(4));

    // Self-referential struct Node { int8 tag; int32 val; struct Node *next; }
    let node_id = ts.declare_struct("Node");
    let node_ptr = ts
        .intern(TypeDef::Pointer {
            pointee: node_id,
            size: 8,
        })
        .expect("node_ptr");
    let (fields, size, align) = ts
        .compute_struct_layout(
            &[
                ("tag".to_string(), i8_t),
                ("val".to_string(), i32_a),
                ("next".to_string(), node_ptr),
            ],
            false,
        )
        .expect("layout");
    assert_eq!(fields[0].offset, 0);
    assert_eq!(fields[1].offset, 4);
    assert_eq!(fields[2].offset, 8);
    assert_eq!(size, 16);
    assert_eq!(align, 8);

    let _def = ts
        .define_struct(node_id, fields, size, align, false)
        .expect("define Node");
    assert_eq!(ts.size_of(node_id).expect("node size"), Some(16));
    assert_eq!(ts.align_of(node_id).expect("node align"), Some(8));
    // Verify pointee stayed node_id (zero void* collapse).
    match ts.get(node_ptr) {
        Some(TypeDef::Pointer { pointee, .. }) => assert_eq!(*pointee, node_id),
        other => panic!("unexpected node_ptr: {other:?}"),
    }

    // Re-defining a non-opaque slot is rejected.
    let redef = ts.define_struct(node_id, vec![], 0, 1, false);
    assert!(matches!(
        redef,
        Err(ProgramError::InvalidStructDefinition { .. })
    ));

    // Direct by-value cycle rejected: struct Bad { struct Bad self_val; }
    let bad_id = ts.declare_struct("Bad");
    let cyc = ts.define_struct(
        bad_id,
        vec![FieldDef {
            name: "self_val".to_string(),
            offset: 0,
            ty: bad_id,
        }],
        8,
        8,
        false,
    );
    assert!(matches!(cyc, Err(ProgramError::TypeCycle { id, .. }) if id == bad_id));
    let _removed_bad = ts.remove(bad_id).expect("remove unused opaque");

    // Mutual by-value cycle rejected: A -> B[2] -> A.
    let a_id = ts.declare_struct("A");
    let b_id = ts.declare_struct("B");
    let a_arr = ts
        .intern(TypeDef::Array { elem: a_id, len: 2 })
        .expect("a_arr");
    let _b_def = ts
        .define_struct(
            b_id,
            vec![FieldDef {
                name: "arr".to_string(),
                offset: 0,
                ty: a_arr,
            }],
            16,
            8,
            false,
        )
        .expect("define B");
    let mutual = ts.define_struct(
        a_id,
        vec![FieldDef {
            name: "b".to_string(),
            offset: 0,
            ty: b_id,
        }],
        16,
        8,
        false,
    );
    assert!(matches!(mutual, Err(ProgramError::TypeCycle { .. })));

    // Packed layout check.
    let (pfields, psize, palign) = ts
        .compute_struct_layout(
            &[("tag".to_string(), i8_t), ("val".to_string(), i32_a)],
            true,
        )
        .expect("packed");
    assert_eq!(pfields[1].offset, 1);
    assert_eq!(psize, 5);
    assert_eq!(palign, 1);

    // Typedef resolution.
    let td1 = ts
        .intern(TypeDef::Typedef {
            name: "my_i32".to_string(),
            target: i32_a,
        })
        .expect("td1");
    let td2 = ts
        .intern(TypeDef::Typedef {
            name: "my_i32_2".to_string(),
            target: td1,
        })
        .expect("td2");
    assert_eq!(ts.resolve_typedefs(td2).expect("resolve"), i32_a);

    // Single removal of self-referential node fails; atomic remove_group succeeds.
    assert!(matches!(
        ts.remove(node_id),
        Err(ProgramError::InUse { .. })
    ));
    assert!(matches!(
        ts.remove(node_ptr),
        Err(ProgramError::InUse { .. })
    ));
    ts.remove_group(&[node_id, node_ptr]).expect("remove SCC");
    assert!(!ts.contains(node_id));
    assert!(!ts.contains(node_ptr));

    // Array overflow rejected.
    let huge_arr = ts
        .intern(TypeDef::Array {
            elem: i32_a,
            len: u64::MAX,
        })
        .expect("huge_arr");
    assert!(matches!(
        ts.size_of(huge_arr),
        Err(ProgramError::InvalidType { .. })
    ));

    // Crafted deserialized typedef cycle triggers TypeCycle rather than stack overflow.
    let cyclic_json = r#"{"next_id":3,"entries":{"1":{"Typedef":{"name":"a","target":2}},"2":{"Typedef":{"name":"b","target":1}}}}"#;
    let cyclic_store: TypeStore = serde_json::from_str(cyclic_json).expect("deser cyclic");
    assert!(matches!(
        cyclic_store.resolve_typedefs(TypeId(1)),
        Err(ProgramError::TypeCycle { .. })
    ));
    assert!(matches!(
        cyclic_store.size_of(TypeId(1)),
        Err(ProgramError::TypeCycle { .. })
    ));
    assert!(matches!(
        cyclic_store.validate_all(),
        Err(ProgramError::TypeCycle { .. })
    ));
}

#[test]
fn db_transactions_rollback_views_and_referential_integrity() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let r0 = db.revision();
    assert_eq!(r0.seq, 0);

    // Empty commit is a no-op.
    let r_noop = db.begin().commit().expect("noop");
    assert_eq!(r_noop, r0);

    // Auto-rollback on drop.
    {
        let mut tx = db.begin();
        let _unused = tx.alloc_symbol_id();
        tx.add_segment(
            Segment::zero_filled(ram_range(0x1000, 0x2000), Perms::RW, ".tmp", prov("t"))
                .expect("seg"),
        )
        .expect("add");
    }
    assert_eq!(db.revision(), r0);
    assert!(db.view().memory().is_empty());

    // Commit rev 1.
    let (sig_id, sym_id, fn_id, u32_id) = {
        let mut tx = db.begin();
        tx.add_segment(
            Segment::initialized(
                ram_range(0x4000, 0x4004),
                Perms::RX,
                ".text",
                Some(0),
                vec![0xc3, 0x90, 0x90, 0x90],
                prov("elf"),
            )
            .expect("seg"),
        )
        .expect("add seg");
        let u32_id = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("u32");
        let sig_id = tx
            .intern_type(TypeDef::FuncProto {
                ret: u32_id,
                params: vec![],
                variadic: false,
                calling_conv: Some("SysV".to_string()),
            })
            .expect("sig");
        let sym_id = tx
            .add_symbol(
                "main",
                ram_addr(0x4000),
                4,
                SymbolKind::Function,
                Some(sig_id),
                prov("elf"),
            )
            .expect("sym");
        let fn_id = tx.alloc_func_id();
        tx.put_function(
            Function::new(fn_id, ram_addr(0x4000), "main", prov("elf"))
                .with_size(Some(4))
                .with_signature(Some(sig_id))
                .with_noreturn(false),
        )
        .expect("func");
        tx.put_relocation(Relocation {
            addr: ram_addr(0x4001),
            size: 4,
            kind: "R_X86_64_PC32".to_string(),
            target_symbol: Some(sym_id),
            target_addr: Some(ram_addr(0x4000)),
            addend: -4,
            provenance: prov("elf"),
        })
        .expect("reloc");
        let r1 = tx.commit().expect("commit r1");
        assert_eq!(r1.seq, 1);
        (sig_id, sym_id, fn_id, u32_id)
    };
    let view1 = db.view();
    assert_eq!(view1.read_u8(ram_addr(0x4000)).expect("u8"), 0xc3);

    // Referential integrity violations.
    {
        let mut tx = db.begin();
        assert!(matches!(
            tx.add_symbol(
                "bad",
                ram_addr(0x4000),
                0,
                SymbolKind::Data,
                Some(TypeId(999)),
                prov("t")
            ),
            Err(ProgramError::DanglingReference { .. })
        ));
        assert!(matches!(
            tx.add_function(
                Address::new(AddressSpaceId(77), 0),
                "bad",
                None,
                None,
                prov("t")
            ),
            Err(ProgramError::DanglingReference { .. })
        ));
        assert!(matches!(
            tx.remove_type(sig_id),
            Err(ProgramError::InUse { .. })
        ));
        assert!(matches!(
            tx.remove_type(u32_id),
            Err(ProgramError::InUse { .. })
        ));
        assert!(matches!(
            tx.remove_symbol(sym_id),
            Err(ProgramError::InUse { .. })
        ));
        assert!(matches!(
            tx.remove_space(DEFAULT_RAM_SPACE),
            Err(ProgramError::InUse { .. })
        ));
        tx.rollback();
    }

    // Rev 2: patch bytes and remove symbol/function/types in valid dependency order.
    {
        let mut tx = db.begin();
        tx.patch_bytes(ram_addr(0x4000), &[0xcc]).expect("patch");
        let _rel = tx
            .remove_relocation(ram_addr(0x4001), "R_X86_64_PC32")
            .expect("rm reloc");
        let _sym = tx.remove_symbol(sym_id).expect("rm sym");
        let _func = tx.remove_function(fn_id).expect("rm fn");
        let _sig = tx.remove_type(sig_id).expect("rm sig");
        let _u32 = tx.remove_type(u32_id).expect("rm u32");
        let r2 = tx.commit().expect("commit r2");
        assert_eq!(r2.seq, 2);
        assert_ne!(r2.digest, view1.revision().digest);
    }

    // Old view remains completely immutable.
    assert_eq!(view1.read_u8(ram_addr(0x4000)).expect("v1"), 0xc3);
    assert!(view1.function(fn_id).is_some());
    assert!(view1.symbol(sym_id).is_some());
    let view2 = db.view();
    assert_eq!(view2.read_u8(ram_addr(0x4000)).expect("v2"), 0xcc);
    assert!(view2.function(fn_id).is_none());
    assert!(view2.symbol(sym_id).is_none());
}

#[test]
fn wal_replay_parity_tamper_truncation_and_append_failure() {
    let shared = SharedMemoryWal::default();
    let mut db =
        ProgramDb::with_wal(ArchId::Arm, Endianness::Little, shared.clone()).expect("open wal");

    // Rev 1: segment, self-ref struct, unused alloc_symbol_id, context paints, annotations, edges.
    {
        let mut tx = db.begin();
        let _unused_sym = tx.alloc_symbol_id();
        let _unused_fn = tx.alloc_func_id();
        tx.add_segment(
            Segment::initialized(
                ram_range(0x8000, 0x8010),
                Perms::RX,
                ".text",
                Some(0),
                [0x70u8, 0x47].repeat(8),
                prov("elf"),
            )
            .expect("seg"),
        )
        .expect("add seg");
        let node = tx.declare_struct("Node");
        let ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: node,
                size: 4,
            })
            .expect("ptr");
        tx.define_struct(
            node,
            vec![FieldDef {
                name: "next".to_string(),
                offset: 0,
                ty: ptr,
            }],
            4,
            4,
            false,
        )
        .expect("define");
        let sym = tx
            .add_symbol(
                "head",
                ram_addr(0x8000),
                4,
                SymbolKind::Data,
                Some(ptr),
                prov("elf"),
            )
            .expect("sym");
        assert!(sym.0 >= 1);
        tx.put_context_paint(ContextPaint {
            range: ram_range(0x8000, 0x8010),
            mask: [1, 0, 0, 0],
            value: [0, 0, 0, 0],
            provenance: prov("$a"),
        })
        .expect("paint arm");
        tx.put_context_paint(ContextPaint {
            range: ram_range(0x8004, 0x8008),
            mask: [1, 0, 0, 0],
            value: [1, 0, 0, 0],
            provenance: prov("$t"),
        })
        .expect("paint thumb");
        tx.put_annotation(Annotation {
            addr: ram_addr(0x8004),
            key: "comment".to_string(),
            text: "thumb entry".to_string(),
            provenance: prov("user"),
        })
        .expect("ann");
        tx.put_indirect_edge(IndirectEdge {
            from: ram_addr(0x8004),
            to: ram_addr(0x8008),
            provenance: prov("trace"),
        })
        .expect("edge");
        tx.put_call_fixup(CallFixupRef {
            target: ram_addr(0x800c),
            fixup_name: "alloca_probe".to_string(),
            provenance: prov("cspec"),
        })
        .expect("fixup");
        let _r1 = tx.commit().expect("commit r1");
    }

    // Verify context_paints_at returns broadest before narrowest.
    let view = db.view();
    let paints = view.context_paints_at(ram_addr(0x8004));
    assert_eq!(paints.len(), 2);
    assert_eq!(paints[0].value[0], 0);
    assert_eq!(paints[1].value[0], 1);

    // Failed WAL append must NOT swap head or advance revision.
    let before_fail = db.revision();
    shared.set_fail_next_append(true);
    {
        let mut tx = db.begin();
        tx.patch_bytes(ram_addr(0x8000), &[0xff, 0xff])
            .expect("patch");
        let err = tx.commit().expect_err("injected fail");
        assert!(matches!(err, ProgramError::Io(_)));
    }
    assert_eq!(db.revision(), before_fail);
    assert_eq!(
        db.view().read_u8(ram_addr(0x8000)).expect("unchanged"),
        0x70
    );

    // Rev 2: patch + arch change + replay parity.
    {
        let mut tx = db.begin();
        tx.patch_bytes(ram_addr(0x8000), &[0x00, 0xbf])
            .expect("patch");
        tx.set_arch(ArchId::Thumb);
        let _r2 = tx.commit().expect("commit r2");
    }

    let raw = shared.snapshot_bytes();
    let replayed = ProgramDb::with_wal(
        ArchId::Arm,
        Endianness::Little,
        MemoryWal::from_raw_bytes(raw.clone()),
    )
    .expect("replay");
    assert_eq!(replayed.revision(), db.revision());
    assert_eq!(replayed.view().snapshot(), db.view().snapshot());

    // Full ProgramSnapshot JSON roundtrip preserves every field and digest.
    let snap_json = serde_json::to_string(db.view().snapshot()).expect("snap json");
    let snap_back: ProgramSnapshot = serde_json::from_str(&snap_json).expect("snap from json");
    assert_eq!(&snap_back, db.view().snapshot());
    assert_eq!(
        snap_back.compute_digest().expect("digest"),
        db.revision().digest
    );

    // Every non-empty strict prefix must fail with WalTruncated (except exact frame boundary).
    let records = decode_wal_stream(&raw).expect("decode");
    assert_eq!(records.len(), 2);
    let first_frame_len = encode_wal_record(&records[0]).expect("enc0").len();
    for cut in 1..raw.len() {
        if cut == first_frame_len {
            continue;
        }
        let res = decode_wal_stream(&raw[..cut]);
        assert!(
            matches!(res, Err(ProgramError::WalTruncated { .. })),
            "expected WalTruncated at cut={cut}, got {res:?}"
        );
    }

    // Flipping any byte in header, payload, or tag must be rejected.
    for idx in [
        0,
        3,
        4,
        6,
        WAL_HEADER_LEN,
        first_frame_len - 1,
        raw.len() - 1,
    ] {
        let mut tampered = raw.clone();
        tampered[idx] ^= 0x01;
        let res = decode_wal_stream(&tampered);
        assert!(res.is_err(), "tampered byte at {idx} was not rejected");
    }

    // Oversized payload_len header fails cleanly with WalCorruption (no OOM).
    let mut huge_hdr = vec![0u8; WAL_HEADER_LEN + WAL_TAG_LEN];
    huge_hdr[0..4].copy_from_slice(&WAL_MAGIC);
    huge_hdr[4..6].copy_from_slice(&WAL_VERSION.to_le_bytes());
    huge_hdr[6..10].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        decode_wal_stream(&huge_hdr),
        Err(ProgramError::WalCorruption { .. })
    ));

    // Swapped frames fail sequence verification.
    let mut swapped = raw[first_frame_len..].to_vec();
    swapped.extend_from_slice(&raw[..first_frame_len]);
    assert!(matches!(
        ProgramDb::with_wal(
            ArchId::Arm,
            Endianness::Little,
            MemoryWal::from_raw_bytes(swapped)
        ),
        Err(ProgramError::WalSequenceMismatch { .. })
    ));

    // Forged record with wrong new_digest (but valid BLAKE3 frame) fails WalDigestMismatch.
    let mut forged = records[0].clone();
    forged.new_digest[0] ^= 0xff;
    let forged_bytes = encode_wal_record(&forged).expect("forged");
    assert!(matches!(
        ProgramDb::with_wal(
            ArchId::Arm,
            Endianness::Little,
            MemoryWal::from_raw_bytes(forged_bytes),
        ),
        Err(ProgramError::WalDigestMismatch { .. })
    ));

    // Opening against wrong initial arch fails WalParentDigestMismatch.
    assert!(matches!(
        ProgramDb::with_wal(
            ArchId::X86_64,
            Endianness::Little,
            MemoryWal::from_raw_bytes(raw),
        ),
        Err(ProgramError::WalParentDigestMismatch { .. })
    ));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn file_wal_roundtrip_and_determinism() {
    let unique = format!(
        "gndli-core-test-{}-{}.wal",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    );
    let path = std::env::temp_dir().join(unique);
    if path.exists() {
        std::fs::remove_file(&path).expect("cleanup stale wal");
    }

    let rev1 = {
        let wal = FileWal::open(&path).expect("open file wal");
        let mut db = ProgramDb::with_wal(ArchId::Riscv64, Endianness::Little, wal).expect("db");
        let mut tx = db.begin();
        tx.put_symbol(Symbol {
            id: SymbolId(2),
            name: "b".to_string(),
            addr: ram_addr(0x200),
            size: 8,
            kind: SymbolKind::Data,
            ty: None,
            provenance: prov("elf"),
        })
        .expect("sym b");
        tx.put_symbol(Symbol {
            id: SymbolId(1),
            name: "a".to_string(),
            addr: ram_addr(0x100),
            size: 4,
            kind: SymbolKind::Function,
            ty: None,
            provenance: prov("elf"),
        })
        .expect("sym a");
        tx.commit().expect("commit")
    };

    let wal2 = FileWal::open(&path).expect("reopen file wal");
    let db2 = ProgramDb::with_wal(ArchId::Riscv64, Endianness::Little, wal2).expect("replay db");
    assert_eq!(db2.revision(), rev1);

    // Opposite insertion order yields byte-identical digest.
    let mut db_rev = ProgramDb::new(ArchId::Riscv64, Endianness::Little);
    let mut tx = db_rev.begin();
    tx.put_symbol(Symbol {
        id: SymbolId(1),
        name: "a".to_string(),
        addr: ram_addr(0x100),
        size: 4,
        kind: SymbolKind::Function,
        ty: None,
        provenance: prov("elf"),
    })
    .expect("sym a");
    tx.put_symbol(Symbol {
        id: SymbolId(2),
        name: "b".to_string(),
        addr: ram_addr(0x200),
        size: 8,
        kind: SymbolKind::Data,
        ty: None,
        provenance: prov("elf"),
    })
    .expect("sym b");
    let rev_other = tx.commit().expect("commit other");
    assert_eq!(rev_other.digest, rev1.digest);
    assert_eq!(rev_other.digest_hex().len(), 64);

    std::fs::remove_file(&path).expect("remove temp wal");
}

#[test]
fn wal_decoder_never_panics_on_pseudorandom_inputs() {
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_u8 = || -> u8 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 56) as u8
    };
    for case in 0..512 {
        let len = (case * 7) % 128;
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            buf.push(next_u8());
        }
        if case % 3 == 0 && buf.len() >= 4 {
            buf[0..4].copy_from_slice(&WAL_MAGIC);
        }
        match decode_wal_stream(&buf) {
            Ok(recs) => assert!(buf.is_empty() || !recs.is_empty()),
            Err(err) => assert!(!err.to_string().is_empty()),
        }
    }
}

#[test]
fn adversarial_regressions_deep_types_ptr_align_u64max_id_and_wal_trailing() {
    // 1. Deep acyclic typedef + array chain must not overflow the stack in debug or release.
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let top = {
        let mut tx = db.begin();
        let mut cur = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: true,
            })
            .expect("i32");
        for i in 0..20_000u32 {
            cur = tx
                .intern_type(TypeDef::Typedef {
                    name: format!("td_{i}"),
                    target: cur,
                })
                .expect("td");
        }
        let arr = tx
            .intern_type(TypeDef::Array { elem: cur, len: 3 })
            .expect("arr");
        let _rev = tx.commit().expect("commit deep chain");
        arr
    };
    assert_eq!(db.view().types().size_of(top).expect("size_of"), Some(12));
    assert_eq!(db.view().types().align_of(top).expect("align_of"), Some(4));

    // 2. Oversized Pointer::size rejected on intern, and unchecked deserialized Pointer/Int align clamped.
    let mut ts = TypeStore::new();
    let void_t = ts.intern(TypeDef::Void).expect("void");
    assert!(matches!(
        ts.intern(TypeDef::Pointer {
            pointee: void_t,
            size: u32::MAX,
        }),
        Err(ProgramError::InvalidType { .. })
    ));
    let raw_ptr_json =
        r#"{"next_id":3,"entries":{"1":"Void","2":{"Pointer":{"pointee":1,"size":4294967295}}}}"#;
    let unchecked: TypeStore = serde_json::from_str(raw_ptr_json).expect("deser");
    assert_eq!(unchecked.align_of(TypeId(2)).expect("align"), Some(16));
    assert!(matches!(
        unchecked.validate_all(),
        Err(ProgramError::InvalidType { .. })
    ));

    // 3. ID allocation wraps cleanly without hanging when u64::MAX is occupied + preserves WAL replay parity.
    let mut ts_max = TypeStore::new();
    ts_max
        .put_with_id(TypeId(u64::MAX), TypeDef::Void)
        .expect("put u64::MAX");
    let wrapped_t = ts_max.intern(TypeDef::Bool).expect("wrap bool");
    assert_eq!(wrapped_t, TypeId(1));
    let ts_max_json = serde_json::to_string(&ts_max).expect("json");
    let ts_max_back: TypeStore = serde_json::from_str(&ts_max_json).expect("back");
    assert_eq!(ts_max_back, ts_max);

    let shared = SharedMemoryWal::default();
    let mut db_max =
        ProgramDb::with_wal(ArchId::X86_64, Endianness::Little, shared.clone()).expect("db");
    {
        let mut tx = db_max.begin();
        tx.put_symbol(Symbol {
            id: SymbolId(u64::MAX),
            name: "smax".to_string(),
            addr: ram_addr(0x10),
            size: 0,
            kind: SymbolKind::Label,
            ty: None,
            provenance: prov("t"),
        })
        .expect("put smax");
        let s1 = tx.alloc_symbol_id();
        let s2 = tx.alloc_symbol_id();
        assert_eq!(s1, SymbolId(1));
        assert_eq!(s2, SymbolId(2));
        tx.put_symbol(Symbol {
            id: s1,
            name: "s1".to_string(),
            addr: ram_addr(0x20),
            size: 0,
            kind: SymbolKind::Label,
            ty: None,
            provenance: prov("t"),
        })
        .expect("put s1");

        tx.put_function(Function::new(
            FuncId(u64::MAX),
            ram_addr(0x30),
            "fmax",
            prov("t"),
        ))
        .expect("put fmax");
        let f1 = tx
            .add_function(ram_addr(0x40), "f1", None, None, prov("t"))
            .expect("add f1");
        assert_eq!(f1, FuncId(1));
        let _rev = tx.commit().expect("commit max ids");
    }
    let replayed = ProgramDb::with_wal(
        ArchId::X86_64,
        Endianness::Little,
        MemoryWal::from_raw_bytes(shared.snapshot_bytes()),
    )
    .expect("replay max ids");
    assert_eq!(replayed.revision(), db_max.revision());

    // 4. Trailing unconsumed bytes inside a validly authenticated WAL frame are rejected.
    let rec = WalRecord {
        seq: 1,
        parent_digest: [0u8; 32],
        new_digest: [1u8; 32],
        ops: vec![],
    };
    let mut payload = postcard::to_stdvec(&rec).expect("encode");
    payload.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
    let mut frame = Vec::new();
    frame.extend_from_slice(&WAL_MAGIC);
    frame.extend_from_slice(&WAL_VERSION.to_le_bytes());
    frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    frame.extend_from_slice(&payload);
    let tag = blake3::hash(&frame);
    frame.extend_from_slice(tag.as_bytes());
    assert!(matches!(
        decode_wal_stream(&frame),
        Err(ProgramError::WalCorruption { .. })
    ));

    // 5. Huge sparse .bss patch fails cleanly instead of OOM-materializing gigabytes.
    let mut mem = MemoryImage::new();
    mem.add_segment(
        Segment::zero_filled(ram_range(0x1000, 1u64 << 40), Perms::RW, ".bss", prov("t"))
            .expect("bss"),
    )
    .expect("add bss");
    let err = mem
        .patch_bytes(
            ram_addr(0x1000 + (MAX_PATCH_MATERIALIZE_BYTES as u64) + 16),
            &[1],
        )
        .expect_err("huge sparse patch");
    assert!(matches!(err, ProgramError::InvalidSegment { .. }));
}
