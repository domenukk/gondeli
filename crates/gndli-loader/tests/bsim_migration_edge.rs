//! Regression tests for audit edge cases across `BSim` canonicalization, `v1 -> v2` migration,
//! FIT/FDT hash validation, extended language seeders, and `gndli-core` fixup validation.

use std::collections::BTreeMap;

use gndli_core::{
    AddrRange, Address, Annotation, ArchId, Confidence, DEFAULT_RAM_SPACE, Endianness, FieldDef,
    FixupId, Function, LoaderFixupKind, LoaderFixupRequest, ParamDef, Perms, ProgramDb, Provenance,
    ProvenanceKind, Segment, SpecFixupKind, SpecFixupRequest, TypeDef, TypeStore,
};
use gndli_loader::{
    BsimDiffOptions, FDT_MAGIC, JNI_SIGNATURE_KEY, MigrationOptions, RUST_PANIC_LOC_KEY,
    StructDrift, StructDriftAnalyzer, apply_migration, diff_programs_bsim, parse_fit,
    plan_migration, scan_py_method_defs, seed_jni_native_methods_into, seed_rust_panic_locations,
    types_structurally_equal,
};

fn ram(offset: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, offset)
}

fn prov(kind: ProvenanceKind, bps: u16, note: &str) -> Provenance {
    Provenance::new(kind, Confidence::new_clamped(bps), 0, note).expect("prov")
}

#[test]
fn py_method_def_handles_64bit_be_and_nonzero_padding() {
    let p = prov(ProvenanceKind::Loader, 9_000, "test");
    for endian in [Endianness::Big, Endianness::Little] {
        let mut db = ProgramDb::new(ArchId::Mips64, endian);
        let mut ro = vec![0u8; 0x200];
        ro[0x00..0x04].copy_from_slice(b"run\0");

        let write_u64 = |buf: &mut [u8], off: usize, v: u64| {
            let b = endian.write_u64(v);
            buf[off..off + 8].copy_from_slice(&b);
        };
        let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
            let b = endian.write_u32(v);
            buf[off..off + 4].copy_from_slice(&b);
        };

        // Entry 0 at 0x2040: ml_name, ml_meth, ml_flags (4B) + non-zero 4B padding, ml_doc=0.
        write_u64(&mut ro, 0x40, 0x2000);
        write_u64(&mut ro, 0x48, 0x1000);
        write_u32(&mut ro, 0x50, 0x0001); // METH_VARARGS in low 4 bytes (offset +16)
        write_u32(&mut ro, 0x54, 0xdead_beef); // non-zero struct padding
        write_u64(&mut ro, 0x58, 0);

        // Sentinel at 0x2060: NULL, NULL, ml_flags=0 + non-zero 4B padding, NULL.
        write_u64(&mut ro, 0x60, 0);
        write_u64(&mut ro, 0x68, 0);
        write_u32(&mut ro, 0x70, 0);
        write_u32(&mut ro, 0x74, 0xcafe_babe);
        write_u64(&mut ro, 0x78, 0);

        {
            let mut tx = db.begin();
            tx.add_segment(
                Segment::new(
                    AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x40).expect("r"),
                    Perms::RX,
                    ".text",
                    Some(0),
                    false,
                    vec![0; 0x40],
                    p.clone(),
                )
                .expect("s"),
            )
            .expect("a");
            tx.add_segment(
                Segment::new(
                    AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, ro.len() as u64).expect("r"),
                    Perms::READ,
                    ".rodata",
                    Some(0x40),
                    false,
                    ro,
                    p.clone(),
                )
                .expect("s"),
            )
            .expect("a");
            let _rev = tx.commit().expect("c");
        }
        let hits = scan_py_method_defs(&db.view());
        assert_eq!(hits.len(), 1, "failed for endian={endian:?}");
        assert_eq!(hits[0].name, "run");
        assert_eq!(hits[0].flags, 0x0001);
        assert!(hits[0].sentinel_terminated);
    }
}

#[test]
fn canonical_type_ids_handles_diamond_dag_and_non_structs() {
    let build_diamond = |add_filler: bool| {
        let mut s = TypeStore::new();
        if add_filler {
            let _f1 = s.intern(TypeDef::Bool).expect("f1");
            let _f2 = s.intern(TypeDef::Float { bits: 64 }).expect("f2");
        }
        let mut cur = s
            .intern(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("u32");
        // 40-level diamond DAG (would be 2^40 ~ 1e12 visits without memoization).
        for level in 0..40u32 {
            let ptr = s
                .intern(TypeDef::Pointer {
                    pointee: cur,
                    size: 8,
                })
                .expect("p");
            cur = s
                .intern(TypeDef::Struct {
                    name: format!("D{level}"),
                    fields: vec![
                        FieldDef {
                            name: "l".to_string(),
                            offset: 0,
                            ty: ptr,
                        },
                        FieldDef {
                            name: "r".to_string(),
                            offset: 8,
                            ty: ptr,
                        },
                    ],
                    size: 16,
                    align: 8,
                    is_packed: false,
                })
                .expect("s");
        }
        let arr = s.intern(TypeDef::Array { elem: cur, len: 4 }).expect("a");
        let td = s
            .intern(TypeDef::Typedef {
                name: "TopArr".to_string(),
                target: arr,
            })
            .expect("td");
        (s, cur, td)
    };

    let (sa, da, tda) = build_diamond(false);
    let (sb, db, tdb) = build_diamond(true);
    assert_ne!(da, db);
    assert!(types_structurally_equal(&sa, da, &sb, db));
    assert_eq!(
        StructDriftAnalyzer::compare_in_stores(&sa, da, &sb, db),
        StructDrift::Invariant
    );
    // Non-struct (Typedef -> Array -> Struct) with renumbered TypeIds must be Invariant.
    assert_eq!(
        StructDriftAnalyzer::compare_in_stores(&sa, tda, &sb, tdb),
        StructDrift::Invariant
    );
}

#[test]
fn migration_guards_calling_conv_reuses_recursive_types_and_u64_max_ann() {
    let p_user = prov(ProvenanceKind::User, 9_800, "analyst");
    let p_loader = prov(ProvenanceKind::Loader, 8_000, "loader");

    let code_cc = [0x55, 0x48, 0x89, 0xe5, 0x89, 0xf8, 0x5d, 0xc3];
    let code_rec = [0x48, 0x8b, 0x47, 0x08, 0xc3, 0x90, 0x90, 0x90];
    let code_drifted = [0x48, 0x8b, 0x07, 0x48, 0xff, 0xc0, 0xc3, 0x90];

    let mut db_a = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut tx = db_a.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x100).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                {
                    let mut v = vec![0x90u8; 0x100];
                    v[0x00..8].copy_from_slice(&code_cc);
                    v[0x20..0x28].copy_from_slice(&code_rec);
                    v[0x40..0x48].copy_from_slice(&code_drifted);
                    v
                },
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        let u32_t = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("u32");
        let node = tx.declare_struct("Node");
        let node_ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: node,
                size: 8,
            })
            .expect("np");
        tx.define_struct(
            node,
            vec![FieldDef {
                name: "next".to_string(),
                offset: 0,
                ty: node_ptr,
            }],
            8,
            8,
            false,
        )
        .expect("dn");
        let opq = tx.declare_struct("OpaqueCtx");
        let opq_ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: opq,
                size: 8,
            })
            .expect("op");
        let sig_rec = tx
            .intern_type(TypeDef::FuncProto {
                ret: node_ptr,
                params: vec![ParamDef {
                    name: Some("ctx".to_string()),
                    ty: opq_ptr,
                }],
                variadic: false,
                calling_conv: None,
            })
            .expect("sr");
        let pkt = tx
            .intern_type(TypeDef::Struct {
                name: "Pkt".to_string(),
                fields: vec![FieldDef {
                    name: "x".to_string(),
                    offset: 0,
                    ty: u32_t,
                }],
                size: 4,
                align: 4,
                is_packed: false,
            })
            .expect("pkt");
        let pkt_ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: pkt,
                size: 8,
            })
            .expect("pp");
        let sig_pkt = tx
            .intern_type(TypeDef::FuncProto {
                ret: u32_t,
                params: vec![ParamDef {
                    name: None,
                    ty: pkt_ptr,
                }],
                variadic: false,
                calling_conv: None,
            })
            .expect("sp");

        let f_cc = Function::new(tx.alloc_func_id(), ram(0x1000), "cc_fn", p_user.clone())
            .with_size(Some(8))
            .with_calling_conv(Some("cdecl".to_string()))
            .with_noreturn(true);
        tx.put_function(f_cc).expect("fcc");
        let _f_rec = tx
            .add_function(
                ram(0x1020),
                "walk_node",
                Some(8),
                Some(sig_rec),
                p_user.clone(),
            )
            .expect("frec");
        let _f_pkt = tx
            .add_function(
                ram(0x1040),
                "get_pkt",
                Some(8),
                Some(sig_pkt),
                p_user.clone(),
            )
            .expect("fpkt");
        let _f_edge = tx
            .add_function(ram(u64::MAX), "edge_max", None, None, p_user.clone())
            .expect("fedge");
        tx.put_annotation(Annotation {
            addr: ram(u64::MAX),
            key: "comment".to_string(),
            text: "at u64::MAX".to_string(),
            provenance: p_user.clone(),
        })
        .expect("amax");
        let _rev = tx.commit().expect("ca");
    }

    let mut db_b = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let (fb_cc, fb_rec, b_node_id, b_opq_id) = {
        let mut tx = db_b.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, 0x100).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                {
                    let mut v = vec![0x90u8; 0x100];
                    v[0x00..8].copy_from_slice(&code_cc);
                    v[0x20..0x28].copy_from_slice(&code_rec);
                    v[0x40..0x48].copy_from_slice(&code_drifted);
                    v
                },
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        // Shift TypeIds relative to db_a.
        let _pad = tx.intern_type(TypeDef::Bool).expect("pad");
        let node = tx.declare_struct("Node");
        let node_ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: node,
                size: 8,
            })
            .expect("np");
        tx.define_struct(
            node,
            vec![FieldDef {
                name: "next".to_string(),
                offset: 0,
                ty: node_ptr,
            }],
            8,
            8,
            false,
        )
        .expect("dn");
        let opq = tx.declare_struct("OpaqueCtx");
        let u64_t = tx
            .intern_type(TypeDef::Int {
                bits: 64,
                signed: false,
            })
            .expect("u64");
        let _pkt_v2 = tx
            .intern_type(TypeDef::Struct {
                name: "Pkt".to_string(),
                fields: vec![FieldDef {
                    name: "x".to_string(),
                    offset: 0,
                    ty: u64_t,
                }],
                size: 8,
                align: 8,
                is_packed: false,
            })
            .expect("pkt2");

        let f_cc_id = tx.alloc_func_id();
        let f_cc = Function::new(f_cc_id, ram(0x2000), "sub_2000", p_loader.clone())
            .with_size(Some(8))
            .with_calling_conv(Some("SysV".to_string()));
        tx.put_function(f_cc).expect("fcc");
        let f_rec = tx
            .add_function(ram(0x2020), "sub_2020", Some(8), None, p_loader.clone())
            .expect("frec");
        let _f_pkt = tx
            .add_function(ram(0x2040), "sub_2040", Some(8), None, p_loader.clone())
            .expect("fpkt");
        let _f_edge = tx
            .add_function(ram(u64::MAX), "edge_max", None, None, p_loader.clone())
            .expect("fedge");
        let _rev = tx.commit().expect("cb");
        (f_cc_id, f_rec, node, opq)
    };

    let va = db_a.view();
    let vb = db_b.view();
    let diff = diff_programs_bsim(&va, &vb, &BsimDiffOptions::default());
    let opts = MigrationOptions::default();
    let plan = plan_migration(&va, &vb, &diff, &opts);
    assert!(plan.entry_for(fb_cc).expect("ecc").contract_changed);

    let rep1 = apply_migration(&va, &mut db_b, &plan, &opts).expect("apply1");
    let v2 = db_b.view();
    // v2 calling_conv preserved when contract_changed even though eff_conf > orig_fb_conf!
    let fc = v2.function(fb_cc).expect("fc");
    assert_eq!(fc.calling_conv.as_deref(), Some("SysV"));
    assert!(!fc.is_noreturn);
    assert!(rep1.skipped_lower_confidence >= 2); // calling_conv + is_noreturn

    // Recursive `Node`, `OpaqueCtx`, and drifted `Pkt` were NOT duplicated.
    let node_count = v2
        .types()
        .iter()
        .filter(|(_, d)| matches!(d, TypeDef::Struct { name, .. } if name == "Node"))
        .count();
    let opq_count = v2
        .types()
        .iter()
        .filter(|(_, d)| matches!(d, TypeDef::Opaque { name } if name == "OpaqueCtx"))
        .count();
    let pkt_count = v2
        .types()
        .iter()
        .filter(|(_, d)| matches!(d, TypeDef::Struct { name, .. } if name == "Pkt"))
        .count();
    assert_eq!(node_count, 1);
    assert_eq!(opq_count, 1);
    assert_eq!(pkt_count, 1);

    // Migrated signature of `walk_node` points directly at existing `b_node_id` and `b_opq_id`.
    let sig_id = v2.function(fb_rec).expect("fr").signature.expect("sig");
    let TypeDef::FuncProto { ret, params, .. } = v2.get_type(sig_id).expect("proto") else {
        panic!("expected FuncProto");
    };
    assert_eq!(
        v2.get_type(*ret),
        Some(&TypeDef::Pointer {
            pointee: b_node_id,
            size: 8
        })
    );
    assert_eq!(
        v2.get_type(params[0].ty),
        Some(&TypeDef::Pointer {
            pointee: b_opq_id,
            size: 8
        })
    );

    // Entry annotation at u64::MAX was migrated cleanly without overflow.
    assert_eq!(
        v2.annotation(ram(u64::MAX), "comment").expect("amax").text,
        "at u64::MAX"
    );

    // Second run does not double-count `skipped_lower_confidence` for identical annotation text
    // (only `cc_fn`'s 2 contract-changed fields + `get_pkt`'s contract-changed signature).
    let rep2 = apply_migration(&va, &mut db_b, &plan, &opts).expect("apply2");
    assert_eq!(rep2.annotations_copied, 0);
    assert_eq!(rep1.skipped_lower_confidence, 2);
    assert_eq!(rep2.skipped_lower_confidence, 3);
}

#[test]
fn fit_rejects_incomplete_hash_nodes_and_seeders_preserve_user_annotations() {
    // Minimal FIT with `/images/k/hash-1` having `algo = "sha256"` and NO `value`.
    let pad4 = |v: &mut Vec<u8>| {
        while !v.len().is_multiple_of(4) {
            v.push(0);
        }
    };
    let build_fdt = |include_algo: bool, include_val: bool| {
        let mut st = Vec::new();
        let mut strs = Vec::new();
        let mut intern = |s: &str| {
            let off = strs.len() as u32;
            strs.extend_from_slice(s.as_bytes());
            strs.push(0);
            off
        };
        let begin = |st: &mut Vec<u8>, n: &str| {
            st.extend_from_slice(&1u32.to_be_bytes());
            st.extend_from_slice(n.as_bytes());
            st.push(0);
            pad4(st);
        };
        begin(&mut st, "");
        begin(&mut st, "images");
        begin(&mut st, "k");
        let o_data = intern("data");
        st.extend_from_slice(&3u32.to_be_bytes());
        st.extend_from_slice(&3u32.to_be_bytes());
        st.extend_from_slice(&o_data.to_be_bytes());
        st.extend_from_slice(b"abc");
        pad4(&mut st);
        begin(&mut st, "hash-1");
        if include_algo {
            let o = intern("algo");
            st.extend_from_slice(&3u32.to_be_bytes());
            st.extend_from_slice(&7u32.to_be_bytes());
            st.extend_from_slice(&o.to_be_bytes());
            st.extend_from_slice(b"sha256\0");
            pad4(&mut st);
        }
        if include_val {
            let o = intern("value");
            st.extend_from_slice(&3u32.to_be_bytes());
            st.extend_from_slice(&32u32.to_be_bytes());
            st.extend_from_slice(&o.to_be_bytes());
            st.extend_from_slice(&[0u8; 32]);
        }
        st.extend_from_slice(&2u32.to_be_bytes()); // hash-1
        st.extend_from_slice(&2u32.to_be_bytes()); // k
        st.extend_from_slice(&2u32.to_be_bytes()); // images
        st.extend_from_slice(&2u32.to_be_bytes()); // root
        st.extend_from_slice(&9u32.to_be_bytes()); // FDT_END
        let off_struct = 56u32;
        let off_str = off_struct + st.len() as u32;
        let total = off_str + strs.len() as u32;
        let mut out = Vec::new();
        out.extend_from_slice(&FDT_MAGIC.to_be_bytes());
        out.extend_from_slice(&total.to_be_bytes());
        out.extend_from_slice(&off_struct.to_be_bytes());
        out.extend_from_slice(&off_str.to_be_bytes());
        out.extend_from_slice(&40u32.to_be_bytes());
        out.extend_from_slice(&17u32.to_be_bytes());
        out.extend_from_slice(&16u32.to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&(strs.len() as u32).to_be_bytes());
        out.extend_from_slice(&(st.len() as u32).to_be_bytes());
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&st);
        out.extend_from_slice(&strs);
        out
    };
    assert!(parse_fit(&build_fdt(true, false)).is_err());
    assert!(parse_fit(&build_fdt(false, true)).is_err());
    assert!(parse_fit(&build_fdt(false, false)).is_err());

    // Seeders preserve existing User-authored annotations even if User confidence is lower.
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let p_loader = prov(ProvenanceKind::Loader, 8_000, "test");
    let p_user_low = prov(ProvenanceKind::User, 5_000, "analyst");
    let mut ro = vec![0u8; 0x200];
    ro[0x00..0x0a].copy_from_slice(b"src/a.rs\0\0");
    ro[0x10..0x14].copy_from_slice(b"foo\0");
    ro[0x20..0x24].copy_from_slice(b"()V\0");
    // Rust Location at 0x2040.
    ro[0x40..0x48].copy_from_slice(&0x2000u64.to_le_bytes());
    ro[0x48..0x50].copy_from_slice(&8u64.to_le_bytes());
    ro[0x50..0x54].copy_from_slice(&10u32.to_le_bytes());
    ro[0x54..0x58].copy_from_slice(&2u32.to_le_bytes());
    // JNI entry at 0x2080.
    ro[0x80..0x88].copy_from_slice(&0x2010u64.to_le_bytes());
    ro[0x88..0x90].copy_from_slice(&0x2020u64.to_le_bytes());
    ro[0x90..0x98].copy_from_slice(&0x1000u64.to_le_bytes());
    {
        let mut tx = db.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x40).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                vec![0xc3; 0x40],
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, ro.len() as u64).expect("r"),
                Perms::READ,
                ".rodata",
                Some(0x40),
                false,
                ro,
                p_loader,
            )
            .expect("s"),
        )
        .expect("a");
        tx.put_annotation(Annotation {
            addr: ram(0x2040),
            key: RUST_PANIC_LOC_KEY.to_string(),
            text: "custom/user.rs:1:1".to_string(),
            provenance: p_user_low.clone(),
        })
        .expect("ar");
        tx.put_annotation(Annotation {
            addr: ram(0x1000),
            key: JNI_SIGNATURE_KEY.to_string(),
            text: "(I)I".to_string(),
            provenance: p_user_low,
        })
        .expect("aj");
        let _rev = tx.commit().expect("c");
    }
    assert_eq!(seed_rust_panic_locations(&mut db).expect("sr"), 0);
    let _added = seed_jni_native_methods_into(&mut db).expect("sj");
    assert_eq!(
        db.view()
            .annotation(ram(0x2040), RUST_PANIC_LOC_KEY)
            .expect("r")
            .text,
        "custom/user.rs:1:1"
    );
    assert_eq!(
        db.view()
            .annotation(ram(0x1000), JNI_SIGNATURE_KEY)
            .expect("j")
            .text,
        "(I)I"
    );

    // Fixup request validation rejects invalid `target_id`.
    let bad_loader = LoaderFixupRequest {
        id: FixupId(1),
        target_id: Some("../escape".to_string()),
        kind: LoaderFixupKind::ApplyTransform {
            transform: "xor".to_string(),
            key: vec![1],
            params: BTreeMap::new(),
        },
        reason: "test".to_string(),
        evidence_addrs: Vec::new(),
        requested_by: "w".to_string(),
        confidence: Confidence::MAX,
        provenance: None,
    };
    assert!(bad_loader.validate().is_err());

    let bad_spec = SpecFixupRequest {
        id: FixupId(2),
        target_id: Some("bad:id".to_string()),
        language_id: None,
        kind: SpecFixupKind::RegisterAlias {
            alias: "r99".to_string(),
            canonical: "r0".to_string(),
            size_bytes: 4,
        },
        reason: "test".to_string(),
        sample_addr: None,
        sample_bytes: Vec::new(),
        requested_by: "w".to_string(),
        confidence: Confidence::MAX,
    };
    assert!(bad_spec.validate().is_err());
}

#[test]
fn migration_reuses_anonymous_recursive_struct_with_filler_and_mutual_cycles() {
    let p_user = prov(ProvenanceKind::User, 9_800, "analyst");
    let p_loader = prov(ProvenanceKind::Loader, 8_000, "loader");
    let code = [0x48, 0x8b, 0x47, 0x00, 0x48, 0x85, 0xc0, 0xc3];
    let code2 = [0x48, 0x8b, 0x47, 0x08, 0x48, 0x85, 0xc0, 0xc3];

    let mut db_a = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut tx = db_a.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x40).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                {
                    let mut v = vec![0x90u8; 0x40];
                    v[0..8].copy_from_slice(&code);
                    v[16..24].copy_from_slice(&code2);
                    v
                },
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        let u32_t = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("u32");
        // Anonymous self-referential struct (cannot match by `dst_named_agg`; must hit `dst_by_digest`!).
        let anon = tx.declare_struct("");
        let anon_ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: anon,
                size: 8,
            })
            .expect("ap");
        tx.define_struct(
            anon,
            vec![
                FieldDef {
                    name: "tag".to_string(),
                    offset: 0,
                    ty: u32_t,
                },
                FieldDef {
                    name: "next".to_string(),
                    offset: 8,
                    ty: anon_ptr,
                },
            ],
            16,
            8,
            false,
        )
        .expect("da");
        let sig = tx
            .intern_type(TypeDef::FuncProto {
                ret: anon_ptr,
                params: vec![ParamDef {
                    name: None,
                    ty: u32_t,
                }],
                variadic: false,
                calling_conv: None,
            })
            .expect("sig");

        // Anonymous mutually recursive pair (A declared before B).
        let cyc_a = tx.declare_struct("");
        let cyc_b = tx.declare_struct("");
        let pa = tx
            .intern_type(TypeDef::Pointer {
                pointee: cyc_a,
                size: 8,
            })
            .expect("pa");
        let pb = tx
            .intern_type(TypeDef::Pointer {
                pointee: cyc_b,
                size: 8,
            })
            .expect("pb");
        tx.define_struct(
            cyc_a,
            vec![FieldDef {
                name: "b".to_string(),
                offset: 0,
                ty: pb,
            }],
            8,
            8,
            false,
        )
        .expect("dca");
        tx.define_struct(
            cyc_b,
            vec![FieldDef {
                name: "a".to_string(),
                offset: 0,
                ty: pa,
            }],
            8,
            8,
            false,
        )
        .expect("dcb");
        let sig_mut = tx
            .intern_type(TypeDef::FuncProto {
                ret: pa,
                params: vec![],
                variadic: false,
                calling_conv: None,
            })
            .expect("sm");

        let _f1 = tx
            .add_function(ram(0x1000), "next_anon", Some(8), Some(sig), p_user.clone())
            .expect("f1");
        let _f2 = tx
            .add_function(
                ram(0x1010),
                "get_mut_a",
                Some(8),
                Some(sig_mut),
                p_user.clone(),
            )
            .expect("f2");
        let _rev = tx.commit().expect("ca");
    }

    let mut db_b = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let (fb1, fb2, b_anon_id, b_cyc_a_id) = {
        let mut tx = db_b.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, 0x40).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                {
                    let mut v = vec![0x90u8; 0x40];
                    v[0..8].copy_from_slice(&code);
                    v[16..24].copy_from_slice(&code2);
                    v
                },
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        // Leading Bool filler shifts every sequential TypeId in `db_b`.
        let _filler = tx.intern_type(TypeDef::Bool).expect("bool");
        let u32_t = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("u32");
        let anon = tx.declare_struct("");
        let anon_ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: anon,
                size: 8,
            })
            .expect("ap");
        tx.define_struct(
            anon,
            vec![
                FieldDef {
                    name: "tag".to_string(),
                    offset: 0,
                    ty: u32_t,
                },
                FieldDef {
                    name: "next".to_string(),
                    offset: 8,
                    ty: anon_ptr,
                },
            ],
            16,
            8,
            false,
        )
        .expect("da");

        // Mutually recursive pair declared in REVERSE order (B before A)!
        let cyc_b = tx.declare_struct("");
        let cyc_a = tx.declare_struct("");
        let pb = tx
            .intern_type(TypeDef::Pointer {
                pointee: cyc_b,
                size: 8,
            })
            .expect("pb");
        let pa = tx
            .intern_type(TypeDef::Pointer {
                pointee: cyc_a,
                size: 8,
            })
            .expect("pa");
        tx.define_struct(
            cyc_b,
            vec![FieldDef {
                name: "a".to_string(),
                offset: 0,
                ty: pa,
            }],
            8,
            8,
            false,
        )
        .expect("dcb");
        tx.define_struct(
            cyc_a,
            vec![FieldDef {
                name: "b".to_string(),
                offset: 0,
                ty: pb,
            }],
            8,
            8,
            false,
        )
        .expect("dca");

        let f1 = tx
            .add_function(ram(0x2000), "sub_2000", Some(8), None, p_loader.clone())
            .expect("f1");
        let f2 = tx
            .add_function(ram(0x2010), "sub_2010", Some(8), None, p_loader.clone())
            .expect("f2");
        let _rev = tx.commit().expect("cb");
        (f1, f2, anon, cyc_a)
    };

    let va = db_a.view();
    let vb = db_b.view();
    let diff = diff_programs_bsim(&va, &vb, &BsimDiffOptions::default());
    let opts = MigrationOptions::default();
    let plan = plan_migration(&va, &vb, &diff, &opts);
    let rep = apply_migration(&va, &mut db_b, &plan, &opts).expect("apply");
    assert_eq!(rep.signatures_copied, 2);

    let v2 = db_b.view();
    let anon_struct_count = v2
        .types()
        .iter()
        .filter(|(_, d)| matches!(d, TypeDef::Struct { name, .. } if name.is_empty()))
        .count();
    assert_eq!(
        anon_struct_count, 3,
        "expected exactly the 3 existing anonymous recursive structs (0 duplicates)"
    );
    let s1 = v2.function(fb1).expect("f1").signature.expect("s1");
    let TypeDef::FuncProto { ret: r1, .. } = v2.get_type(s1).expect("p1") else {
        panic!("expected FuncProto");
    };
    assert_eq!(
        v2.get_type(*r1),
        Some(&TypeDef::Pointer {
            pointee: b_anon_id,
            size: 8
        })
    );
    let s2 = v2.function(fb2).expect("f2").signature.expect("s2");
    let TypeDef::FuncProto { ret: r2, .. } = v2.get_type(s2).expect("p2") else {
        panic!("expected FuncProto");
    };
    assert_eq!(
        v2.get_type(*r2),
        Some(&TypeDef::Pointer {
            pointee: b_cyc_a_id,
            size: 8
        })
    );
}
