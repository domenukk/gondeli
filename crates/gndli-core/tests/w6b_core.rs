// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-6B regression tests for `gndli-core`: `TargetId::FromStr`, secondary indices,
//! `annotations_at` range lookup, hash-indexed `TypeStore`, and `FileWal` hardening.

use std::str::FromStr;

use gndli_core::{
    Address, Annotation, ArchId, DEFAULT_RAM_SPACE, Endianness, FileWal, FuncId, MemoryWal,
    ProgramDb, ProgramError, Provenance, ProvenanceKind, Symbol, SymbolId, SymbolKind, TargetId,
    TypeDef, TypeId, TypeStore, WAL_MAGIC, WAL_VERSION, WalRecord, WalSink, decode_wal_stream,
    decode_wal_stream_prefix, encode_wal_record,
};

fn ram(offset: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, offset)
}

fn prov(src: &str) -> Provenance {
    Provenance::certain(ProvenanceKind::User, src)
}

#[test]
fn target_id_from_str_and_try_from_parity() {
    let parsed = TargetId::from_str("ap-bl31").expect("from_str");
    let via_parse: TargetId = "ap-bl31".parse().expect("parse");
    let via_try = TargetId::try_from("ap-bl31").expect("try_from");
    assert_eq!(parsed, via_parse);
    assert_eq!(parsed, via_try);
    assert!(matches!(
        "../escape".parse::<TargetId>(),
        Err(ProgramError::InvalidTargetId(_))
    ));
    assert!(matches!(
        "".parse::<TargetId>(),
        Err(ProgramError::InvalidTargetId(_))
    ));
}

#[test]
fn program_view_secondary_indices_and_annotations_range() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let digest_before_lookup = db.revision();
    let v0 = db.view();
    assert!(v0.symbols_at(ram(0x1000)).is_empty());
    assert!(v0.symbols_by_name("foo").is_empty());
    assert!(v0.function_at(ram(0x2000)).is_none());
    assert!(v0.function_by_name("main").is_none());
    assert!(v0.annotations_at(ram(0x3000)).is_empty());

    let (s1, s2, s3, f1, f2) = {
        let mut tx = db.begin();
        let s1 = tx
            .add_symbol("foo", ram(0x1000), 4, SymbolKind::Label, None, prov("t"))
            .expect("s1");
        let s2 = tx
            .add_symbol("foo", ram(0x1000), 4, SymbolKind::Label, None, prov("t"))
            .expect("s2");
        let s3 = tx
            .add_symbol("bar", ram(0x1000), 4, SymbolKind::Label, None, prov("t"))
            .expect("s3");
        let f1 = tx
            .add_function(ram(0x2000), "main", Some(16), None, prov("t"))
            .expect("f1");
        let f2 = tx
            .add_function(ram(0x2000), "main", Some(16), None, prov("t"))
            .expect("f2");
        for i in 0..32u64 {
            tx.put_annotation(Annotation {
                addr: ram(0x3000 + i * 8),
                key: format!("k{i}"),
                text: format!("v{i}"),
                provenance: prov("t"),
            })
            .expect("ann");
        }
        tx.put_annotation(Annotation {
            addr: ram(0x3000 + 5 * 8),
            key: String::new(),
            text: "empty-key".to_string(),
            provenance: prov("t"),
        })
        .expect("ann empty key");
        tx.put_annotation(Annotation {
            addr: ram(0x3000 + 5 * 8),
            key: "z".to_string(),
            text: "last".to_string(),
            provenance: prov("t"),
        })
        .expect("ann z");
        let _rev = tx.commit().expect("commit");
        (s1, s2, s3, f1, f2)
    };
    assert_ne!(db.revision(), digest_before_lookup);

    let v1 = db.view();
    assert_eq!(
        v1.symbols_at(ram(0x1000))
            .iter()
            .map(|s| s.id)
            .collect::<Vec<_>>(),
        vec![s1, s2, s3]
    );
    assert_eq!(
        v1.symbols_by_name("foo")
            .iter()
            .map(|s| s.id)
            .collect::<Vec<_>>(),
        vec![s1, s2]
    );
    assert_eq!(v1.function_at(ram(0x2000)).map(|f| f.id), Some(f1));
    assert_eq!(v1.function_by_name("main").map(|f| f.id), Some(f1));
    assert_eq!(
        v1.annotations_at(ram(0x3000 + 5 * 8))
            .iter()
            .map(|a| a.key.as_str())
            .collect::<Vec<_>>(),
        vec!["", "k5", "z"]
    );
    assert!(v1.annotations_at(ram(0x3000 + 5 * 8 + 1)).is_empty());

    // Update symbol in place (rename + move) and remove f1; v1 must remain isolated.
    {
        let mut tx = db.begin();
        tx.put_symbol(Symbol {
            id: s1,
            name: "baz".to_string(),
            addr: ram(0x1004),
            size: 8,
            kind: SymbolKind::Data,
            ty: None,
            provenance: prov("t"),
        })
        .expect("move s1");
        let _removed_sym = tx.remove_symbol(s2).expect("rm s2");
        let _removed_fn = tx.remove_function(f1).expect("rm f1");
        let _rev = tx.commit().expect("commit 2");
    }
    assert_eq!(v1.symbols_by_name("foo").len(), 2);
    assert_eq!(v1.function_at(ram(0x2000)).map(|f| f.id), Some(f1));

    let v2 = db.view();
    assert!(v2.symbols_by_name("foo").is_empty());
    assert_eq!(
        v2.symbols_at(ram(0x1000))
            .iter()
            .map(|s| s.id)
            .collect::<Vec<_>>(),
        vec![s3]
    );
    assert_eq!(
        v2.symbols_at(ram(0x1004))
            .iter()
            .map(|s| s.id)
            .collect::<Vec<_>>(),
        vec![s1]
    );
    assert_eq!(
        v2.symbols_by_name("baz")
            .iter()
            .map(|s| s.id)
            .collect::<Vec<_>>(),
        vec![s1]
    );
    assert_eq!(v2.function_at(ram(0x2000)).map(|f| f.id), Some(f2));
    assert_eq!(v2.function_by_name("main").map(|f| f.id), Some(f2));

    // Rolled-back transaction must not mutate indices.
    {
        let mut tx = db.begin();
        let _ghost_sym = tx
            .add_symbol("ghost", ram(0x9000), 1, SymbolKind::Label, None, prov("t"))
            .expect("ghost");
        let _ghost_fn = tx
            .add_function(ram(0x9000), "ghost_fn", None, None, prov("t"))
            .expect("ghost_fn");
    }
    assert!(db.view().symbols_by_name("ghost").is_empty());
    assert!(db.view().function_by_name("ghost_fn").is_none());

    // WAL replay rebuilds indices identically.
    let wal_bytes = {
        let mut wdb =
            ProgramDb::with_wal(ArchId::X86_64, Endianness::Little, MemoryWal::new()).expect("wdb");
        {
            let mut tx = wdb.begin();
            let _sym_id = tx
                .add_symbol("sym", ram(0x400), 4, SymbolKind::Label, None, prov("t"))
                .expect("sym");
            let _fn_id = tx
                .add_function(ram(0x500), "fn_a", None, None, prov("t"))
                .expect("fn_a");
            let _rev = tx.commit().expect("c");
        }
        wdb.into_wal()
            .expect("wal")
            .replay()
            .expect("replay")
            .into_iter()
            .flat_map(|r| encode_wal_record(&r).expect("enc"))
            .collect::<Vec<u8>>()
    };
    let replayed = ProgramDb::with_wal(
        ArchId::X86_64,
        Endianness::Little,
        MemoryWal::from_raw_bytes(wal_bytes),
    )
    .expect("replayed");
    assert_eq!(replayed.view().symbols_by_name("sym")[0].id, SymbolId(1));
    assert_eq!(
        replayed.view().function_by_name("fn_a").map(|f| f.id),
        Some(FuncId(1))
    );
}

#[test]
fn type_store_hash_index_dedup_duplicate_define_and_remove() {
    let mut ts = TypeStore::new();
    let mut ids = Vec::new();
    for bits in 1..=256u32 {
        let (id, is_new) = ts
            .intern_with_status(TypeDef::Int { bits, signed: true })
            .expect("intern");
        assert!(is_new);
        ids.push(id);
    }
    // Re-interning hits existing IDs without duplicating.
    let fork = ts.fork();
    for (idx, &expected) in ids.iter().enumerate() {
        let bits = (idx + 1) as u32;
        let (got, is_new) = ts
            .intern_with_status(TypeDef::Int { bits, signed: true })
            .expect("re-intern");
        assert_eq!(got, expected);
        assert!(!is_new);
    }
    assert!(ts.ptr_eq(&fork));

    // Opaque forward declarations do not collide; finalizing both to the same struct keeps
    // the smallest TypeId indexed and preserves the second when the first is removed.
    let o1 = ts.declare_struct("Dup");
    let o2 = ts.declare_struct("Dup");
    assert_ne!(o1, o2);
    let _def1 = ts.define_struct(o1, vec![], 0, 1, false).expect("def o1");
    let _def2 = ts.define_struct(o2, vec![], 0, 1, false).expect("def o2");
    let dup_def = TypeDef::Struct {
        name: "Dup".to_string(),
        fields: vec![],
        size: 0,
        align: 1,
        is_packed: false,
    };
    assert_eq!(ts.intern(dup_def.clone()).expect("intern dup"), o1);
    let _rm1 = ts.remove(o1).expect("rm o1");
    assert_eq!(ts.intern(dup_def.clone()).expect("intern dup 2"), o2);
    ts.remove_group(&[o2]).expect("rm group");
    let o3 = ts.intern(dup_def).expect("intern dup 3");
    assert_ne!(o3, o1);
    assert_ne!(o3, o2);
    assert!(o3 != TypeId(0));
}

#[test]
fn file_wal_symlink_size_cap_and_truncate_bounds() {
    let dir = std::env::temp_dir().join(format!("gndli-core-w6b-wal-{}", std::process::id()));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("cleanup dir");
    }
    std::fs::create_dir_all(&dir).expect("mkdir");
    let real_path = dir.join("real.wal");
    let mut wal = FileWal::open(&real_path).expect("open");
    let rec = WalRecord {
        seq: 1,
        parent_digest: [0u8; 32],
        new_digest: [7u8; 32],
        ops: vec![],
    };
    wal.append(&rec).expect("append");
    let valid_len = std::fs::metadata(&real_path).expect("meta").len();
    assert!(valid_len > 0);

    // Reject truncate_to beyond current file length.
    let err_trunc = wal
        .truncate_to(valid_len + 1)
        .expect_err("truncate past eof");
    assert!(matches!(err_trunc, ProgramError::WalCodec(_)));
    assert_eq!(
        std::fs::metadata(&real_path).expect("meta").len(),
        valid_len
    );

    // Truncate to exact length succeeds.
    wal.truncate_to(valid_len).expect("truncate exact");
    assert_eq!(wal.replay().expect("replay").len(), 1);

    // Size cap rejects oversized WAL file on replay and replay_prefix.
    let capped = FileWal::open_with_max_bytes(&real_path, valid_len - 1).expect("open capped");
    assert!(matches!(capped.replay(), Err(ProgramError::WalCodec(_))));
    assert!(matches!(
        capped.replay_prefix(),
        Err(ProgramError::WalCodec(_))
    ));

    // Directory path rejected.
    assert!(matches!(FileWal::open(&dir), Err(ProgramError::Io(_))));

    #[cfg(unix)]
    {
        let link_path = dir.join("link.wal");
        std::os::unix::fs::symlink(&real_path, &link_path).expect("symlink");
        assert!(matches!(
            FileWal::open(&link_path),
            Err(ProgramError::Io(_))
        ));
    }

    // Deduplicated decode_wal_stream vs decode_wal_stream_prefix semantics.
    let mut raw = encode_wal_record(&rec).expect("enc");
    raw.extend_from_slice(&WAL_MAGIC[..2]);
    assert!(matches!(
        decode_wal_stream(&raw),
        Err(ProgramError::WalTruncated { .. })
    ));
    let prefix = decode_wal_stream_prefix(&raw).expect("prefix");
    assert_eq!(prefix.records.len(), 1);
    assert!(prefix.truncated_tail);
    let bad_ver = [
        WAL_MAGIC[0],
        WAL_MAGIC[1],
        WAL_MAGIC[2],
        WAL_MAGIC[3],
        (WAL_VERSION + 1) as u8,
        0,
    ];
    assert!(matches!(
        decode_wal_stream_prefix(&bad_ver),
        Err(ProgramError::WalCorruption { .. })
    ));

    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("cleanup dir");
    }
}
