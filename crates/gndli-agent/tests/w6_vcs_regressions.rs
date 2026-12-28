// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-6 VCS regression tests covering:
//! 1. Provenance kind-over-confidence ordering and no silent timestamp LWW on equal-rank ties.
//! 2. Additive conflict merging into `.gndli/conflicts.toml` + `resolve_conflict_custom`.
//! 3. Semantic conflict resolution during `rebase` (including descendant preservation).
//! 4. Deterministic content-derived RFC 9562 UUIDv8 `TypeUid`s (including recursive cycles and
//!    concurrent multi-user imports without duplication).
//! 5. `O((T + E) log T)` Kahn topological sort in shard layout import and WAL recovery (plus
//!    deterministic error on residual non-aggregate type cycles).
//! 6. Export/import of custom `spaces`, `relocations`, `context_paints`, and `call_fixups` (with
//!    backward compatibility when optional shard directories are absent).
//! 7. Cross-process advisory `.gndli/repo.lock` guard + atomic `index.redb` swap & no-reread
//!    digest parity.
//! 8. `diff_revisions` Layer 3/4 wiring (no stub note, `GONDELI_SLEIGH_DIR` / `PolicyDenied`).

#![forbid(unsafe_code)]
#![cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use gndli_agent::vcs::{
    ConflictChoice, JjProjectRepo, ProjectIndexCache, RevisionDiffOptions, ShardTree, TypeUidMap,
    VcsIdentity, export_program_to_dir, import_dir_to_program, merge_shard_trees, shard_bucket_hex,
};
use gndli_core::{
    AddrRange, Address, AddressSpaceId, AddressSpaceKind, AnalysisPolicy, ArchId, CallFixupRef,
    Confidence, ContextPaint, DEFAULT_RAM_SPACE, Endianness, FieldDef, FuncId, Function, Perms,
    ProgramDb, Provenance, ProvenanceKind, Relocation, Segment, SpaceInfo, SymbolKind, TargetId,
    TypeDef, TypeId,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TmpDir(PathBuf);

impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("gndli-w6vcs-{tag}-{}-{n}", std::process::id()));
        let _rm = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("mkdir");
        Self(p)
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _rm = fs::remove_dir_all(&self.0);
    }
}

fn prov(kind: ProvenanceKind, bps: u16, note: &str) -> Provenance {
    Provenance::new(kind, Confidence::new_clamped(bps), 1, note).expect("prov")
}

fn ram(off: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, off)
}

fn make_base_db() -> ProgramDb {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let p = prov(ProvenanceKind::Loader, 8_000, "loader");
    let mut tx = db.begin();
    tx.add_segment(
        Segment::new(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x100).expect("range"),
            Perms::RX,
            ".text",
            None,
            false,
            vec![0xc3u8; 0x100],
            p.clone(),
        )
        .expect("seg"),
    )
    .expect("add seg");
    for (id, off, name) in [
        (1u64, 0x1000u64, "sub_1000"),
        (2, 0x1020, "sub_1020"),
        (3, 0x1040, "sub_1040"),
    ] {
        tx.put_function(Function::new(FuncId(id), ram(off), name, p.clone()).with_size(Some(16)))
            .expect("fn");
    }
    let _rev = tx.commit().expect("commit");
    db
}

fn rename_fn(db: &mut ProgramDb, id: u64, name: &str, p: Provenance) {
    let mut f = db.view().function(FuncId(id)).expect("fn").clone();
    f.name = name.to_owned();
    f.provenance = p;
    let mut tx = db.begin();
    tx.put_function(f).expect("put fn");
    let _rev = tx.commit().expect("commit");
}

fn fn_shard_bytes(name: &str, kind: &str, bps: u16, ts_ms: u64) -> Vec<u8> {
    format!(
        "[\"s0:0000000000001000\"]\nid = 1\nname = \"{name}\"\n\n\
         [\"s0:0000000000001000\".provenance]\nkind = \"{kind}\"\nconfidence_bps = {bps}\ntimestamp_ms = {ts_ms}\n"
    )
    .into_bytes()
}

fn assert_uuid_v8(uid: &str) {
    let chars: Vec<char> = uid.chars().collect();
    assert_eq!(chars.len(), 36, "expected 36-char UUID, got `{uid}`");
    assert_eq!(chars[14], '8', "expected RFC 9562 version 8 in `{uid}`");
    assert!(
        matches!(chars[19], '8' | '9' | 'a' | 'b'),
        "expected RFC 9562 variant bits in `{uid}`"
    );
}

#[test]
fn merge_ranks_kind_over_confidence_and_never_lww_on_equal_rank() {
    let rel = "targets/ap/shards/functions/000.toml".to_owned();
    let run = |l: Vec<u8>, r: Vec<u8>| {
        let mut tb = ShardTree::new();
        let mut tl = ShardTree::new();
        let mut tr = ShardTree::new();
        let _pb = tb.insert(rel.clone(), fn_shard_bytes("orig", "Loader", 10_000, 1));
        let _pl = tl.insert(rel.clone(), l);
        let _pr = tr.insert(rel.clone(), r);
        merge_shard_trees(&tb, &tl, &tr).expect("merge")
    };

    // Low-confidence User beats max-confidence Agent (even with older timestamp).
    let out1 = run(
        fn_shard_bytes("human_pick", "User", 1_000, 10),
        fn_shard_bytes("agent_pick", "Agent", 10_000, 999_999),
    );
    assert!(out1.conflicts.is_empty(), "{:?}", out1.conflicts);
    assert!(String::from_utf8_lossy(&out1.merged[&rel]).contains("human_pick"));

    // Low-confidence Agent beats max-confidence StaticAnalysis.
    let out2 = run(
        fn_shard_bytes("static_pick", "StaticAnalysis", 10_000, 500),
        fn_shard_bytes("agent_pick", "Agent", 500, 1),
    );
    assert!(out2.conflicts.is_empty(), "{:?}", out2.conflicts);
    assert!(String::from_utf8_lossy(&out2.merged[&rel]).contains("agent_pick"));

    // Equal-rank human tie with DIFFERENT timestamps must emit a SemanticConflict (no LWW).
    let out3 = run(
        fn_shard_bytes("alice_name", "User", 9_000, 100),
        fn_shard_bytes("bob_name", "User", 9_000, 999_999),
    );
    assert_eq!(out3.conflicts.len(), 1, "expected conflict on User tie");

    // Equal-rank Agent tie with different timestamps also conflicts (no clock-dependent LWW).
    let out4 = run(
        fn_shard_bytes("agent_a", "Agent", 8_000, 10),
        fn_shard_bytes("agent_b", "Agent", 8_000, 20),
    );
    assert_eq!(out4.conflicts.len(), 1, "expected conflict on Agent tie");

    // Higher confidence still breaks ties within the same provenance kind.
    let out5 = run(
        fn_shard_bytes("alice_low", "User", 7_000, 500),
        fn_shard_bytes("bob_high", "User", 9_500, 10),
    );
    assert!(out5.conflicts.is_empty(), "{:?}", out5.conflicts);
    assert!(String::from_utf8_lossy(&out5.merged[&rel]).contains("bob_high"));

    // Unrecognized provenance kind fails closed into a conflict.
    let out6 = run(
        fn_shard_bytes("unknown_a", "Mystery", 9_999, 10),
        fn_shard_bytes("unknown_b", "Mystery", 1_000, 10),
    );
    assert_eq!(out6.conflicts.len(), 1);
}

#[test]
fn merge_preserves_and_deduplicates_prior_conflicts_and_custom_resolve() {
    let tmp = TmpDir::new("conflicts-merge");
    let tid = TargetId::new("ap").expect("tid");
    let mut repo = JjProjectRepo::init(&tmp.0, "soc", VcsIdentity::default()).expect("init");
    let base = repo
        .commit_target(&tid, &make_base_db(), None, "base")
        .expect("base");

    // Merge 1: conflict on sub_1000.
    let mut d1l = make_base_db();
    rename_fn(
        &mut d1l,
        1,
        "a_1000",
        prov(ProvenanceKind::User, 9_000, "a"),
    );
    let _c1l = repo.checkout(&base.commit_id).expect("co");
    let c1l = repo.commit_target(&tid, &d1l, None, "1l").expect("1l");

    let mut d1r = make_base_db();
    rename_fn(
        &mut d1r,
        1,
        "b_1000",
        prov(ProvenanceKind::User, 9_000, "b"),
    );
    let _c1r = repo.checkout(&base.commit_id).expect("co");
    let c1r = repo.commit_target(&tid, &d1r, None, "1r").expect("1r");

    let m1 = repo
        .merge_revs(&c1l.commit_id, &c1r.commit_id, "m1")
        .expect("m1");
    assert_eq!(m1.conflicts.len(), 1);
    let id_1000 = m1.conflicts[0].id.clone();

    // Merge 2: clean disjoint merge on sub_1040 must NOT erase prior conflict on sub_1000.
    let mut d2l = repo.load_target_db(&tid).expect("l").0;
    rename_fn(
        &mut d2l,
        3,
        "a_1040",
        prov(ProvenanceKind::User, 9_000, "a"),
    );
    let c2l = repo.commit_target(&tid, &d2l, None, "2l").expect("2l");
    let _co = repo.checkout(&m1.merge_commit.commit_id).expect("co");
    let c2r = repo
        .new_change(Some(&m1.merge_commit.commit_id), "2r noop")
        .expect("2r");
    let m2 = repo
        .merge_revs(&c2l.commit_id, &c2r.commit_id, "m2 clean")
        .expect("m2");
    assert!(m2.conflicts.is_empty());
    assert_eq!(repo.list_conflicts().expect("list").len(), 1);

    // Merge 3: conflict on sub_1020 accumulates alongside sub_1000 (2 total).
    let mut d3l = make_base_db();
    rename_fn(
        &mut d3l,
        2,
        "a_1020",
        prov(ProvenanceKind::User, 9_000, "a"),
    );
    let _co = repo.checkout(&base.commit_id).expect("co");
    let c3l = repo.commit_target(&tid, &d3l, None, "3l").expect("3l");
    let mut d3r = make_base_db();
    rename_fn(
        &mut d3r,
        2,
        "b_1020",
        prov(ProvenanceKind::User, 9_000, "b"),
    );
    let _co = repo.checkout(&base.commit_id).expect("co");
    let c3r = repo.commit_target(&tid, &d3r, None, "3r").expect("3r");
    let m3 = repo
        .merge_revs(&c3l.commit_id, &c3r.commit_id, "m3")
        .expect("m3");
    assert_eq!(m3.conflicts.len(), 1);
    let id_1020 = m3.conflicts[0].id.clone();
    assert_eq!(repo.list_conflicts().expect("list").len(), 2);

    // Merge 4: re-conflicting on sub_1000 deduplicates cleanly (still 2 total, fresher value).
    let mut d4r = make_base_db();
    rename_fn(
        &mut d4r,
        1,
        "c_1000_fresh",
        prov(ProvenanceKind::User, 9_000, "c"),
    );
    let _co = repo.checkout(&base.commit_id).expect("co");
    let c4r = repo.commit_target(&tid, &d4r, None, "4r").expect("4r");
    let _m4 = repo
        .merge_revs(&c1l.commit_id, &c4r.commit_id, "m4")
        .expect("m4");
    let all = repo.list_conflicts().expect("list");
    assert_eq!(all.len(), 2);
    let refreshed = all.iter().find(|c| c.id == id_1000).expect("1000");
    assert!(
        refreshed
            .right
            .as_deref()
            .unwrap_or("")
            .contains("c_1000_fresh")
    );

    // Resolve via `resolve_conflict_custom` and `resolve_conflict`.
    let custom = "id = 1\nspace = 0\nentry = \"0x1000\"\nname = \"agreed_1000\"\nsize = 16\n\
                  is_noreturn = false\nis_thunk = false\n\n\
                  [provenance]\nkind = \"User\"\nconfidence_bps = 10000\nrevision = 1\n\
                  source_note = \"manual\"\ntimestamp_ms = 42\n";
    let rem1 = repo
        .resolve_conflict_custom(&id_1000, custom)
        .expect("resolve custom");
    assert_eq!(rem1, 1);
    let (loaded, _) = repo.load_target_db(&tid).expect("load");
    assert_eq!(
        loaded.view().function_at(ram(0x1000)).expect("f1").name,
        "agreed_1000"
    );

    let rem2 = repo
        .resolve_conflict(&id_1020, &ConflictChoice::Ours)
        .expect("resolve 1020");
    assert_eq!(rem2, 0);
    assert!(repo.list_conflicts().expect("empty").is_empty());
    assert!(!tmp.0.join(".gndli/conflicts.toml").exists());
}

#[test]
fn rebase_resolves_tree_conflicts_semantically_without_bricking_repo() {
    let tmp = TmpDir::new("rebase-conflict");
    let tid = TargetId::new("ap").expect("tid");
    let mut repo = JjProjectRepo::init(&tmp.0, "soc", VcsIdentity::default()).expect("init");
    let base = repo
        .commit_target(&tid, &make_base_db(), None, "base")
        .expect("base");

    // Equal-rank conflict between dst and src on sub_1000, plus a descendant of src editing sub_1020.
    let mut dst_db = make_base_db();
    rename_fn(
        &mut dst_db,
        1,
        "dst_name",
        prov(ProvenanceKind::User, 9_500, "dst"),
    );
    let c_dst = repo.commit_target(&tid, &dst_db, None, "dst").expect("dst");

    let _co = repo.checkout(&base.commit_id).expect("co base");
    let mut src_db = make_base_db();
    rename_fn(
        &mut src_db,
        1,
        "src_name",
        prov(ProvenanceKind::User, 9_500, "src"),
    );
    let c_src = repo.commit_target(&tid, &src_db, None, "src").expect("src");

    let mut child_db = src_db;
    rename_fn(
        &mut child_db,
        2,
        "child_1020",
        prov(ProvenanceKind::User, 9_500, "child"),
    );
    let c_child = repo
        .commit_target(&tid, &child_db, None, "child")
        .expect("child");

    let rebased = repo
        .rebase(&c_src.commit_id, &c_dst.commit_id)
        .expect("rebase must resolve cleanly");
    assert_eq!(rebased.parents, vec![c_dst.commit_id.clone()]);

    // `@` stays completely readable by status, read_tree_files, diff_revs, and check_project.
    let st = repo.status().expect("status");
    assert_eq!(st.unresolved_conflicts, 1);
    let _tree = repo.read_tree_files("@").expect("read @");
    let _diff = repo
        .diff_revs(
            &base.commit_id,
            "@",
            AnalysisPolicy::no_decompile(),
            RevisionDiffOptions::default(),
            None,
        )
        .expect("diff @");
    let chk = repo.check_project().expect("check");
    assert!(chk.ok, "issues={:?}", chk.issues);

    // Rebased descendant (same change_id) is also readable as a resolved single-tree commit.
    let _child_tree = repo
        .read_tree_files(&c_child.change_id)
        .expect("rebased child tree readable");

    // Rebase where src (User 1000) beats dst (Agent 9999) resolves automatically with 0 new conflicts.
    let _co2 = repo.checkout(&base.commit_id).expect("co base 2");
    let mut agent_dst = make_base_db();
    rename_fn(
        &mut agent_dst,
        3,
        "agent_1040",
        prov(ProvenanceKind::Agent, 9_999, "bot"),
    );
    let c_agent = repo
        .commit_target(&tid, &agent_dst, None, "agent dst")
        .expect("agent dst");

    let _co3 = repo.checkout(&base.commit_id).expect("co base 3");
    let mut user_src = make_base_db();
    rename_fn(
        &mut user_src,
        3,
        "human_1040",
        prov(ProvenanceKind::User, 1_000, "alice"),
    );
    let c_user = repo
        .commit_target(&tid, &user_src, None, "user src")
        .expect("user src");

    let _reb2 = repo
        .rebase(&c_user.commit_id, &c_agent.commit_id)
        .expect("rebase 2");
    // Prior conflict count remains 1 (no new conflict added, prior preserved).
    assert_eq!(repo.list_conflicts().expect("list").len(), 1);
    let (loaded, _) = repo.load_target_db(&tid).expect("load");
    assert_eq!(
        loaded.view().function_at(ram(0x1040)).expect("f3").name,
        "human_1040"
    );
}

#[test]
fn type_uids_are_deterministic_v8_cycle_safe_and_deduplicate_concurrent_imports() {
    // Fallback without TypeStore is deterministic (no random UUIDv7).
    let mut m_a = TypeUidMap::default();
    let mut m_b = TypeUidMap::default();
    let fb_a = m_a.get_or_assign(TypeId(7));
    let fb_b = m_b.get_or_assign(TypeId(7));
    assert_eq!(fb_a, fb_b);
    assert_uuid_v8(&fb_a);

    // Self-referential and mutually recursive types at different numeric TypeIds match identically.
    let build_db = |extra_prefix: bool| -> ProgramDb {
        let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
        let mut tx = db.begin();
        if extra_prefix {
            let u8_t = tx
                .intern_type(TypeDef::Int {
                    bits: 8,
                    signed: false,
                })
                .expect("u8");
            let pad = tx.declare_struct("PaddingPrefix");
            tx.define_struct(
                pad,
                vec![FieldDef {
                    name: "b".to_owned(),
                    offset: 0,
                    ty: u8_t,
                }],
                1,
                1,
                false,
            )
            .expect("def pad");
        }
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
            .expect("node*");
        tx.define_struct(
            node,
            vec![
                FieldDef {
                    name: "val".to_owned(),
                    offset: 0,
                    ty: u32_t,
                },
                FieldDef {
                    name: "next".to_owned(),
                    offset: 8,
                    ty: node_ptr,
                },
            ],
            16,
            8,
            false,
        )
        .expect("def node");
        let a = tx.declare_struct("CycleA");
        let b = tx.declare_struct("CycleB");
        let a_ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: a,
                size: 8,
            })
            .expect("a*");
        let b_ptr = tx
            .intern_type(TypeDef::Pointer {
                pointee: b,
                size: 8,
            })
            .expect("b*");
        tx.define_struct(
            a,
            vec![FieldDef {
                name: "b".to_owned(),
                offset: 0,
                ty: b_ptr,
            }],
            8,
            8,
            false,
        )
        .expect("def a");
        tx.define_struct(
            b,
            vec![FieldDef {
                name: "a".to_owned(),
                offset: 0,
                ty: a_ptr,
            }],
            8,
            8,
            false,
        )
        .expect("def b");
        let _rev = tx.commit().expect("commit");
        db
    };

    let db1 = build_db(true);
    let db2 = build_db(false);
    let find_struct = |db: &ProgramDb, target: &str| -> TypeId {
        db.view()
            .types()
            .iter()
            .find_map(|(id, d)| {
                matches!(d, TypeDef::Struct { name, .. } if name == target).then_some(id)
            })
            .expect("struct")
    };
    for sname in ["Node", "CycleA", "CycleB"] {
        let id1 = find_struct(&db1, sname);
        let id2 = find_struct(&db2, sname);
        assert_ne!(id1, id2, "expected distinct local TypeIds for {sname}");
        let u1 = TypeUidMap::content_uid_for_type(id1, db1.view().types());
        let u2 = TypeUidMap::content_uid_for_type(id2, db2.view().types());
        assert_eq!(u1, u2, "UUIDv8 mismatch for recursive struct {sname}");
        assert_uuid_v8(&u1);
    }

    // Concurrent import of `Node` in two branches merges cleanly with zero duplication.
    let tmp = TmpDir::new("typeuid-merge");
    let tid = TargetId::new("ap").expect("tid");
    let mut repo = JjProjectRepo::init(&tmp.0, "soc", VcsIdentity::default()).expect("init");
    let empty = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let c0 = repo.commit_target(&tid, &empty, None, "base").expect("c0");
    let c1 = repo.commit_target(&tid, &db1, None, "alice").expect("c1");
    let _co = repo.checkout(&c0.commit_id).expect("co");
    let c2 = repo.commit_target(&tid, &db2, None, "bob").expect("c2");
    let merged = repo
        .merge_revs(&c1.commit_id, &c2.commit_id, "merge")
        .expect("merge");
    assert!(merged.conflicts.is_empty(), "{:?}", merged.conflicts);
    assert!(repo.check_project().expect("chk").ok);
    let (mdb, _) = repo.load_target_db(&tid).expect("load");
    let node_count = mdb
        .view()
        .types()
        .iter()
        .filter(|(_, d)| matches!(d, TypeDef::Struct { name, .. } if name == "Node"))
        .count();
    assert_eq!(node_count, 1, "Node struct was duplicated on merge");
}

#[test]
fn kahn_topo_sort_handles_deep_typedef_chain_and_rejects_cycles() {
    let tmp = TmpDir::new("kahn");
    let tid = TargetId::new("ap").expect("tid");
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    const CHAIN_LEN: usize = 1_500;
    {
        let mut tx = db.begin();
        let mut cur = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("u32");
        for i in 0..CHAIN_LEN {
            cur = tx
                .intern_type(TypeDef::Typedef {
                    name: format!("Alias_{i:04}"),
                    target: cur,
                })
                .expect("typedef");
        }
        let _rev = tx.commit().expect("commit");
    }

    let t0 = Instant::now();
    let _man = export_program_to_dir(&tmp.0, &tid, &db.view(), None, 100).expect("export");
    let (loaded, _) = import_dir_to_program(&tmp.0, &tid).expect("import");
    assert_eq!(loaded.view().types().len(), CHAIN_LEN + 1);
    assert!(
        t0.elapsed().as_secs() < 30,
        "deep typedef round-trip too slow: {:?}",
        t0.elapsed()
    );

    // WAL recovery also replays the full 1,500-typedef chain via Kahn topo sort.
    let wal_tmp = TmpDir::new("kahn-wal");
    let mut repo = JjProjectRepo::init(&wal_tmp.0, "wal", VcsIdentity::default()).expect("init");
    let _seq = repo.write_wal_only(&tid, &db).expect("wal");
    let rec = repo.recover_from_wal().expect("recover");
    assert_eq!(rec.recovered_targets, vec!["ap".to_owned()]);
    let (wdb, _) = repo.load_target_db(&tid).expect("wload");
    assert_eq!(wdb.view().types().len(), CHAIN_LEN + 1);

    // Inject a 2-node non-aggregate typedef cycle on disk and confirm deterministic rejection.
    let cyc_tmp = TmpDir::new("kahn-cycle");
    let empty = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let _m = export_program_to_dir(&cyc_tmp.0, &tid, &empty.view(), None, 1).expect("exp");
    let types_dir = cyc_tmp.0.join("targets/ap/shards/types");
    fs::create_dir_all(&types_dir).expect("mkdir types");
    let uid_a = "00000000-0000-8000-8000-00000000000a";
    let uid_b = "00000000-0000-8000-8000-00000000000b";
    let body = format!(
        "[\"{uid_a}\"]\nuid = \"{uid_a}\"\nname = \"CycA\"\n\
         [\"{uid_a}\".def]\nkind = \"typedef\"\nname = \"CycA\"\ntarget_uid = \"{uid_b}\"\n\n\
         [\"{uid_b}\"]\nuid = \"{uid_b}\"\nname = \"CycB\"\n\
         [\"{uid_b}\".def]\nkind = \"typedef\"\nname = \"CycB\"\ntarget_uid = \"{uid_a}\"\n"
    );
    fs::write(types_dir.join("000.toml"), body).expect("write cycle");
    let err = import_dir_to_program(&cyc_tmp.0, &tid).expect_err("cycle must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("unresolved or dangling type UID") && msg.contains(uid_a),
        "unexpected cycle error: {msg}"
    );
}

#[test]
fn extra_entities_round_trip_and_older_repos_remain_compatible() {
    let tmp = TmpDir::new("extra");
    let tid = TargetId::new("mcu").expect("tid");
    let mut repo = JjProjectRepo::init(&tmp.0, "mcu", VcsIdentity::default()).expect("init");

    // Default-only target does not emit `shards/spaces/`.
    let plain = make_base_db();
    let _c0 = repo.commit_target(&tid, &plain, None, "plain").expect("c0");
    assert!(!tmp.0.join("targets/mcu/shards/spaces").exists());

    // Populate custom space, relocation, context paint, and call fixup.
    let mut db = ProgramDb::new(ArchId::Arm, Endianness::Little);
    let p = prov(ProvenanceKind::User, 9_500, "analyst");
    let mmio_id = AddressSpaceId(2);
    let mmio_space = SpaceInfo::new(mmio_id, "mmio", AddressSpaceKind::Other, 4, 1, false, false)
        .expect("space");
    let expected_sym;
    {
        let mut tx = db.begin();
        tx.add_space(mmio_space.clone()).expect("add space");
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x0800_0000, 0x100).expect("r"),
                Perms::RX,
                ".text",
                None,
                false,
                vec![0x70, 0x47, 0x00, 0xbf],
                p.clone(),
            )
            .expect("seg"),
        )
        .expect("add seg");
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(mmio_id, 0x4000_0000, 0x1000).expect("r"),
                Perms::RW,
                "UART0",
                None,
                true,
                Vec::new(),
                p.clone(),
            )
            .expect("mmio seg"),
        )
        .expect("add mmio seg");
        expected_sym = tx
            .add_symbol(
                "uart_tx",
                Address::new(mmio_id, 0x4000_0004),
                4,
                SymbolKind::Data,
                None,
                p.clone(),
            )
            .expect("sym");
        tx.put_relocation(Relocation {
            addr: ram(0x0800_0010),
            size: 4,
            kind: "R_ARM_ABS32".to_owned(),
            target_symbol: Some(expected_sym),
            target_addr: Some(Address::new(mmio_id, 0x4000_0004)),
            addend: -4,
            provenance: p.clone(),
        })
        .expect("reloc");
        tx.put_context_paint(ContextPaint {
            range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x0800_0000, 0x40).expect("cr"),
            mask: [1, 0, 0, 0],
            value: [1, 0, 0, 0],
            provenance: p.clone(),
        })
        .expect("paint");
        tx.put_call_fixup(CallFixupRef {
            target: ram(0x0800_0080),
            fixup_name: "memcpy_stub".to_owned(),
            provenance: p.clone(),
        })
        .expect("fixup");
        let _rev = tx.commit().expect("commit");
    }

    let _c1 = repo.commit_target(&tid, &db, None, "full").expect("c1");
    assert!(repo.check_project().expect("chk").ok);
    let (loaded, _) = repo.load_target_db(&tid).expect("load");
    let lv = loaded.view();
    assert_eq!(lv.spaces().get(&mmio_id), Some(&mmio_space));
    let relocs: Vec<_> = lv.relocations().cloned().collect();
    assert_eq!(relocs.len(), 1);
    assert_eq!(relocs[0].kind, "R_ARM_ABS32");
    assert_eq!(relocs[0].target_symbol, Some(expected_sym));
    assert_eq!(
        relocs[0].target_addr,
        Some(Address::new(mmio_id, 0x4000_0004))
    );
    assert_eq!(relocs[0].addend, -4);
    let paints: Vec<_> = lv.context_paints().cloned().collect();
    assert_eq!(paints.len(), 1);
    assert_eq!(paints[0].mask, [1, 0, 0, 0]);
    assert_eq!(paints[0].value, [1, 0, 0, 0]);
    let fixups: Vec<_> = lv.call_fixups().cloned().collect();
    assert_eq!(fixups.len(), 1);
    assert_eq!(fixups[0].fixup_name, "memcpy_stub");

    // Backward compatibility: removing optional shard dirs leaves older default-RAM repo readable.
    let compat_tmp = TmpDir::new("compat");
    let _m = export_program_to_dir(&compat_tmp.0, &tid, &plain.view(), None, 1).expect("exp");
    for kind in ["spaces", "relocations", "context_paints", "call_fixups"] {
        let dir = compat_tmp.0.join("targets/mcu/shards").join(kind);
        if dir.exists() {
            fs::remove_dir_all(&dir).expect("rm");
        }
    }
    let (compat_db, _) = import_dir_to_program(&compat_tmp.0, &tid).expect("compat import");
    assert!(compat_db.view().spaces().contains_key(&DEFAULT_RAM_SPACE));
    assert_eq!(compat_db.view().relocations().count(), 0);
    assert_eq!(compat_db.view().context_paints().count(), 0);
    assert_eq!(compat_db.view().call_fixups().count(), 0);
}

#[test]
fn advisory_repo_lock_serializes_writers_and_index_rebuild_is_atomic() {
    let tmp = TmpDir::new("lock-idx");
    let repo = JjProjectRepo::init(&tmp.0, "lock", VcsIdentity::default()).expect("init");
    let lock_path = tmp.0.join(".gndli/repo.lock");
    assert!(lock_path.is_file());

    // Hold `.gndli/repo.lock` on the main thread; another handle's mutating call blocks until drop.
    let held = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&lock_path)
        .expect("open lock");
    held.lock().expect("lock");
    let done = Arc::new(AtomicBool::new(false));
    let done_bg = Arc::clone(&done);
    let root_bg = tmp.0.clone();
    let handle = thread::spawn(move || {
        let mut r2 = JjProjectRepo::open(&root_bg, VcsIdentity::default()).expect("open2");
        r2.set_bookmark("after-lock", None).expect("set_bookmark");
        done_bg.store(true, Ordering::SeqCst);
    });
    thread::sleep(Duration::from_millis(50));
    assert!(
        !done.load(Ordering::SeqCst),
        "writer bypassed advisory .gndli/repo.lock"
    );
    held.unlock().expect("unlock");
    drop(held);
    handle.join().expect("join");
    assert!(done.load(Ordering::SeqCst));

    let refreshed = JjProjectRepo::open(&tmp.0, VcsIdentity::default()).expect("reopen");
    assert!(
        refreshed
            .list_bookmarks()
            .iter()
            .any(|b| b.name == "after-lock")
    );
    drop(repo);

    // Atomic `index.redb` rebuild & no-reread canonical digest parity.
    let idx_dir = tmp.0.join("idx");
    let idx_path = idx_dir.join("index.redb");
    let cache = ProjectIndexCache::new(&idx_path);
    let mut good_tree: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let bkt = shard_bucket_hex("s0:0000000000001000");
    let _p = good_tree.insert(
        format!("targets/ap/shards/functions/{bkt}.toml"),
        fn_shard_bytes("valid_fn", "User", 9_000, 10),
    );
    let stats1 = cache
        .rebuild_from_tree(&good_tree, "deadbeef")
        .expect("rebuild 1");
    assert_eq!(stats1.digest_hex, cache.canonical_digest().expect("digest"));

    // Failed rebuild on malformed shard must preserve previous `index.redb` untouched.
    let mut bad_tree = good_tree;
    let _pb = bad_tree.insert(
        format!("targets/ap/shards/functions/{bkt}.toml"),
        b"{{{not valid toml".to_vec(),
    );
    assert!(cache.rebuild_from_tree(&bad_tree, "cafebabe").is_err());
    assert_eq!(
        cache.canonical_digest().expect("still valid"),
        stats1.digest_hex
    );
    assert_eq!(
        cache.head_commit().expect("head").as_deref(),
        Some("deadbeef")
    );

    // No stray sibling temp files left behind.
    let leftovers: Vec<_> = fs::read_dir(&idx_dir)
        .expect("readdir")
        .map(|e| e.expect("dirent"))
        .filter(|e| e.file_name().to_string_lossy().contains(".gndli-tmp-"))
        .collect();
    assert!(leftovers.is_empty(), "leftover tmp files: {leftovers:?}");

    #[cfg(unix)]
    {
        let target = tmp.0.join("decoy");
        fs::write(&target, b"x").expect("decoy");
        fs::remove_file(&lock_path).expect("rm lock");
        std::os::unix::fs::symlink(&target, &lock_path).expect("symlink lock");
        let mut r_sym = JjProjectRepo::open(&tmp.0, VcsIdentity::default()).expect("open sym");
        assert!(r_sym.set_bookmark("should-fail", None).is_err());

        let sym_idx = idx_dir.join("sym.redb");
        std::os::unix::fs::symlink(&target, &sym_idx).expect("symlink idx");
        let sym_cache = ProjectIndexCache::new(&sym_idx);
        assert!(sym_cache.rebuild_from_tree(&BTreeMap::new(), "0").is_err());
    }
}

#[test]
fn diff_revisions_wires_layer3_4_and_removes_stub_note() {
    let tmp = TmpDir::new("diff");
    let tid = TargetId::new("ap").expect("tid");
    let mut repo = JjProjectRepo::init(&tmp.0, "soc", VcsIdentity::default()).expect("init");
    let mut db = make_base_db();
    let c1 = repo.commit_target(&tid, &db, None, "v1").expect("c1");
    rename_fn(
        &mut db,
        1,
        "renamed_fn",
        prov(ProvenanceKind::User, 9_500, "u"),
    );
    let c2 = repo.commit_target(&tid, &db, None, "v2").expect("c2");

    // Nonexistent explicit sleigh_dir: Layer 1/2 still succeed and Layer 3/4 reports load error
    // (NOT the old stub message).
    let missing = tmp.0.join("no-such-sleigh");
    let diff = repo
        .diff_revs(
            &c1.commit_id,
            &c2.commit_id,
            AnalysisPolicy::no_decompile(),
            RevisionDiffOptions {
                include_ir: true,
                include_c: false,
                include_rs: false,
            },
            Some(&missing),
        )
        .expect("diff-rev --ir");
    assert_eq!(diff.layer2.len(), 1);
    assert!(
        diff.notes.iter().any(|n| n.contains("failed to load ISA")),
        "expected ISA load note, got {:?}",
        diff.notes
    );
    assert!(
        !diff
            .notes
            .iter()
            .any(|n| n.contains("requires live loaded sessions")),
        "old stub note still present: {:?}",
        diff.notes
    );

    // `include_c` under `--no-decompile` is rejected upfront even when sleigh_dir is missing.
    let denied = repo.diff_revs(
        &c1.commit_id,
        &c2.commit_id,
        AnalysisPolicy::no_decompile(),
        RevisionDiffOptions {
            include_ir: false,
            include_c: true,
            include_rs: false,
        },
        Some(&missing),
    );
    assert!(denied.is_err());

    // `sleigh_dir = None` never emits the old stub note; when neither env var is set it names
    // `GONDELI_SLEIGH_DIR`.
    let diff_env = repo
        .diff_revs(
            &c1.commit_id,
            &c2.commit_id,
            AnalysisPolicy::no_decompile(),
            RevisionDiffOptions {
                include_ir: true,
                include_c: false,
                include_rs: false,
            },
            None,
        )
        .expect("diff-rev env");
    assert!(
        !diff_env
            .notes
            .iter()
            .any(|n| n.contains("requires live loaded sessions")),
        "old stub note still present: {:?}",
        diff_env.notes
    );
    let env_set = std::env::var_os("GONDELI_SLEIGH_DIR")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("GONDELI_GHIDRA_SLA_DIR").filter(|v| !v.is_empty()))
        .is_some();
    if !env_set {
        assert!(
            diff_env
                .notes
                .iter()
                .any(|n| n.contains("GONDELI_SLEIGH_DIR")),
            "expected GONDELI_SLEIGH_DIR hint, got {:?}",
            diff_env.notes
        );
    }
}

#[test]
fn concurrent_open_handles_reload_under_lock_without_clobbering() {
    let tmp = TmpDir::new("reload_lock");
    let dir = tmp.0.as_path();
    let _init = JjProjectRepo::init(dir, "demo".to_string(), VcsIdentity::default()).expect("init");
    let mut repo_a = JjProjectRepo::open(
        dir,
        VcsIdentity {
            name: "alice".to_string(),
            email: "alice@example.invalid".to_string(),
        },
    )
    .expect("open a");
    let mut repo_b = JjProjectRepo::open(
        dir,
        VcsIdentity {
            name: "bob".to_string(),
            email: "bob@example.invalid".to_string(),
        },
    )
    .expect("open b");

    let t1 = TargetId::new("t1").expect("t1");
    let t2 = TargetId::new("t2").expect("t2");
    let db1 = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let db2 = ProgramDb::new(ArchId::X86_64, Endianness::Little);

    let ca = repo_a
        .commit_target(&t1, &db1, None, "alice-t1")
        .expect("commit a");
    let cb = repo_b
        .commit_target(&t2, &db2, None, "bob-t2")
        .expect("commit b");
    assert_ne!(ca.commit_id, cb.commit_id);

    // Reloading on repo_b must have placed cb cleanly after ca, preserving both targets.
    let fresh = JjProjectRepo::open(dir, VcsIdentity::default()).expect("open fresh");
    let st = fresh.status().expect("status");
    assert_eq!(st.head_commit, cb.commit_id);
    assert!(st.targets.contains(&"t1".to_string()), "st={st:?}");
    assert!(st.targets.contains(&"t2".to_string()), "st={st:?}");
    let log = fresh.log(10).expect("log");
    assert!(
        log.iter().any(|c| c.commit_id == ca.commit_id),
        "alice commit missing from log: {log:?}"
    );
    assert!(
        log.iter().any(|c| c.commit_id == cb.commit_id),
        "bob commit missing from log: {log:?}"
    );
}
