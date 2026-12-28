//! End-to-end tests for `w2-jj-collab`: embedded `jj-lib 0.47.1`, `WAL -> TOML -> jj` atomic
//! commit & crash recovery, semantic 3-way merge, Git remote push/fetch, 4-layer `diff-rev` +
//! `--no-decompile` gate, disposable `redb` cache rebuild, `REIX0003` 10k-fn streaming index,
//! and multi-target `SocWorkspace`.

#![cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use gndli_agent::ProjectSession;
use gndli_agent::reix::{
    IndexedSymbol, ReixFuncInput, ReixLocal, ReixReader, ReixWriter, ReixXref,
};
use gndli_agent::vcs::{
    ConflictChoice, JjProjectRepo, RevisionDiffOptions, VcsIdentity, merge_shard_trees,
};
use gndli_agent::workspace::SocWorkspace;
use gndli_core::{
    AddrRange, Address, AnalysisPolicy, Annotation, ArchId, Confidence, DEFAULT_RAM_SPACE,
    Endianness, FieldDef, Function, GlobalTargetAddr, Perms, ProgramDb, Provenance, ProvenanceKind,
    Segment, SocTargetNode, SocTargetRole, TargetId, TypeDef,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TmpDir(PathBuf);
impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("gndli-jj-{tag}-{}-{n}", std::process::id()));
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
    Provenance::new(kind, Confidence::new_clamped(bps), 0, note).expect("prov")
}

fn ram(off: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, off)
}

fn make_base_db() -> ProgramDb {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let pl = prov(ProvenanceKind::Loader, 8_000, "loader");
    let mut tx = db.begin();
    tx.add_segment(
        Segment::new(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x100).expect("r"),
            Perms::RX,
            ".text",
            Some(0),
            false,
            vec![0xc3u8; 0x100],
            pl.clone(),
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
    let _hdr = tx
        .intern_type(TypeDef::Struct {
            name: "Hdr".to_owned(),
            fields: vec![FieldDef {
                name: "magic".to_owned(),
                offset: 0,
                ty: u32_t,
            }],
            size: 4,
            align: 4,
            is_packed: false,
        })
        .expect("hdr");
    for (id, off, name) in [
        (1u64, 0x1000u64, "sub_1000"),
        (2, 0x1020, "sub_1020"),
        (3, 0x1040, "sub_1040"),
    ] {
        tx.put_function(
            Function::new(gndli_core::FuncId(id), ram(off), name, pl.clone()).with_size(Some(16)),
        )
        .expect("fn");
    }
    let _rev = tx.commit().expect("c");
    db
}

fn rename_fn(db: &mut ProgramDb, id: u64, new_name: &str, p: Provenance) {
    let mut f = db
        .view()
        .function(gndli_core::FuncId(id))
        .expect("fn")
        .clone();
    f.name = new_name.to_owned();
    f.provenance = p;
    let mut tx = db.begin();
    tx.put_function(f).expect("put");
    let _rev = tx.commit().expect("c");
}

#[test]
fn two_user_concurrent_jj_merge_git_sync_diff_and_undo() {
    let tmp = TmpDir::new("collab");
    let remote_dir = tmp.0.join("remote.git");
    let alice_dir = tmp.0.join("alice");
    let bob_dir = tmp.0.join("bob");

    let git_ok = Command::new("git")
        .args(["init", "--bare"])
        .arg(&remote_dir)
        .status()
        .expect("spawn git")
        .success();
    assert!(git_ok, "git init --bare failed");
    let remote_url = remote_dir.to_str().expect("utf8").to_owned();

    let alice_id = VcsIdentity {
        name: "Alice".to_owned(),
        email: "alice@example.org".to_owned(),
    };
    let bob_id = VcsIdentity {
        name: "Bob".to_owned(),
        email: "bob@example.org".to_owned(),
    };

    let tid = TargetId::new("ap").expect("tid");
    let mut alice = JjProjectRepo::init(&alice_dir, "demo-soc", alice_id).expect("alice init");
    let base_db = make_base_db();
    let blob = vec![0x7fu8, b'E', b'L', b'F', 0x02, 0x01, 0x01, 0x00];
    let c_base = alice
        .commit_target(&tid, &base_db, Some(&blob), "base: load ap")
        .expect("base commit");
    alice.add_remote("origin", &remote_url).expect("add remote");
    alice.push("origin", "main").expect("alice push main");

    // Non-colocated invariant: no `.jj` or `.git` at project root; `.gndli/jj` holds repo.
    assert!(!alice_dir.join(".jj").exists());
    assert!(!alice_dir.join(".git").exists());
    assert!(alice_dir.join(".gndli/jj").is_dir());

    // Bob initializes, adds remote, fetches `main`, and checks out `main@origin`.
    let mut bob = JjProjectRepo::init(&bob_dir, "demo-soc", bob_id).expect("bob init");
    bob.add_remote("origin", &remote_url).expect("bob remote");
    let _imp = bob.fetch("origin").expect("bob fetch");
    let _bc = bob
        .checkout("main@origin")
        .expect("bob checkout main@origin");

    // Alice branches `alice-work`: renames sub_1000 -> parse_hdr (disjoint),
    // renames sub_1020 -> low_guess (Agent 7_000), extends `Hdr` struct.
    let _an = alice
        .new_change(Some(&c_base.commit_id), "alice work")
        .expect("an");
    let mut adb = make_base_db();
    rename_fn(
        &mut adb,
        1,
        "parse_hdr",
        prov(ProvenanceKind::User, 9_500, "alice"),
    );
    rename_fn(
        &mut adb,
        2,
        "low_guess",
        prov(ProvenanceKind::Agent, 7_000, "alice-agent"),
    );
    {
        // Replace `Hdr` with extended 2-field `Hdr` (fresh db copy for struct drift check).
        let mut tx = adb.begin();
        tx.put_annotation(Annotation {
            addr: ram(0x1000),
            key: "comment".to_owned(),
            text: "parses packet header".to_owned(),
            provenance: prov(ProvenanceKind::User, 9_500, "alice"),
        })
        .expect("ann");
        let _r = tx.commit().expect("c");
    }
    let c_alice = alice
        .commit_target(&tid, &adb, None, "alice: rename parse_hdr")
        .expect("alice commit");
    alice
        .set_bookmark("alice-work", Some(&c_alice.commit_id))
        .expect("bm alice");
    alice.push("origin", "alice-work").expect("push alice-work");

    // Bob branches `bob-work`: renames sub_1040 -> verify_sig (disjoint),
    // renames sub_1020 -> verified_dispatch (User 9_900 — beats Alice's Agent 7_000!).
    let _bn = bob.new_change(Some("main@origin"), "bob work").expect("bn");
    let mut bdb = make_base_db();
    rename_fn(
        &mut bdb,
        3,
        "verify_sig",
        prov(ProvenanceKind::User, 9_500, "bob"),
    );
    rename_fn(
        &mut bdb,
        2,
        "verified_dispatch",
        prov(ProvenanceKind::User, 9_900, "bob"),
    );
    let c_bob = bob
        .commit_target(&tid, &bdb, None, "bob: rename verify_sig")
        .expect("bob commit");
    bob.set_bookmark("bob-work", Some(&c_bob.commit_id))
        .expect("bm bob");
    bob.push("origin", "bob-work").expect("push bob-work");

    // Alice fetches bob-work and performs semantic 3-way merge.
    let _imp2 = alice.fetch("origin").expect("alice fetch bob");
    let merged = alice
        .merge_revs("alice-work", "bob-work@origin", "merge alice + bob")
        .expect("merge");
    assert_eq!(merged.merge_commit.parents.len(), 2);
    assert!(merged.disjoint_merged >= 2);
    assert!(
        merged.conflicts.is_empty(),
        "conflicts={:?}",
        merged.conflicts
    );
    assert!(
        merged
            .auto_resolved
            .iter()
            .any(|r| r.winner == "right" && r.path.contains("/functions/")),
        "expected bob's higher-confidence rename to auto-win: {:?}",
        merged.auto_resolved
    );

    let (merged_db, _man) = alice.load_target_db(&tid).expect("load merged");
    let mv = merged_db.view();
    assert_eq!(mv.function_at(ram(0x1000)).expect("f1").name, "parse_hdr");
    assert_eq!(
        mv.function_at(ram(0x1020)).expect("f2").name,
        "verified_dispatch"
    );
    assert_eq!(mv.function_at(ram(0x1040)).expect("f3").name, "verify_sig");
    assert_eq!(
        mv.annotation(ram(0x1000), "comment").expect("c").text,
        "parses packet header"
    );

    // Deterministic tie conflict test (identical confidence, kind, timestamp_ms -> SemanticConflict).
    let shard_rel = "targets/ap/shards/functions/000.toml".to_owned();
    let mk_entry = |name: &str| {
        format!(
            "[\"s0:0000000000001020\"]\nid = 2\nname = \"{name}\"\n\n\
             [\"s0:0000000000001020\".provenance]\nkind = \"User\"\nconfidence_bps = 9500\ntimestamp_ms = 1000\n"
        )
        .into_bytes()
    };
    let mut tb = gndli_agent::vcs::ShardTree::new();
    let mut tl = gndli_agent::vcs::ShardTree::new();
    let mut tr = gndli_agent::vcs::ShardTree::new();
    let _p1 = tb.insert(shard_rel.clone(), mk_entry("sub_1020"));
    let _p2 = tl.insert(shard_rel.clone(), mk_entry("alice_name"));
    let _p3 = tr.insert(shard_rel.clone(), mk_entry("bob_name"));
    let tie = merge_shard_trees(&tb, &tl, &tr).expect("tie merge");
    assert_eq!(tie.conflicts.len(), 1);
    assert!(
        tie.conflicts[0]
            .left
            .as_deref()
            .unwrap_or("")
            .contains("alice_name")
    );
    assert!(
        tie.conflicts[0]
            .right
            .as_deref()
            .unwrap_or("")
            .contains("bob_name")
    );
    let mut resolved_tree = tie.merged.clone();
    gndli_agent::vcs::resolve_conflict_in_tree(
        &mut resolved_tree,
        &tie.conflicts[0],
        &ConflictChoice::Theirs,
    )
    .expect("resolve");
    assert!(String::from_utf8_lossy(&resolved_tree[&shard_rel]).contains("bob_name"));

    // Add a follow-up commit extending `Hdr` with a `len: u32` field and verify Layer 2
    // `StructDriftAnalyzer` detects the layout drift.
    let mut drift_db = merged_db;
    {
        let old_hdr: Option<_> = drift_db.view().types().iter().find_map(|(id, def)| {
            matches!(def, TypeDef::Struct { name, .. } if name == "Hdr").then_some(id)
        });
        let mut tx = drift_db.begin();
        if let Some(id) = old_hdr {
            let _old = tx.remove_type(id).expect("rm old hdr");
        }
        let u32_t = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("u32");
        let _hdr2 = tx
            .intern_type(TypeDef::Struct {
                name: "Hdr".to_owned(),
                fields: vec![
                    FieldDef {
                        name: "magic".to_owned(),
                        offset: 0,
                        ty: u32_t,
                    },
                    FieldDef {
                        name: "len".to_owned(),
                        offset: 4,
                        ty: u32_t,
                    },
                ],
                size: 8,
                align: 4,
                is_packed: false,
            })
            .expect("hdr2");
        let _r = tx.commit().expect("c");
    }
    let c_drift = alice
        .commit_target(&tid, &drift_db, None, "extend Hdr with len")
        .expect("drift commit");

    // 4-layer diff-rev + --no-decompile gate.
    let diff = alice
        .diff_revs(
            &c_base.commit_id,
            &c_drift.commit_id,
            AnalysisPolicy::no_decompile(),
            RevisionDiffOptions {
                include_ir: true,
                include_c: false,
                include_rs: false,
            },
            None,
        )
        .expect("diff-rev --ir allowed under no-decompile");
    assert!(!diff.layer1.modified_files.is_empty() || !diff.layer1.added_files.is_empty());
    assert_eq!(diff.layer2.len(), 1);
    assert_eq!(diff.layer2[0].renamed_functions.len(), 3);
    assert!(
        diff.layer2[0].struct_drifts.iter().any(|d| d.name == "Hdr"),
        "expected Hdr struct drift, got {:?}",
        diff.layer2[0].struct_drifts
    );

    // Layer 4 (--c / --rs) rejected under --no-decompile.
    let denied = alice.diff_revs(
        &c_base.commit_id,
        &merged.merge_commit.commit_id,
        AnalysisPolicy::no_decompile(),
        RevisionDiffOptions {
            include_ir: false,
            include_c: true,
            include_rs: false,
        },
        None,
    );
    assert!(denied.is_err());

    // Branching ops: rebase, squash, abandon, bookmark delete, undo.
    let hyp = alice
        .new_change(Some(&c_base.commit_id), "speculative")
        .expect("hyp");
    let _reb = alice
        .rebase(&hyp.commit_id, &c_drift.commit_id)
        .expect("rebase");
    let before_undo = alice.head_commit_hex();
    alice.abandon(&before_undo).expect("abandon");
    let restored = alice.undo().expect("undo");
    assert_eq!(restored, before_undo);
    // Squash a child commit into its parent.
    let _sq_base = alice
        .new_change(Some(&c_drift.commit_id), "sq base")
        .expect("sq base");
    let sq_base_id = alice.head_commit_hex();
    let mut sq_db = drift_db;
    rename_fn(
        &mut sq_db,
        1,
        "parse_hdr_sq",
        prov(ProvenanceKind::User, 9_800, "alice"),
    );
    let sq_child = alice
        .commit_target(&tid, &sq_db, None, "sq child")
        .expect("sq child");
    let _sq_done = alice
        .squash(&sq_child.commit_id, &sq_base_id, Some("squashed"))
        .expect("squash");
    assert!(
        alice
            .load_target_db(&tid)
            .expect("sq load")
            .0
            .view()
            .function_at(ram(0x1000))
            .expect("f")
            .name
            == "parse_hdr_sq"
    );
    let _back = alice.checkout(&c_drift.commit_id).expect("back to drift");
    assert!(!alice.list_bookmarks().is_empty());
    alice.delete_bookmark("alice-work").expect("del bm");
    assert!(!alice.log(10).expect("log").is_empty());
    let _st = alice.status().expect("status");

    // Integrity check passes.
    let chk = alice.check_project().expect("check");
    assert!(chk.ok, "issues={:?}", chk.issues);
    assert_eq!(chk.blobs_verified, 1);

    // Delete disposable `.gndli/index.redb` and verify bit-identical canonical digest rebuild.
    let cache = alice.index_cache();
    let d1 = cache.canonical_digest().expect("d1");
    let hits = cache.lookup_by_name("ap", "parse_hdr").expect("lookup");
    assert!(!hits.is_empty());
    fs::remove_file(cache.path()).expect("rm index.redb");
    let rebuilt = alice.rebuild_index().expect("rebuild");
    assert_eq!(rebuilt.digest_hex, d1);
}

#[test]
fn wal_crash_recovery_replays_uncommitted_snapshot_and_soc_workspace() {
    let tmp = TmpDir::new("wal");
    let tid = TargetId::new("modem").expect("tid");
    let mut repo = JjProjectRepo::init(&tmp.0, "soc-crash", VcsIdentity::default()).expect("init");
    let db1 = make_base_db();
    let _c1 = repo.commit_target(&tid, &db1, None, "v1").expect("v1");

    // Simulate a crash right after writing WAL (before TOML shards or jj commit are updated!).
    let mut db2 = make_base_db();
    rename_fn(
        &mut db2,
        1,
        "recovered_after_crash",
        prov(ProvenanceKind::User, 10_000, "analyst"),
    );
    let _seq = repo.write_wal_only(&tid, &db2).expect("write wal only");
    let (still_v1, _m) = repo.load_target_db(&tid).expect("still v1");
    assert_eq!(
        still_v1.view().function_at(ram(0x1000)).expect("f").name,
        "sub_1000"
    );

    // Reopen via `SocWorkspace::open_jj`, which automatically runs `recover_from_wal()`.
    drop(repo);
    let mut ws = SocWorkspace::open_jj(&tmp.0, VcsIdentity::default()).expect("open_jj");
    let (recovered, _m2) = ws
        .repo()
        .expect("repo")
        .load_target_db(&tid)
        .expect("recovered");
    assert_eq!(
        recovered.view().function_at(ram(0x1000)).expect("f").name,
        "recovered_after_crash"
    );

    // SocWorkspace target registration, GlobalTargetAddr, and monotonic policy.
    let node = SocTargetNode::new(
        tid.clone(),
        "Modem",
        SocTargetRole::Modem,
        ArchId::Arm,
        Endianness::Little,
    );
    let sess = Arc::new(ProjectSession::new());
    ws.register_target(node, Arc::clone(&sess)).expect("reg");
    ws.save_topology().expect("save topo");
    ws.set_analysis_policy(AnalysisPolicy::no_decompile())
        .expect("tighten");
    assert!(ws.set_analysis_policy(AnalysisPolicy::new()).is_err());
    let gaddr = GlobalTargetAddr::from_offset(tid.clone(), 0x1000);
    assert!(ws.resolve_global(&gaddr).is_some());
    let aw = ws.to_agent_workspace().expect("to aw");
    assert!(aw.get_session("modem").is_some());
}

#[cfg(target_os = "linux")]
fn current_rss_kib() -> Option<u64> {
    let text = match fs::read_to_string("/proc/self/status") {
        Ok(t) => t,
        Err(_err) => return None,
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:")
            && let Some(num) = rest.split_whitespace().next()
            && let Ok(v) = num.parse::<u64>()
        {
            return Some(v);
        }
    }
    None
}

#[test]
fn reix0003_streams_10k_functions_fast_lookup_and_no_decompile() {
    #[cfg(target_os = "linux")]
    let rss_before = current_rss_kib().unwrap_or(0);
    let tmp = TmpDir::new("reix");
    let path = tmp.0.join("big.reix");
    let mut writer = ReixWriter::create(&path, AnalysisPolicy::new()).expect("create");
    for i in 0..10_000u64 {
        let entry = 0x40_0000 + i * 0x40;
        writer
            .write_function(ReixFuncInput {
                target_id: "ap".to_owned(),
                func_id: i + 1,
                entry,
                size: 0x30,
                name: format!("fn_{i:05}"),
                stack_locals: vec![ReixLocal {
                    name: "tmp".to_owned(),
                    stack_offset: -8,
                    size: 4,
                    type_label: "u32".to_owned(),
                }],
                source_c_path: Some(format!("src/mod_{}.c", i % 64)),
                callees: vec!["memcpy".to_owned()],
                decompiled_c: Some(format!("int fn_{i:05}(int x) {{ return x + {i}; }}\n")),
            })
            .expect("write fn");
        if i % 2 == 0 {
            writer.push_symbol(IndexedSymbol {
                target_id: "ap".to_owned(),
                addr: entry,
                size: 0x30,
                name: format!("fn_{i:05}"),
                kind: "function".to_owned(),
            });
            writer.push_xref(ReixXref {
                target_id: "ap".to_owned(),
                from: entry + 4,
                to: 0x50_0000 + (i % 100) * 8,
                kind: "data".to_owned(),
            });
        }
    }
    let rep = writer.finish().expect("finish");
    assert_eq!(rep.func_count, 10_000);
    assert_eq!(rep.sym_count, 5_000);
    assert_eq!(rep.xref_count, 5_000);
    assert!(!rep.no_decompile);
    #[cfg(target_os = "linux")]
    if rss_before > 0
        && let Some(rss_after) = current_rss_kib()
    {
        let delta_kib = rss_after.saturating_sub(rss_before);
        assert!(
            delta_kib < 128 * 1024,
            "REIX0003 10k-fn build RSS delta {delta_kib} KiB (>= 128 MiB)"
        );
    }

    let mut reader = ReixReader::open(&path).expect("open");
    reader.verify().expect("verify blake3");
    assert_eq!(reader.blake3(), rep.blake3);

    let t0 = Instant::now();
    let by_addr = reader
        .query_code_by_addr(0x40_0000 + 7_777 * 0x40)
        .expect("addr");
    let addr_ms = t0.elapsed().as_millis();
    assert_eq!(by_addr.len(), 1);
    assert_eq!(by_addr[0].name, "fn_07777");
    assert!(
        by_addr[0]
            .decompress_c()
            .expect("decomp")
            .expect("some")
            .contains("7777")
    );
    assert!(addr_ms < 30, "addr lookup took {addr_ms} ms (>= 30 ms)");

    let t1 = Instant::now();
    let by_name = reader.query_code_by_name("fn_09999").expect("name");
    let name_ms = t1.elapsed().as_millis();
    assert_eq!(by_name.len(), 1);
    assert!(name_ms < 30, "name lookup took {name_ms} ms (>= 30 ms)");

    let t2 = Instant::now();
    let syms = reader.query_symbols("fn_0500", 20).expect("syms");
    let sym_ms = t2.elapsed().as_millis();
    assert!(!syms.is_empty());
    assert!(sym_ms < 30, "symbol lookup took {sym_ms} ms (>= 30 ms)");

    let t3 = Instant::now();
    let xrefs = reader.query_xrefs_to(0x50_0000).expect("xrefs");
    let xref_ms = t3.elapsed().as_millis();
    assert!(!xrefs.is_empty());
    assert!(xref_ms < 30, "xref lookup took {xref_ms} ms (>= 30 ms)");

    // Tampering flips BLAKE3 footer check.
    let mut raw = fs::read(&path).expect("read");
    raw[100] ^= 0xff;
    let bad = tmp.0.join("bad.reix");
    fs::write(&bad, &raw).expect("write bad");
    let mut bad_r = ReixReader::open(&bad).expect("open bad");
    assert!(bad_r.verify().is_err());

    // `--no-decompile` omits `decompiled_c` and sets header flag.
    let nd_path = tmp.0.join("nd.reix");
    let mut nd_w = ReixWriter::create(&nd_path, AnalysisPolicy::no_decompile()).expect("nd");
    // Path traversal rejected.
    assert!(
        nd_w.write_function(ReixFuncInput {
            source_c_path: Some("../etc/passwd".to_owned()),
            ..ReixFuncInput::default()
        })
        .is_err()
    );
    nd_w.write_function(ReixFuncInput {
        target_id: "ap".to_owned(),
        func_id: 1,
        entry: 0x1000,
        name: "secret".to_owned(),
        decompiled_c: Some("int secret() { return 1; }".to_owned()),
        ..ReixFuncInput::default()
    })
    .expect("w");
    let nd_rep = nd_w.finish().expect("fin");
    assert!(nd_rep.no_decompile);
    let mut nd_r = ReixReader::open(&nd_path).expect("open nd");
    assert!(nd_r.header().is_no_decompile());
    let recs = nd_r.query_code_by_addr(0x1000).expect("q");
    assert_eq!(recs[0].decompress_c().expect("dec"), None);
}

#[test]
fn review_470_regressions_timestamps_blobs_readonly_manifest_reix_and_wal_state() {
    use gndli_agent::vcs::{
        CheckSeverity, ConflictKind, ShardTree, export_program_to_dir, shard_bucket_hex,
    };

    // 1. BLOCKER #1: `merge_shard_trees` ignores volatile `timestamp_ms` so Bob's untouched
    //    entry at t=200 never reverts Alice's rename at t=100; `export_program_to_dir` also
    //    preserves unchanged entry timestamps on disk.
    let rel = "targets/ap/shards/functions/000.toml".to_owned();
    let mk_two = |n1: &str, ts1: u64, n2: &str, ts2: u64| {
        format!(
            "[\"s0:0000000000001000\"]\nid = 1\nname = \"{n1}\"\n\n\
             [\"s0:0000000000001000\".provenance]\nkind = \"User\"\nconfidence_bps = 9000\ntimestamp_ms = {ts1}\n\n\
             [\"s0:0000000000001020\"]\nid = 2\nname = \"{n2}\"\n\n\
             [\"s0:0000000000001020\".provenance]\nkind = \"User\"\nconfidence_bps = 9000\ntimestamp_ms = {ts2}\n"
        )
        .into_bytes()
    };
    let mut tb = ShardTree::new();
    let mut tl = ShardTree::new();
    let mut tr = ShardTree::new();
    let _pb = tb.insert(rel.clone(), mk_two("foo", 10, "bar", 10));
    let _pl = tl.insert(rel.clone(), mk_two("alice_foo", 100, "bar", 100));
    let _pr = tr.insert(rel.clone(), mk_two("foo", 200, "bob_bar", 200));
    let out = merge_shard_trees(&tb, &tl, &tr).expect("merge");
    assert!(out.conflicts.is_empty(), "conflicts={:?}", out.conflicts);
    let merged_txt = String::from_utf8_lossy(&out.merged[&rel]);
    assert!(
        merged_txt.contains("alice_foo") && merged_txt.contains("bob_bar"),
        "expected both disjoint renames preserved, got:\n{merged_txt}"
    );

    let tmp = TmpDir::new("r470");
    let tid = TargetId::new("ap").expect("tid");
    let mut db = make_base_db();
    let _m1 = export_program_to_dir(&tmp.0, &tid, &db.view(), Some(b"blobdata"), 100).expect("e1");
    rename_fn(
        &mut db,
        1,
        "alice_1000",
        prov(ProvenanceKind::User, 9_500, "a"),
    );
    // Follow-up export with `raw_blob = None` at t=200 must preserve (blob_digest, blob_len) AND
    // keep untouched `sub_1020`'s `timestamp_ms = 100`.
    let m2 = export_program_to_dir(&tmp.0, &tid, &db.view(), None, 200).expect("e2");
    assert!(
        m2.blob_digest.is_some(),
        "blob_digest was wiped on raw_blob=None"
    );
    assert_eq!(m2.blob_len, Some(8));
    let b2 = shard_bucket_hex("s0:0000000000001020");
    let s2 = fs::read_to_string(tmp.0.join(format!("targets/ap/shards/functions/{b2}.toml")))
        .expect("read shard");
    assert!(
        s2.contains("timestamp_ms = 100"),
        "untouched entry timestamp was overwritten:\n{s2}"
    );

    // 2. MAJOR #1: `> 256 KiB` segment without backing blob is offloaded to CAS and round-trips.
    let big_tmp = TmpDir::new("bigseg");
    let mut big_repo =
        JjProjectRepo::init(&big_tmp.0, "big", VcsIdentity::default()).expect("init");
    let mut big_db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let big_bytes: Vec<u8> = (0..(300 * 1024)).map(|i| (i % 251) as u8).collect();
    {
        let mut tx = big_db.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, big_bytes.len() as u64).expect("r"),
                Perms::RW,
                ".bigdata",
                None,
                false,
                big_bytes.clone(),
                prov(ProvenanceKind::Loader, 8_000, "l"),
            )
            .expect("seg"),
        )
        .expect("add");
        let _r = tx.commit().expect("c");
    }
    let c1 = big_repo
        .commit_target(&tid, &big_db, None, "big seg")
        .expect("commit");
    let (reloaded, _man) = big_repo.load_target_db(&tid).expect("reload");
    let rview = reloaded.view();
    let seg_back = rview.segment_at(ram(0x2000)).expect("seg back");
    assert_eq!(seg_back.bytes.as_ref(), big_bytes.as_slice());
    let chk = big_repo.check_project().expect("check");
    assert!(chk.ok, "issues={:?}", chk.issues);
    assert!(
        chk.issues.is_empty(),
        "expected no unreferenced-blob warnings for segment CAS, got {:?}",
        chk.issues
    );

    // 3. MAJOR #2: Read-only open/status/diff/log writes nothing even when `.gndli/wc` is absent.
    let c2 = big_repo.snapshot_commit("noop").expect("c2");
    drop(big_repo);
    let wc_dir = big_tmp.0.join(".gndli/wc");
    fs::remove_dir_all(&wc_dir).expect("rm wc");
    let ro = JjProjectRepo::open(&big_tmp.0, VcsIdentity::default()).expect("open ro");
    let _st = ro.status().expect("status");
    let _lg = ro.log(5).expect("log");
    let _df = ro
        .diff_revs(
            &c1.commit_id,
            &c2.commit_id,
            AnalysisPolicy::no_decompile(),
            RevisionDiffOptions::default(),
            None,
        )
        .expect("diff");
    assert!(
        !wc_dir.exists(),
        ".gndli/wc must not be recreated on read-only operations"
    );

    // 4. MINOR #3: Corrupt `.gndli/wal_state.toml` surfaces as `CheckSeverity::Error`.
    fs::write(big_tmp.0.join(".gndli/wal_state.toml"), b"{{not valid toml").expect("corrupt");
    let bad_chk = ro.check_project().expect("check corrupt");
    assert!(!bad_chk.ok);
    assert!(
        bad_chk
            .issues
            .iter()
            .any(|i| i.severity == CheckSeverity::Error && i.subject == ".gndli/wal_state.toml"),
        "expected wal_state.toml error, got {:?}",
        bad_chk.issues
    );

    // 5. MAJOR #3: `merge_manifest` emits `FileConflict` when `blob_digest` or `arch` differs.
    let mrel = "targets/ap/manifest.toml".to_owned();
    let mk_man = |arch: &str, rev: u64, dig: &str| {
        format!(
            "target_id = \"ap\"\nschema_version = 1\narch = \"{arch}\"\nendian = \"Little\"\n\
             revision_seq = {rev}\nrevision_digest = \"{}\"\nblob_digest = \"{dig}\"\nblob_len = 4\nupdated_ms = {rev}\n",
            "0".repeat(64)
        )
        .into_bytes()
    };
    let mut mb = ShardTree::new();
    let mut ml = ShardTree::new();
    let mut mr = ShardTree::new();
    let _a = mb.insert(mrel.clone(), mk_man("X86_64", 1, &"1".repeat(64)));
    let _b = ml.insert(mrel.clone(), mk_man("X86_64", 2, &"2".repeat(64)));
    let _c = mr.insert(mrel.clone(), mk_man("X86_64", 3, &"3".repeat(64)));
    let mout = merge_shard_trees(&mb, &ml, &mr).expect("merge man");
    assert_eq!(mout.conflicts.len(), 1);
    assert_eq!(mout.conflicts[0].kind, ConflictKind::FileConflict);

    // 6. MAJOR #4 + MINOR #2: REIX unsorted dir, `file_off < 64`, and tightened `source_c_path`.
    let rtmp = TmpDir::new("reixbad");
    let rp = rtmp.0.join("ok.reix");
    let mut w = ReixWriter::create(&rp, AnalysisPolicy::new()).expect("w");
    for bad_src in [".", "./a.c", "a//b.c", "a/", "a/./b.c"] {
        assert!(
            w.write_function(ReixFuncInput {
                source_c_path: Some(bad_src.to_owned()),
                ..ReixFuncInput::default()
            })
            .is_err(),
            "expected rejection of `{bad_src}`"
        );
    }
    w.write_function(ReixFuncInput {
        target_id: "ap".to_owned(),
        func_id: 1,
        entry: 0x1000,
        name: "f1".to_owned(),
        ..ReixFuncInput::default()
    })
    .expect("f1");
    w.write_function(ReixFuncInput {
        target_id: "ap".to_owned(),
        func_id: 2,
        entry: 0x2000,
        name: "f2".to_owned(),
        ..ReixFuncInput::default()
    })
    .expect("f2");
    let _rep = w.finish().expect("fin");
    let raw = fs::read(&rp).expect("read");
    let dir_off = u64::from_le_bytes(raw[40..48].try_into().expect("u64")) as usize;

    // Unsorted dir (swap first two 36-byte entries).
    let mut unsorted = raw.clone();
    for i in 0..36 {
        unsorted.swap(dir_off + i, dir_off + 36 + i);
    }
    let up = rtmp.0.join("unsorted.reix");
    fs::write(&up, &unsorted).expect("wu");
    assert!(ReixReader::open(&up).is_err());

    // `file_off < 64` (overlapping header).
    let mut hdr_overlap = raw;
    hdr_overlap[dir_off + 16..dir_off + 24].copy_from_slice(&0u64.to_le_bytes());
    let hp = rtmp.0.join("overlap.reix");
    fs::write(&hp, &hdr_overlap).expect("wh");
    let mut hr = ReixReader::open(&hp).expect("open overlap");
    assert!(hr.query_code_by_addr(0x1000).is_err());
}

/// Gate R: `load_target_db` and `recover_from_wal` must preserve persisted `TypeId`s from
/// `type_uids.toml` so reloading and committing does not swap UUIDs in `shards/types/*.toml`
/// or silently corrupt concurrent merges (`get_magic(u32) -> u32` must not turn into `Hdr`).
#[test]
fn reload_merge_wal_recovery_and_merge_type_uids_preserve_type_ids() {
    use gndli_agent::vcs::ShardTree;
    use gndli_core::{FuncId, ParamDef, TypeId};
    use std::collections::BTreeMap;

    let tmp = TmpDir::new("typeid-reload");
    let remote_dir = tmp.0.join("remote.git");
    let alice_dir = tmp.0.join("alice");
    let bob_dir = tmp.0.join("bob");
    assert!(
        Command::new("git")
            .args(["init", "--bare"])
            .arg(&remote_dir)
            .status()
            .expect("git")
            .success()
    );
    let remote_url = remote_dir.to_str().expect("utf8").to_owned();
    let tid = TargetId::new("ap").expect("tid");

    let mut alice = JjProjectRepo::init(&alice_dir, "soc", VcsIdentity::default()).expect("a");
    let base_db = make_base_db();
    let u32_def = TypeDef::Int {
        bits: 32,
        signed: false,
    };
    assert_eq!(base_db.view().types().get(TypeId(1)), Some(&u32_def));
    assert!(matches!(
        base_db.view().types().get(TypeId(2)),
        Some(TypeDef::Struct { name, .. }) if name == "Hdr"
    ));

    let c_base = alice
        .commit_target(&tid, &base_db, None, "base")
        .expect("base commit");
    alice.add_remote("origin", &remote_url).expect("rem");
    alice.push("origin", "main").expect("push");

    // Capture type shard files right after base commit for WAL stability check later.
    let read_type_shards = |root: &std::path::Path| -> BTreeMap<String, Vec<u8>> {
        let dir = root.join("targets/ap/shards/types");
        let mut out = BTreeMap::new();
        for ent in fs::read_dir(&dir).expect("readdir types") {
            let ent = ent.expect("ent");
            let name = ent.file_name().to_string_lossy().into_owned();
            out.insert(name, fs::read(ent.path()).expect("read shard"));
        }
        out
    };
    let types_before = read_type_shards(&alice_dir);

    // Bob fetches and reloads via `load_target_db`, only renaming unrelated `sub_1040`.
    let mut bob = JjProjectRepo::init(&bob_dir, "soc", VcsIdentity::default()).expect("b");
    bob.add_remote("origin", &remote_url).expect("brem");
    let _imp = bob.fetch("origin").expect("bfetch");
    let _bc = bob.checkout("main@origin").expect("bco");
    let _bn = bob
        .new_change(Some("main@origin"), "bob rename")
        .expect("bn");
    let (mut bdb, _) = bob.load_target_db(&tid).expect("bob load");
    assert_eq!(
        bdb.view().types().get(TypeId(1)),
        Some(&u32_def),
        "load_target_db swapped TypeId(1)"
    );
    assert!(matches!(
        bdb.view().types().get(TypeId(2)),
        Some(TypeDef::Struct { name, .. }) if name == "Hdr"
    ));
    rename_fn(
        &mut bdb,
        3,
        "verify_sig",
        prov(ProvenanceKind::User, 9_500, "bob"),
    );
    let c_bob = bob
        .commit_target(&tid, &bdb, None, "bob: rename verify_sig")
        .expect("bcommit");
    bob.set_bookmark("bob-work", Some(&c_bob.commit_id))
        .expect("bbm");
    bob.push("origin", "bob-work").expect("bpush");

    // Alice adds `get_magic(u32) -> u32` on a sibling branch.
    let _an = alice
        .new_change(Some(&c_base.commit_id), "alice sig")
        .expect("an");
    let mut adb = make_base_db();
    {
        let mut tx = adb.begin();
        let sig = tx
            .intern_type(TypeDef::FuncProto {
                ret: TypeId(1),
                params: vec![ParamDef {
                    name: Some("x".to_owned()),
                    ty: TypeId(1),
                }],
                variadic: false,
                calling_conv: Some("SysV".to_owned()),
            })
            .expect("sig");
        tx.put_function(
            Function::new(
                FuncId(4),
                ram(0x1060),
                "get_magic",
                prov(ProvenanceKind::User, 9_500, "alice"),
            )
            .with_signature(Some(sig)),
        )
        .expect("put fn");
        let _r = tx.commit().expect("ac");
    }
    let c_alice = alice
        .commit_target(&tid, &adb, None, "alice: add get_magic")
        .expect("acommit");
    alice
        .set_bookmark("alice-work", Some(&c_alice.commit_id))
        .expect("abm");

    let _imp2 = alice.fetch("origin").expect("afetch");
    let merged = alice
        .merge_revs("alice-work", "bob-work@origin", "merge")
        .expect("merge");
    assert!(merged.conflicts.is_empty(), "{:?}", merged.conflicts);
    assert!(alice.check_project().expect("chk").ok);

    let (mdb, _) = alice.load_target_db(&tid).expect("load merged");
    let mv = mdb.view();
    let gm = mv.function_at(ram(0x1060)).expect("get_magic");
    let sig_id = gm.signature.expect("sig");
    let Some(TypeDef::FuncProto { ret, params, .. }) = mv.types().get(sig_id) else {
        panic!("expected FuncProto, got {:?}", mv.types().get(sig_id));
    };
    assert_eq!(
        mv.types().get(*ret),
        Some(&u32_def),
        "return type corrupted"
    );
    assert_eq!(
        mv.types().get(params[0].ty),
        Some(&u32_def),
        "param type corrupted"
    );

    // WAL crash recovery must preserve TypeIds and type shard UUID contents.
    let wal_tmp = TmpDir::new("wal-typeid");
    let mut wrepo = JjProjectRepo::init(&wal_tmp.0, "soc-w", VcsIdentity::default()).expect("wi");
    let _wc1 = wrepo
        .commit_target(&tid, &base_db, None, "base")
        .expect("wc1");
    let wal_types_before = read_type_shards(&wal_tmp.0);
    let mut wdb2 = make_base_db();
    rename_fn(
        &mut wdb2,
        1,
        "renamed_before_crash",
        prov(ProvenanceKind::User, 9_500, "analyst"),
    );
    let _seq = wrepo.write_wal_only(&tid, &wdb2).expect("wal");
    let rec = wrepo.recover_from_wal().expect("recover");
    assert_eq!(rec.recovered_targets, vec!["ap".to_owned()]);
    assert_eq!(
        read_type_shards(&wal_tmp.0),
        wal_types_before,
        "WAL recovery altered shards/types/*.toml"
    );
    assert_eq!(wal_types_before.keys().count(), types_before.keys().count());
    let (wloaded, _) = wrepo.load_target_db(&tid).expect("wload");
    assert_eq!(wloaded.view().types().get(TypeId(1)), Some(&u32_def));
    assert!(matches!(
        wloaded.view().types().get(TypeId(2)),
        Some(TypeDef::Struct { name, .. }) if name == "Hdr"
    ));

    // Secondary bug: `merge_type_uids` lexicographic order (`"10"` before colliding `"2"` when max_id == 9).
    let uid_path = "targets/ap/type_uids.toml".to_owned();
    let mk_toml = |pairs: &[(&str, &str)]| -> Vec<u8> {
        let mut s = String::from("[id_to_uid]\n");
        for (k, v) in pairs {
            s.push_str(&format!("\"{k}\" = \"{v}\"\n"));
        }
        s.into_bytes()
    };
    let mut base_pairs: Vec<(String, String)> = (1..=9)
        .map(|i| (i.to_string(), format!("u-base-{i}")))
        .collect();
    base_pairs[1].1 = "u-base-2".to_owned();
    let bp_ref: Vec<(&str, &str)> = base_pairs
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let mut left_pairs = base_pairs.clone();
    left_pairs[1].1 = "u-left-2".to_owned();
    let lp_ref: Vec<(&str, &str)> = left_pairs
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let mut right_pairs = base_pairs.clone();
    right_pairs[1].1 = "u-right-2".to_owned();
    right_pairs.push(("10".to_owned(), "u-right-10".to_owned()));
    let rp_ref: Vec<(&str, &str)> = right_pairs
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();

    let mut bt = ShardTree::new();
    bt.insert(uid_path.clone(), mk_toml(&bp_ref));
    let mut lt = ShardTree::new();
    lt.insert(uid_path.clone(), mk_toml(&lp_ref));
    let mut rt = ShardTree::new();
    rt.insert(uid_path.clone(), mk_toml(&rp_ref));
    let out = merge_shard_trees(&bt, &lt, &rt).expect("merge uids");
    let merged_text =
        String::from_utf8(out.merged.get(&uid_path).expect("merged uids").clone()).expect("utf8");
    assert!(
        merged_text.contains("10 = \"u-right-10\""),
        "non-colliding key `10` overwritten in merge_type_uids:\n{merged_text}"
    );
    assert!(
        merged_text.contains("11 = \"u-right-2\"") && merged_text.contains("2 = \"u-left-2\""),
        "colliding UID lost or misassigned in merge_type_uids:\n{merged_text}"
    );
}
