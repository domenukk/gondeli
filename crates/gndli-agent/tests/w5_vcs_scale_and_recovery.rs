// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-5 multi-user `jj-lib` collaboration, crash-recovery, duplicate `TypeId` repair,
//! MCP `vcs.resolve` (including custom JSON), and large-project scale tests.

#![cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use gndli_agent::{AgentWorkspace, JjProjectRepo, McpProfile, McpServer, SandboxMode, VcsIdentity};
use gndli_core::{
    AddrRange, Address, Annotation, ArchId, Confidence, DEFAULT_RAM_SPACE, Endianness, FieldDef,
    FuncId, Function, Perms, ProgramDb, Provenance, ProvenanceKind, Segment, SymbolKind, TargetId,
    TypeDef, TypeId,
};
use gndli_loader::{TypeArchiveOptions, import_c_header_str};
use serde_json::{Value, json};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TmpDir(PathBuf);

impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("gndli-w5vcs-{tag}-{}-{n}", std::process::id()));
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

fn ram(off: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, off)
}

fn prov(kind: ProvenanceKind, bps: u16, note: &str) -> Provenance {
    Provenance::new(kind, Confidence::new_clamped(bps), 1, note.to_owned()).expect("prov")
}

fn init_bare_remote(dir: &Path) {
    fs::create_dir_all(dir.join("objects/info")).expect("o1");
    fs::create_dir_all(dir.join("objects/pack")).expect("o2");
    fs::create_dir_all(dir.join("refs/heads")).expect("r1");
    fs::create_dir_all(dir.join("refs/tags")).expect("r2");
    fs::write(dir.join("HEAD"), b"ref: refs/heads/main\n").expect("head");
    fs::write(
        dir.join("config"),
        b"[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = true\n",
    )
    .expect("cfg");
}

fn make_base_db() -> ProgramDb {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let p = prov(ProvenanceKind::Loader, 10_000, "loader");
    let mut tx = db.begin();
    tx.add_segment(
        Segment::new(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x1000).expect("r"),
            Perms::RX,
            ".text",
            None,
            false,
            vec![0xc3; 0x200],
            p.clone(),
        )
        .expect("seg"),
    )
    .expect("add seg");
    let u32_t = tx
        .intern_type(TypeDef::Int {
            bits: 32,
            signed: false,
        })
        .expect("u32");
    let hdr = tx.declare_struct("BaseHdr");
    tx.define_struct(
        hdr,
        vec![FieldDef {
            name: "magic".to_owned(),
            offset: 0,
            ty: u32_t,
        }],
        4,
        4,
        false,
    )
    .expect("def");
    for i in 0..4u64 {
        let _f = tx
            .add_function(
                ram(0x1000 + i * 0x20),
                format!("sub_{i}"),
                Some(16),
                None,
                p.clone(),
            )
            .expect("fn");
    }
    let _rev = tx.commit().expect("commit");
    db
}

fn call_tool(srv: &mut McpServer, id: u64, name: &str, args: Value) -> (Value, bool) {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": name, "arguments": args }
    });
    let raw = srv.handle_request_str(&req.to_string()).expect("resp");
    let resp: Value = serde_json::from_str(&raw).expect("json");
    let is_err = resp["result"]["isError"].as_bool().unwrap_or(false);
    let text = resp["result"]["content"][0]["text"].as_str().expect("text");
    (serde_json::from_str(text).expect("body"), is_err)
}

#[test]
fn three_user_plus_ai_concurrent_merge_and_mcp_vcs_resolve() {
    let tmp = TmpDir::new("3user");
    let remote = tmp.0.join("origin.git");
    init_bare_remote(&remote);
    let tid = TargetId::new("ap").expect("tid");

    let mk_user = |name: &str, email: &str| -> JjProjectRepo {
        let dir = tmp.0.join(name);
        let mut r = JjProjectRepo::init(
            &dir,
            "soc-3u",
            VcsIdentity {
                name: name.to_owned(),
                email: email.to_owned(),
            },
        )
        .expect("init");
        r.add_remote("origin", remote.to_str().expect("utf8"))
            .expect("add_remote");
        r
    };

    // Base seeded by Alice and pushed to origin.
    let mut alice = mk_user("alice", "alice@example.org");
    let base_db = make_base_db();
    let _c0 = alice
        .commit_target(&tid, &base_db, None, "base")
        .expect("c0");
    alice.push("origin", "main").expect("push base");

    // Bob (human), Carol (AI agent), and Dave (human) clone from origin via fetch + checkout.
    let mut bob = mk_user("bob", "bob@example.org");
    let _fb = bob.fetch("origin").expect("fb");
    bob.checkout("main@origin").expect("cb");
    let mut carol = mk_user("carol-ai", "ai@example.org");
    let _fc = carol.fetch("origin").expect("fc");
    carol.checkout("main@origin").expect("cc");
    let mut dave = mk_user("dave", "dave@example.org");
    let _fd = dave.fetch("origin").expect("fd");
    dave.checkout("main@origin").expect("cd");

    // Alice: imports `struct AliceCtx`, renames sub_0 (User 9500), renames sub_1 (User 9500 -> will tie Dave),
    // adds new function at 0x1200 and new symbol at 0x1300, adds comment at 0x1000.
    let (mut adb, _) = alice.load_target_db(&tid).expect("aload");
    let _imp = import_c_header_str(
        &mut adb,
        "struct AliceCtx { uint32_t id; uint32_t flags; };",
        &TypeArchiveOptions::new(),
    )
    .expect("ahdr");
    {
        let mut tx = adb.begin();
        tx.put_function(
            Function::new(
                FuncId(1),
                ram(0x1000),
                "human_init",
                prov(ProvenanceKind::User, 9_500, "alice"),
            )
            .with_size(Some(16)),
        )
        .expect("af1");
        tx.put_function(
            Function::new(
                FuncId(2),
                ram(0x1020),
                "alice_parse",
                prov(ProvenanceKind::User, 9_500, "alice"),
            )
            .with_size(Some(16)),
        )
        .expect("af2");
        let _af_new = tx
            .add_function(
                ram(0x1200),
                "alice_helper",
                Some(8),
                None,
                prov(ProvenanceKind::User, 9_000, "alice"),
            )
            .expect("af_new");
        let _as_new = tx
            .add_symbol(
                "g_alice",
                ram(0x1300),
                4,
                SymbolKind::Data,
                None,
                prov(ProvenanceKind::User, 9_000, "alice"),
            )
            .expect("as_new");
        tx.put_annotation(Annotation {
            addr: ram(0x1000),
            key: "comment".to_owned(),
            text: "alice note".to_owned(),
            provenance: prov(ProvenanceKind::User, 9_000, "alice"),
        })
        .expect("aann");
        let _r = tx.commit().expect("ac");
    }
    let ca = alice
        .commit_target(&tid, &adb, None, "alice work")
        .expect("ac");
    alice
        .set_bookmark("alice-br", Some(&ca.commit_id))
        .expect("abm");

    // Bob: imports `struct BobMsg`, renames sub_2, adds new function at 0x1220 (same numeric FuncId(5)!)
    // and new symbol at 0x1310 (same numeric SymbolId(1)!).
    let (mut bdb, _) = bob.load_target_db(&tid).expect("bload");
    let _imp = import_c_header_str(
        &mut bdb,
        "struct BobMsg { uint32_t kind; uint32_t len; };",
        &TypeArchiveOptions::new(),
    )
    .expect("bhdr");
    {
        let mut tx = bdb.begin();
        tx.put_function(
            Function::new(
                FuncId(3),
                ram(0x1040),
                "bob_dispatch",
                prov(ProvenanceKind::User, 9_500, "bob"),
            )
            .with_size(Some(16)),
        )
        .expect("bf3");
        let _bf_new = tx
            .add_function(
                ram(0x1220),
                "bob_helper",
                Some(8),
                None,
                prov(ProvenanceKind::User, 9_000, "bob"),
            )
            .expect("bf_new");
        let _bs_new = tx
            .add_symbol(
                "g_bob",
                ram(0x1310),
                4,
                SymbolKind::Data,
                None,
                prov(ProvenanceKind::User, 9_000, "bob"),
            )
            .expect("bs_new");
        let _r = tx.commit().expect("bc");
    }
    let cb = bob.commit_target(&tid, &bdb, None, "bob work").expect("bc");
    bob.set_bookmark("bob-br", Some(&cb.commit_id))
        .expect("bbm");
    bob.push("origin", "bob-br").expect("bpush");

    // Carol (AI): imports `struct AiHint`, renames sub_0 with lower Agent confidence (7000 -> Alice must win!),
    // renames sub_3 cleanly, adds annotation at 0x1040.
    let (mut cdb, _) = carol.load_target_db(&tid).expect("cload");
    let _imp = import_c_header_str(
        &mut cdb,
        "struct AiHint { uint32_t score; };",
        &TypeArchiveOptions::new(),
    )
    .expect("chdr");
    {
        let mut tx = cdb.begin();
        tx.put_function(
            Function::new(
                FuncId(1),
                ram(0x1000),
                "ai_guess_init",
                prov(ProvenanceKind::Agent, 7_000, "carol"),
            )
            .with_size(Some(16)),
        )
        .expect("cf1");
        tx.put_function(
            Function::new(
                FuncId(4),
                ram(0x1060),
                "ai_checksum",
                prov(ProvenanceKind::Agent, 8_000, "carol"),
            )
            .with_size(Some(16)),
        )
        .expect("cf4");
        tx.put_annotation(Annotation {
            addr: ram(0x1040),
            key: "comment".to_owned(),
            text: "ai note".to_owned(),
            provenance: prov(ProvenanceKind::Agent, 8_000, "carol"),
        })
        .expect("cann");
        let _r = tx.commit().expect("cc");
    }
    let cc = carol
        .commit_target(&tid, &cdb, None, "carol work")
        .expect("cc");
    carol
        .set_bookmark("carol-br", Some(&cc.commit_id))
        .expect("cbm");
    carol.push("origin", "carol-br").expect("cpush");

    // Merge Alice + Bob + Carol (zero unresolved conflicts; Alice's human_init beats Carol's ai_guess_init).
    let _fetched = alice.fetch("origin").expect("af1");
    let m1 = alice
        .merge_revs("alice-br", "bob-br@origin", "merge alice+bob")
        .expect("m1");
    assert!(m1.conflicts.is_empty(), "m1 conflicts: {:?}", m1.conflicts);
    let m2 = alice
        .merge_revs(
            &m1.merge_commit.commit_id,
            "carol-br@origin",
            "merge +carol",
        )
        .expect("m2");
    assert!(m2.conflicts.is_empty(), "m2 conflicts: {:?}", m2.conflicts);
    assert!(alice.check_project().expect("chk").ok);

    let (merged, _) = alice.load_target_db(&tid).expect("mload");
    let mv = merged.view();
    assert_eq!(mv.function_at(ram(0x1000)).expect("f0").name, "human_init");
    assert_eq!(
        mv.function_at(ram(0x1040)).expect("f2").name,
        "bob_dispatch"
    );
    assert_eq!(mv.function_at(ram(0x1060)).expect("f3").name, "ai_checksum");
    // Both concurrently added functions survived without FuncId overwrite!
    assert_eq!(
        mv.function_at(ram(0x1200)).expect("fa").name,
        "alice_helper"
    );
    assert_eq!(mv.function_at(ram(0x1220)).expect("fb").name, "bob_helper");
    // Both concurrently added symbols survived without SymbolId overwrite!
    let sym_names: std::collections::BTreeSet<&str> =
        mv.symbols().map(|s| s.name.as_str()).collect();
    assert!(sym_names.contains("g_alice") && sym_names.contains("g_bob"));
    // Base `TypeId(1)` (u32) and `TypeId(2)` (BaseHdr) preserved with zero drift, plus all 3 imported structs!
    assert_eq!(
        mv.types().get(TypeId(1)),
        Some(&TypeDef::Int {
            bits: 32,
            signed: false
        })
    );
    let struct_names: std::collections::BTreeSet<String> = mv
        .types()
        .iter()
        .filter_map(|(_, d)| match d {
            TypeDef::Struct { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect();
    for s in ["BaseHdr", "AliceCtx", "BobMsg", "AiHint"] {
        assert!(struct_names.contains(s), "missing struct {s}");
    }

    // Create a true tie conflict via `dave` on `sub_1` by forcing identical timestamp via shard merge.
    let (mut ddb, _) = dave.load_target_db(&tid).expect("dload");
    {
        let mut tx = ddb.begin();
        tx.put_function(
            Function::new(
                FuncId(2),
                ram(0x1020),
                "dave_parse",
                prov(ProvenanceKind::User, 9_500, "dave"),
            )
            .with_size(Some(16)),
        )
        .expect("df2");
        let _r = tx.commit().expect("dc");
    }
    let cd = dave
        .commit_target(&tid, &ddb, None, "dave work")
        .expect("dc");
    // Force equal `timestamp_ms = 0` on both `m2` and `cd` trees for `sub_1` to guarantee an exact tie.
    let mut tree_l = alice
        .read_tree_files(&m2.merge_commit.commit_id)
        .expect("tl");
    let mut tree_r = dave.read_tree_files(&cd.commit_id).expect("tr");
    for t in [&mut tree_l, &mut tree_r] {
        for (k, v) in t.iter_mut() {
            if k.contains("/shards/functions/") {
                let s = String::from_utf8(v.clone()).expect("utf8");
                let mut out = String::new();
                for line in s.lines() {
                    if line.trim_start().starts_with("timestamp_ms =") {
                        out.push_str("timestamp_ms = 12345\n");
                    } else {
                        out.push_str(line);
                        out.push('\n');
                    }
                }
                *v = out.into_bytes();
            }
        }
    }
    let cl = alice
        .commit_shard_tree(&[&m2.merge_commit.commit_id], &tree_l, "norm l")
        .expect("cl");
    let cr = dave
        .commit_shard_tree(&[&cd.commit_id], &tree_r, "norm r")
        .expect("cr");
    dave.set_bookmark("dave-br", Some(&cr.commit_id))
        .expect("dbm");
    dave.push("origin", "dave-br").expect("dpush");
    let _fetched = alice.fetch("origin").expect("af2");
    let m3 = alice
        .merge_revs(&cl.commit_id, "dave-br@origin", "merge +dave tie")
        .expect("m3");
    assert_eq!(
        m3.conflicts.len(),
        1,
        "expected 1 tie conflict: {:?}",
        m3.conflicts
    );
    let cid = m3.conflicts[0].id.clone();

    // Resolve the conflict through MCP `project.vcs_resolve` using custom JSON!
    let ws = AgentWorkspace::new().with_project_dir(Some(alice.root().to_path_buf()));
    let mut srv = McpServer::with_workspace(ws).with_profile(McpProfile::V2Compact);
    let (st, st_err) = call_tool(&mut srv, 1, "project", json!({"action": "vcs_status"}));
    assert!(!st_err, "{st}");
    assert_eq!(st["unresolved_conflicts"], 1);

    let (cf, cf_err) = call_tool(&mut srv, 2, "project", json!({"action": "vcs_conflicts"}));
    assert!(!cf_err, "{cf}");
    assert_eq!(cf["count"], 1);

    // Secure mode forbids `vcs_resolve` (host write).
    let mut sec_srv = McpServer::with_workspace(
        AgentWorkspace::new().with_project_dir(Some(alice.root().to_path_buf())),
    )
    .with_sandbox(SandboxMode::Secure);
    let (sb, se) = call_tool(
        &mut sec_srv,
        3,
        "project",
        json!({"action": "vcs_resolve", "conflict_id": cid, "choice": "ours"}),
    );
    assert!(se);
    assert_eq!(sb["code"], "sandbox_violation");

    let custom_json = json!({
        "id": 2,
        "space": 0,
        "entry": "0x1020",
        "name": "agreed_parse",
        "size": 16,
        "is_noreturn": false,
        "is_thunk": false,
        "provenance": {
            "kind": "User",
            "confidence_bps": 10000,
            "revision": 1,
            "source_note": "resolved",
            "timestamp_ms": 99999
        }
    });
    let (rv, rv_err) = call_tool(
        &mut srv,
        4,
        "project",
        json!({
            "action": "vcs.resolve",
            "conflict_id": cid,
            "choice": "custom",
            "custom": custom_json,
            "commit": true,
            "message": "resolve agreed_parse"
        }),
    );
    assert!(!rv_err, "{rv}");
    assert_eq!(rv["remaining_conflicts"], 0);
    assert!(rv["commit_id"].as_str().is_some());

    let reopened = JjProjectRepo::open(alice.root(), VcsIdentity::default()).expect("reopen");
    assert!(reopened.check_project().expect("chk2").ok);
    let (final_db, _) = reopened.load_target_db(&tid).expect("fload");
    assert_eq!(
        final_db.view().function_at(ram(0x1020)).expect("f2").name,
        "agreed_parse"
    );
}

#[test]
fn wal_truncated_tail_mid_commit_crash_and_duplicate_type_id_recovery() {
    let tmp = TmpDir::new("crash");
    let tid = TargetId::new("fw").expect("tid");
    let mut repo = JjProjectRepo::init(&tmp.0, "crash", VcsIdentity::default()).expect("init");
    let db1 = make_base_db();
    let _c1 = repo.commit_target(&tid, &db1, None, "v1").expect("v1");

    // 1. Append a partial truncated trailing WAL frame (simulating crash mid-append).
    let wp = repo.wal_path(&tid);
    let valid_len = fs::metadata(&wp).expect("meta").len();
    {
        let mut f = OpenOptions::new().append(true).open(&wp).expect("open");
        f.write_all(b"GWAL\x01\x00\x40\x00").expect("partial");
    }
    let pending = tmp.0.join(".gndli/wal/fw.pending.snap");
    fs::write(&pending, b"orphan_bytes").expect("orphan");

    let chk = repo.check_project().expect("chk");
    assert!(
        chk.issues
            .iter()
            .any(|i| i.message.contains("truncated trailing WAL")),
        "expected truncated WAL warning: {:?}",
        chk.issues
    );
    let rec = repo.recover_from_wal().expect("rec");
    assert_eq!(rec.truncated_wal_targets, vec!["fw".to_owned()]);
    assert_eq!(fs::metadata(&wp).expect("meta2").len(), valid_len);
    assert!(!pending.exists(), "orphan pending.snap should be removed");

    // 2. Simulate crash after jj commit & pending.snap deletion, before wal_state.toml update.
    let mut db2 = make_base_db();
    {
        let mut tx = db2.begin();
        tx.put_function(
            Function::new(
                FuncId(1),
                ram(0x1000),
                "after_v2",
                prov(ProvenanceKind::User, 9_000, "u"),
            )
            .with_size(Some(16)),
        )
        .expect("f1");
        let _r = tx.commit().expect("c2");
    }
    let c2 = repo.commit_target(&tid, &db2, None, "v2").expect("v2");
    // Roll back wal_state.toml to seq=1 to simulate crash right before saving wal_state.toml.
    let wst_path = tmp.0.join(".gndli/wal_state.toml");
    let wst_text = fs::read_to_string(&wst_path).expect("wst");
    fs::write(
        &wst_path,
        wst_text.replace("last_wal_seq = 2", "last_wal_seq = 1"),
    )
    .expect("write");
    let rec2 = repo.recover_from_wal().expect("rec2");
    assert_eq!(rec2.recovered_targets, vec!["fw".to_owned()]);
    // Must not create a bogus duplicate commit when `@` already matches recovered tree!
    assert_eq!(rec2.commit_id.as_deref(), Some(c2.commit_id.as_str()));

    // 3. Duplicate TypeId & duplicate UID recovery in `type_uids.toml`.
    let uid_path = tmp.0.join("targets/fw/type_uids.toml");
    let orig = fs::read_to_string(&uid_path).expect("uids");
    let mut corrupted = orig.clone();
    corrupted.push_str("\n\"01\" = \"01940000-0000-7000-8000-000000000099\"\n");
    // Duplicate an existing UID under TypeId 99.
    let first_uid = orig
        .lines()
        .find_map(|l| {
            l.split_once('=')
                .map(|(_, r)| r.trim().trim_matches('"').to_owned())
        })
        .expect("uid");
    corrupted.push_str(&format!("99 = \"{first_uid}\"\n"));
    fs::write(&uid_path, &corrupted).expect("corrupt");

    let bad_chk = repo.check_project().expect("bad chk");
    assert!(!bad_chk.ok, "corrupt type_uids.toml must fail check");
    let repaired = repo.repair_duplicate_type_ids(&tid).expect("repair");
    assert!(repaired >= 2, "expected >= 2 repairs, got {repaired}");
    let good_chk = repo.check_project().expect("good chk");
    assert!(good_chk.ok, "issues after repair: {:?}", good_chk.issues);
}

#[test]
fn large_project_scale_600_funcs_1100_types() {
    let tmp = TmpDir::new("scale");
    let tid = TargetId::new("big").expect("tid");
    let mut repo = JjProjectRepo::init(&tmp.0, "scale", VcsIdentity::default()).expect("init");

    let mut db = ProgramDb::new(ArchId::Aarch64, Endianness::Little);
    let p = prov(ProvenanceKind::Loader, 10_000, "loader");
    {
        let mut tx = db.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x10_0000, 0x10_0000).expect("r"),
                Perms::RX,
                ".text",
                None,
                false,
                vec![0xd6, 0x5f, 0x03, 0xc0],
                p.clone(),
            )
            .expect("seg"),
        )
        .expect("add seg");
        let u32_t = tx
            .intern_type(TypeDef::Int {
                bits: 32,
                signed: false,
            })
            .expect("u32");
        let u64_t = tx
            .intern_type(TypeDef::Int {
                bits: 64,
                signed: false,
            })
            .expect("u64");
        for i in 0..1_100u64 {
            let sid = tx.declare_struct(format!("Rec_{i:04}"));
            let fty = if i % 2 == 0 { u32_t } else { u64_t };
            tx.define_struct(
                sid,
                vec![FieldDef {
                    name: "val".to_owned(),
                    offset: 0,
                    ty: fty,
                }],
                if i % 2 == 0 { 4 } else { 8 },
                if i % 2 == 0 { 4 } else { 8 },
                false,
            )
            .expect("def");
        }
        for i in 0..600u64 {
            let _f = tx
                .add_function(
                    ram(0x10_0000 + i * 0x40),
                    format!("fn_{i:04}"),
                    Some(0x30),
                    None,
                    p.clone(),
                )
                .expect("fn");
        }
        for i in 0..200u64 {
            tx.put_annotation(Annotation {
                addr: ram(0x10_0000 + i * 0x40),
                key: "comment".to_owned(),
                text: format!("note {i}"),
                provenance: p.clone(),
            })
            .expect("ann");
        }
        let _r = tx.commit().expect("commit");
    }

    let t0 = Instant::now();
    let base = repo
        .commit_target(&tid, &db, None, "base scale")
        .expect("c");

    // Two concurrent branches editing disjoint functions, then 3-way merge.
    let mut db_a = repo.load_target_db(&tid).expect("la").0;
    {
        let mut tx = db_a.begin();
        tx.put_annotation(Annotation {
            addr: ram(0x10_0000),
            key: "comment.user_a".to_owned(),
            text: "a".to_owned(),
            provenance: prov(ProvenanceKind::User, 9_000, "a"),
        })
        .expect("aa");
        let _r = tx.commit().expect("ca");
    }
    let ca = repo
        .commit_target(&tid, &db_a, None, "branch a")
        .expect("ca");

    repo.checkout(&base.commit_id).expect("co base");
    let mut db_b = repo.load_target_db(&tid).expect("lb").0;
    {
        let mut tx = db_b.begin();
        tx.put_annotation(Annotation {
            addr: ram(0x10_0040),
            key: "comment.user_b".to_owned(),
            text: "b".to_owned(),
            provenance: prov(ProvenanceKind::User, 9_000, "b"),
        })
        .expect("ab");
        let _r = tx.commit().expect("cb");
    }
    let cb = repo
        .commit_target(&tid, &db_b, None, "branch b")
        .expect("cb");

    let merged = repo
        .merge_revs(&ca.commit_id, &cb.commit_id, "merge scale")
        .expect("merge");
    assert!(merged.conflicts.is_empty());
    let chk = repo.check_project().expect("chk");
    assert!(chk.ok, "issues: {:?}", chk.issues);
    let (loaded, _) = repo.load_target_db(&tid).expect("load");
    assert_eq!(loaded.view().functions().count(), 600);
    assert_eq!(loaded.view().types().len(), 1_102);
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_secs() < 120,
        "large-project scale workflow took too long: {elapsed:?}"
    );
}
