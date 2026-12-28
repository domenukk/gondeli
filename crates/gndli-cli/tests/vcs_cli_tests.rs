//! Integration tests for `gndli project vcs`, `project index`, `project check`, and the
//! `ws_relay --project` conflict-to-branch bridge.

#![cfg(not(target_arch = "wasm32"))]

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use gndli_agent::vcs::{JjProjectRepo, VcsIdentity};
use gndli_cli::args::{CliCommand, parse_args};
use gndli_cli::error::EXIT_OK;
use gndli_cli::run_with_io;
use gndli_cli::sha1::websocket_accept;
use gndli_cli::ws_relay::{CollabConfig, CollabRelay};
use gndli_core::{
    AddrRange, Address, ArchId, Confidence, DEFAULT_RAM_SPACE, Endianness, FuncId, Function, Perms,
    ProgramDb, Provenance, ProvenanceKind, Segment, TargetId,
};
use serde_json::{Value, json};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TmpDir(PathBuf);
impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("gndli-vcs-cli-{tag}-{}-{n}", std::process::id()));
        fs::create_dir_all(&p).expect("mkdir");
        Self(p)
    }
}
impl Drop for TmpDir {
    fn drop(&mut self) {
        let _rm = fs::remove_dir_all(&self.0);
    }
}

fn run_cli(args: &[&str]) -> (i32, String, String) {
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_io(args.iter().copied(), &mut out, &mut err);
    (
        code,
        String::from_utf8_lossy(&out).into_owned(),
        String::from_utf8_lossy(&err).into_owned(),
    )
}

#[test]
fn project_vcs_index_check_and_policy_gates() {
    let tmp = TmpDir::new("cli");
    let proj = tmp.0.join("soc");
    let ps = proj.to_str().expect("utf8");

    // 1. init + status
    let (c, out, err) = run_cli(&[
        "project",
        "vcs",
        "init",
        ps,
        "--project-name",
        "demo",
        "--name",
        "Alice",
        "--email",
        "alice@example.org",
        "--json",
    ]);
    assert_eq!(c, EXIT_OK, "init err={err}");
    let init_v: Value = serde_json::from_str(&out).expect("json");
    assert_eq!(init_v["dirty_files"], 0);

    // 2. Seed a target via JjProjectRepo and commit v1 & v2.
    let mut repo = JjProjectRepo::open(&proj, VcsIdentity::default()).expect("open");
    let tid = TargetId::new("ap").expect("tid");
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov =
        Provenance::new(ProvenanceKind::User, Confidence::new_clamped(9_000), 0, "u").expect("p");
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
                prov.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        tx.put_function(
            Function::new(
                FuncId(1),
                Address::new(DEFAULT_RAM_SPACE, 0x1000),
                "sub_1000",
                prov.clone(),
            )
            .with_size(Some(16)),
        )
        .expect("f");
        let _r = tx.commit().expect("c");
    }
    let c1 = repo.commit_target(&tid, &db, None, "v1").expect("c1");
    {
        let mut f = db.view().function(FuncId(1)).expect("f").clone();
        f.name = "parse_cmd".to_owned();
        let mut tx = db.begin();
        tx.put_function(f).expect("f");
        let _r = tx.commit().expect("c");
    }
    let c2 = repo.commit_target(&tid, &db, None, "v2").expect("c2");
    drop(repo);

    // 3. branch set/list, log, diff-rev --ir allowed under --no-decompile, --c rejected.
    let (c, _, err) = run_cli(&["project", "vcs", "branch", ps, "set", "release", "--json"]);
    assert_eq!(c, EXIT_OK, "branch set err={err}");
    let (c, out, err) = run_cli(&["project", "vcs", "branch", ps, "list", "--json"]);
    assert_eq!(c, EXIT_OK, "branch list err={err}");
    assert!(out.contains("release"));

    let (c, out, err) = run_cli(&["project", "vcs", "log", ps, "--limit", "5", "--json"]);
    assert_eq!(c, EXIT_OK, "log err={err}");
    assert!(out.contains("v2"));

    let (c, out, err) = run_cli(&[
        "project",
        "vcs",
        "diff-rev",
        ps,
        &c1.commit_id,
        &c2.commit_id,
        "--ir",
        "--no-decompile",
        "--json",
    ]);
    assert_eq!(c, EXIT_OK, "diff-rev --ir err={err}");
    assert!(out.contains("parse_cmd"));

    let (c, _, err) = run_cli(&[
        "project",
        "vcs",
        "diff-rev",
        ps,
        &c1.commit_id,
        &c2.commit_id,
        "--c",
        "--no-decompile",
        "--json",
    ]);
    assert_ne!(
        c, EXIT_OK,
        "expected --no-decompile to block --c; err={err}"
    );

    // 4. --secure forbids push/fetch.
    let (c, _, _) = run_cli(&["--secure", "project", "vcs", "push", ps, "--json"]);
    assert_ne!(c, EXIT_OK);
    let (c, _, _) = run_cli(&["--secure", "project", "vcs", "fetch", ps, "--json"]);
    assert_ne!(c, EXIT_OK);

    // 5. project check passes.
    let (c, out, err) = run_cli(&["project", "check", ps, "--json"]);
    assert_eq!(c, EXIT_OK, "check err={err}");
    let chk: Value = serde_json::from_str(&out).expect("json");
    assert_eq!(chk["ok"], true);

    // 6. project index build (--no-decompile) + query.
    let idx = tmp.0.join("out.reix");
    let is = idx.to_str().expect("utf8");
    let (c, out, err) = run_cli(&[
        "project",
        "index",
        "build",
        ps,
        "--out",
        is,
        "--no-decompile",
        "--json",
    ]);
    assert_eq!(c, EXIT_OK, "index build err={err}");
    let rep: Value = serde_json::from_str(&out).expect("json");
    assert_eq!(rep["func_count"], 1);
    assert_eq!(rep["no_decompile"], true);

    let (c, out, err) = run_cli(&[
        "project",
        "index",
        "query",
        "--index",
        is,
        "--code-name",
        "parse_cmd",
    ]);
    assert_eq!(c, EXIT_OK, "index query err={err}");
    assert!(out.contains("parse_cmd"));

    // 7. merge-driver standalone test.
    let b = tmp.0.join("b.toml");
    let l = tmp.0.join("l.toml");
    let r = tmp.0.join("r.toml");
    let m = tmp.0.join("m.toml");
    fs::write(&b, "").expect("w");
    fs::write(&l, "[\"k1\"]\nv = 1\n").expect("w");
    fs::write(&r, "[\"k2\"]\nv = 2\n").expect("w");
    let (c, _, err) = run_cli(&[
        "project",
        "vcs",
        "merge-driver",
        b.to_str().expect("u"),
        l.to_str().expect("u"),
        r.to_str().expect("u"),
        "--out",
        m.to_str().expect("u"),
        "--json",
    ]);
    assert_eq!(c, EXIT_OK, "merge-driver err={err}");
    let merged_txt = fs::read_to_string(&m).expect("r");
    assert!(merged_txt.contains("k1") && merged_txt.contains("k2"));

    // 8. collab --project flag parsing check.
    match parse_args(["collab", "--project", ps]).expect("parse") {
        CliCommand::Collab(ca) => assert_eq!(ca.project, Some(proj.clone())),
        other => panic!("unexpected {other:?}"),
    }
}

fn connect_ws(addr: SocketAddr, key: &str) -> TcpStream {
    let mut s = TcpStream::connect(addr).expect("connect");
    s.set_read_timeout(Some(Duration::from_secs(5)))
        .expect("rt");
    s.set_write_timeout(Some(Duration::from_secs(5)))
        .expect("wt");
    let req = format!(
        "GET /collab HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
    );
    s.write_all(req.as_bytes()).expect("w");
    s.flush().expect("f");
    let mut resp = Vec::new();
    let mut b = [0u8; 1];
    while !resp.ends_with(b"\r\n\r\n") {
        assert_eq!(s.read(&mut b).expect("r"), 1);
        resp.push(b[0]);
    }
    let txt = String::from_utf8(resp).expect("u");
    assert!(txt.contains(&websocket_accept(key)));
    s
}

fn send_json(s: &mut TcpStream, v: &Value) {
    let payload = serde_json::to_vec(v).expect("ser");
    let mask = [0x11, 0x22, 0x33, 0x44];
    let mut frame = vec![0x81u8];
    if payload.len() <= 125 {
        frame.push(0x80 | payload.len() as u8);
    } else {
        frame.push(0x80 | 126);
        frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    }
    frame.extend_from_slice(&mask);
    for (i, byte) in payload.iter().enumerate() {
        frame.push(byte ^ mask[i & 3]);
    }
    s.write_all(&frame).expect("w");
    s.flush().expect("f");
}

fn recv_json(s: &mut TcpStream) -> Value {
    let mut hdr = [0u8; 2];
    s.read_exact(&mut hdr).expect("hdr");
    let len7 = hdr[1] & 0x7f;
    let len: usize = if len7 <= 125 {
        usize::from(len7)
    } else {
        let mut ext = [0u8; 2];
        s.read_exact(&mut ext).expect("ext");
        usize::from(u16::from_be_bytes(ext))
    };
    let mut buf = vec![0u8; len];
    s.read_exact(&mut buf).expect("body");
    serde_json::from_slice(&buf).expect("json")
}

fn hex_of(s: &str) -> String {
    gndli_agent::encode_hex(s.as_bytes())
}

#[test]
fn ws_relay_project_auto_merges_disjoint_and_parks_conflicts_on_branch() {
    let tmp = TmpDir::new("relay");
    let proj = tmp.0.join("proj");
    let cfg = CollabConfig {
        project: Some(proj.clone()),
        ..CollabConfig::default()
    };
    let handle = CollabRelay::start("127.0.0.1:0", cfg).expect("start");
    let addr = handle.local_addr();

    let mut alice = connect_ws(addr, "dGhlIHNhbXBsZSBub25jZQ==");
    send_json(&mut alice, &json!({ "type": "hello", "client": "alice" }));
    let wa = recv_json(&mut alice);
    assert_eq!(wa["type"], "welcome");
    assert_eq!(wa["rev"], 0);

    let mut bob = connect_ws(addr, "x3JJHMbDL1EzLkh9GBhXDw==");
    send_json(&mut bob, &json!({ "type": "hello", "client": "bob" }));
    let wb = recv_json(&mut bob);
    assert_eq!(wb["type"], "welcome");

    // Alice pushes key `fn_1` on base_rev=0 -> rev 1.
    send_json(
        &mut alice,
        &json!({ "type": "push", "base_rev": 0, "ops_hex": hex_of(r#"{"key":"fn_1","name":"alpha"}"#) }),
    );
    let aa = recv_json(&mut alice);
    assert_eq!(aa["type"], "ack", "aa={aa}");
    assert_eq!(aa["rev"], 1);
    let _bob_bc = recv_json(&mut bob);

    // Bob pushes STALE (base_rev=0) disjoint key `fn_2` -> auto-merged cleanly to rev 2!
    send_json(
        &mut bob,
        &json!({ "type": "push", "base_rev": 0, "ops_hex": hex_of(r#"{"key":"fn_2","name":"beta"}"#) }),
    );
    let ba = recv_json(&mut bob);
    assert_eq!(ba["type"], "ack", "expected auto-merge ack, got {ba}");
    assert_eq!(ba["rev"], 2);
    let _alice_bc = recv_json(&mut alice);

    // Bob pushes STALE (base_rev=0) conflicting key `fn_1` -> parked on sibling jj branch!
    send_json(
        &mut bob,
        &json!({ "type": "push", "base_rev": 0, "ops_hex": hex_of(r#"{"key":"fn_1","name":"conflict_edit"}"#) }),
    );
    let mr = recv_json(&mut bob);
    assert_eq!(
        mr["type"], "merge_required",
        "expected merge_required, got {mr}"
    );
    assert_eq!(mr["expected_rev"], 2);
    assert_eq!(mr["got_base"], 0);
    let branch = mr["parked_branch"].as_str().expect("branch").to_owned();
    assert!(branch.starts_with("conflict/bob-r0-"), "branch={branch}");
    assert_eq!(mr["conflict_count"], 1);

    handle.shutdown();

    // Verify parked branch exists in jj and preserves Bob's conflicting edit, while `main` keeps `alpha` + `beta`.
    let repo = JjProjectRepo::open(&proj, VcsIdentity::default()).expect("open");
    let main_tree = repo.read_tree_files("main").expect("main tree");
    let main_all: String = main_tree
        .values()
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .collect();
    assert!(main_all.contains("alpha") && main_all.contains("beta"));
    assert!(!main_all.contains("conflict_edit"));

    let parked_tree = repo.read_tree_files(&branch).expect("parked tree");
    let parked_all: String = parked_tree
        .values()
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .collect();
    assert!(parked_all.contains("conflict_edit"));

    // Integrity check passes on the relay-backed project!
    let chk = repo.check_project().expect("check");
    assert!(chk.ok, "issues={:?}", chk.issues);
}

#[test]
fn review_470_ws_relay_restart_capacity_guard_and_shard_path() {
    let tmp = TmpDir::new("r470cli");
    let proj = tmp.0.join("proj");

    // 1. Start relay, push a commit, shut down.
    let handle = CollabRelay::start(
        "127.0.0.1:0",
        CollabConfig {
            project: Some(proj.clone()),
            ..CollabConfig::default()
        },
    )
    .expect("start1");
    let mut c1 = connect_ws(handle.local_addr(), "dGhlIHNhbXBsZSBub25jZQ==");
    send_json(&mut c1, &json!({ "type": "hello", "client": "alice" }));
    let _w = recv_json(&mut c1);
    send_json(
        &mut c1,
        &json!({ "type": "push", "base_rev": 0, "ops_hex": hex_of(r#"{"key":"k1","v":1}"#) }),
    );
    assert_eq!(recv_json(&mut c1)["type"], "ack");
    // MAJOR #5: `shard_path` with `.` segment is rejected.
    send_json(
        &mut c1,
        &json!({
            "type": "push",
            "base_rev": 1,
            "ops_hex": "",
            "shard_path": "targets/relay/shards/./000.toml",
            "shard_toml": "[\"x\"]\nv = 1\n"
        }),
    );
    assert_eq!(recv_json(&mut c1)["type"], "error");
    handle.shutdown();

    // 2. BLOCKER #2: `SocWorkspace::open_jj`, `project index build`, AND restarting `CollabRelay`
    //    must all succeed without failing on `.gndli/wal/relay_ws.wal`!
    let _ws = gndli_agent::SocWorkspace::open_jj(&proj, VcsIdentity::default())
        .expect("SocWorkspace::open_jj must succeed after relay push");
    let idx = tmp.0.join("idx.reix");
    let (code, _, err) = run_cli(&[
        "project",
        "index",
        "build",
        proj.to_str().expect("u"),
        "--out",
        idx.to_str().expect("u"),
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "project index build err={err}");

    let handle2 = CollabRelay::start(
        "127.0.0.1:0",
        CollabConfig {
            project: Some(proj.clone()),
            max_history_bytes: 1024,
            ..CollabConfig::default()
        },
    )
    .expect("restart relay must succeed");
    let head_before = JjProjectRepo::open(&proj, VcsIdentity::default())
        .expect("open")
        .head_commit_hex();

    // 3. MAJOR #5: Oversized push exceeding `max_history_bytes` is rejected BEFORE creating a jj commit.
    let mut c2 = connect_ws(handle2.local_addr(), "x3JJHMbDL1EzLkh9GBhXDw==");
    send_json(&mut c2, &json!({ "type": "hello", "client": "bob" }));
    let _w2 = recv_json(&mut c2);
    let huge_hex = "ab".repeat(1200);
    send_json(
        &mut c2,
        &json!({ "type": "push", "base_rev": 0, "ops_hex": huge_hex }),
    );
    assert_eq!(recv_json(&mut c2)["type"], "error");
    handle2.shutdown();

    let head_after = JjProjectRepo::open(&proj, VcsIdentity::default())
        .expect("open")
        .head_commit_hex();
    assert_eq!(
        head_before, head_after,
        "jj HEAD must not advance when push is rejected for history capacity"
    );

    // 4. MAJOR #2: dangling symlink `--project` is rejected by `gndli collab --project`.
    #[cfg(unix)]
    {
        let dangling = tmp.0.join("dangling_proj");
        std::os::unix::fs::symlink(tmp.0.join("does_not_exist"), &dangling).expect("symlink");
        let (code, _, err) = run_cli(&[
            "collab",
            "--bind",
            "127.0.0.1:0",
            "--project",
            dangling.to_str().expect("u"),
        ]);
        assert_ne!(
            code, EXIT_OK,
            "expected dangling symlink rejection; err={err}"
        );
    }
}
