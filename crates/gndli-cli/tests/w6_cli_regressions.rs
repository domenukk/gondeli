// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 6B regression tests for `gndli-cli` web server, collab relay WAL/protocol,
//! fail-closed CLI flags, safe atomic I/O, sandbox_os, VCS, and daemon tap socket.

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use gndli_agent::{DecompilePolicy, SandboxMode, StaticStdlibMode};
use gndli_cli::args::{CliCommand, parse_args, wants_json};
use gndli_cli::error::{EXIT_OK, EXIT_RUNTIME, EXIT_USAGE};
use gndli_cli::run_with_io;
use gndli_cli::sandbox_os::build_bwrap_plan;
use gndli_cli::web_srv::{WebConfig, WebServer};
use gndli_cli::ws_relay::{CollabConfig, CollabRelay};
use gndli_loader::PatchMode;
use serde_json::{Value, json};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_dir(label: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "gndli_w6_cli_{label}_{}_{n}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn raw_http(addr: SocketAddr, req: &[u8]) -> (String, Vec<u8>) {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let _w = stream.write_all(req);
    let _f = stream.flush();
    let mut raw = Vec::new();
    let _r = stream.read_to_end(&mut raw);
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or_else(|| panic!("missing CRLFCRLF in response: {raw:?}"));
    (
        String::from_utf8(raw[..split].to_vec()).unwrap(),
        raw[split + 4..].to_vec(),
    )
}

fn ws_connect(addr: SocketAddr, path: &str, key: &str, extra_hdrs: &str) -> (TcpStream, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(3))).unwrap();
    let req = format!(
        "GET {path} HTTP/1.1\r\n\
         Host: 127.0.0.1\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Version: 13\r\n\
         Sec-WebSocket-Key: {key}\r\n\
         {extra_hdrs}\r\n"
    );
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut buf = Vec::new();
    let mut b = [0u8; 1];
    while !buf.ends_with(b"\r\n\r\n") {
        let n = s.read(&mut b).unwrap();
        assert!(n > 0, "EOF during WS handshake");
        buf.push(b[0]);
    }
    (s, String::from_utf8(buf).unwrap())
}

fn send_ws_text(s: &mut TcpStream, text: &str) {
    let payload = text.as_bytes();
    let mut hdr = Vec::with_capacity(14 + payload.len());
    hdr.push(0x81);
    if payload.len() <= 125 {
        hdr.push(0x80 | (payload.len() as u8));
    } else {
        hdr.push(0x80 | 126);
        hdr.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    }
    let mask = [0x12u8, 0x34, 0x56, 0x78];
    hdr.extend_from_slice(&mask);
    for (i, &b) in payload.iter().enumerate() {
        hdr.push(b ^ mask[i & 3]);
    }
    s.write_all(&hdr).unwrap();
    s.flush().unwrap();
}

fn recv_ws_json(s: &mut TcpStream) -> Value {
    let mut hdr = [0u8; 2];
    s.read_exact(&mut hdr).unwrap();
    let len = match hdr[1] & 0x7f {
        n @ 0..=125 => usize::from(n),
        126 => {
            let mut ext = [0u8; 2];
            s.read_exact(&mut ext).unwrap();
            usize::from(u16::from_be_bytes(ext))
        }
        127 => {
            let mut ext = [0u8; 8];
            s.read_exact(&mut ext).unwrap();
            usize::try_from(u64::from_be_bytes(ext)).unwrap()
        }
        _ => unreachable!(),
    };
    let mut body = vec![0u8; len];
    s.read_exact(&mut body).unwrap();
    serde_json::from_slice(&body).unwrap()
}

fn run_cli(args: &[&str]) -> (i32, String, String) {
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_io(args, &mut out, &mut err);
    (
        code,
        String::from_utf8_lossy(&out).into_owned(),
        String::from_utf8_lossy(&err).into_owned(),
    )
}

#[test]
fn web_srv_security_headers_host_pct2f_config_and_pool_split() {
    let root = tmp_dir("web");
    fs::write(root.join("index.html"), b"<p>ok</p>").unwrap();

    // Non-loopback refused without opt-in and forbidden under --secure.
    assert!(
        WebServer::start(
            "0.0.0.0:0",
            WebConfig {
                static_dir: root.clone(),
                ..WebConfig::default()
            }
        )
        .is_err()
    );
    assert!(
        WebServer::start(
            "0.0.0.0:0",
            WebConfig {
                static_dir: root.clone(),
                allow_non_loopback: true,
                sandbox: SandboxMode::Secure,
                ..WebConfig::default()
            }
        )
        .is_err()
    );

    let handle = WebServer::start(
        "127.0.0.1:0",
        WebConfig {
            static_dir: root.clone(),
            max_connections: 1,
            max_ws_connections: 1,
            no_decompile: true,
            ..WebConfig::default()
        },
    )
    .unwrap();
    let addr = handle.local_addr();

    let (head, _) = raw_http(addr, b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
    assert!(head.contains("Content-Security-Policy:"), "{head}");
    assert!(head.contains("X-Frame-Options: DENY"), "{head}");
    assert!(head.contains("Referrer-Policy: no-referrer"), "{head}");
    assert!(
        head.contains("Cross-Origin-Resource-Policy: same-origin"),
        "{head}"
    );
    assert!(head.contains("X-Gndli-Decompile: forbidden"), "{head}");

    // /gndli-config.json advertises no-decompile.
    let (cfg_head, cfg_body) = raw_http(
        addr,
        b"GET /gndli-config.json HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(cfg_head.starts_with("HTTP/1.1 200 OK"), "{cfg_head}");
    let cfg_val: Value = serde_json::from_slice(&cfg_body).unwrap();
    assert_eq!(cfg_val["decompile"], "forbidden");

    // Non-loopback Host rejected (DNS rebinding), duplicate Host rejected 400.
    let (bad_host, _) = raw_http(addr, b"GET / HTTP/1.1\r\nHost: evil.example\r\n\r\n");
    assert!(bad_host.starts_with("HTTP/1.1 403 "), "{bad_host}");
    let (dup_host, _) = raw_http(
        addr,
        b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(dup_host.starts_with("HTTP/1.1 400 "), "{dup_host}");

    // %2f rejected on /workbench%2fws.
    let (pct_head, _) = raw_http(
        addr,
        b"GET /workbench%2fws HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    );
    assert!(pct_head.starts_with("HTTP/1.1 403 "), "{pct_head}");

    // HEAD /workbench/ws returns 405 with Allow: GET.
    let (head_ws, _) = raw_http(
        addr,
        b"HEAD /workbench/ws HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    );
    assert!(head_ws.starts_with("HTTP/1.1 405 "), "{head_ws}");
    assert!(head_ws.contains("Allow: GET\r\n"), "{head_ws}");

    // Filling max_ws_connections=1 must NOT block HTTP (max_connections=1)!
    let (_ws1, h1) = ws_connect(addr, "/workbench/ws", "dGhlIHNhbXBsZSBub25jZQ==", "");
    assert!(h1.starts_with("HTTP/1.1 101 "), "{h1}");
    let (http_ok, _) = raw_http(addr, b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(http_ok.starts_with("HTTP/1.1 200 OK"), "{http_ok}");
    // Second WS exceeds max_ws_connections=1 -> 503.
    let (_ws2, h2) = ws_connect(addr, "/workbench/ws", "x3JJHMbDL1EzLkh9GBhXDw==", "");
    assert!(h2.starts_with("HTTP/1.1 503 "), "{h2}");

    drop(_ws1);
    handle.shutdown();
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn ws_relay_tokenless_subprotocol_shard_broadcast_wal_restart_and_ring_buffer() {
    // Reject comma/space in bearer token.
    assert!(
        CollabRelay::start(
            "127.0.0.1:0",
            CollabConfig {
                bearer_token: Some("bad,tok".to_string()),
                ..CollabConfig::default()
            }
        )
        .is_err()
    );
    assert!(
        CollabRelay::start(
            "127.0.0.1:0",
            CollabConfig {
                bearer_token: Some("bad tok".to_string()),
                ..CollabConfig::default()
            }
        )
        .is_err()
    );

    let dir = tmp_dir("relay_wal");
    let proj = dir.join("proj");
    let handle = CollabRelay::start(
        "127.0.0.1:0",
        CollabConfig {
            project: Some(proj.clone()),
            ..CollabConfig::default()
        },
    )
    .unwrap();
    let addr = handle.local_addr();

    // Tokenless client offering gndli-collab-v1 receives echoed subprotocol.
    let (mut a, ha) = ws_connect(
        addr,
        "/",
        "dGhlIHNhbXBsZSBub25jZQ==",
        "Sec-WebSocket-Protocol: gndli-collab-v1\r\n",
    );
    assert!(ha.starts_with("HTTP/1.1 101 "), "{ha}");
    assert!(
        ha.contains("Sec-WebSocket-Protocol: gndli-collab-v1\r\n"),
        "{ha}"
    );

    let (mut b, hb) = ws_connect(addr, "/", "x3JJHMbDL1EzLkh9GBhXDw==", "");
    assert!(hb.starts_with("HTTP/1.1 101 "), "{hb}");
    assert!(!hb.contains("Sec-WebSocket-Protocol:"), "{hb}");

    send_ws_text(&mut a, r#"{"type":"hello","client":"alice"}"#);
    assert_eq!(recv_ws_json(&mut a)["rev"], 0);
    send_ws_text(&mut b, r#"{"type":"hello","client":"bob"}"#);
    assert_eq!(recv_ws_json(&mut b)["rev"], 0);

    // Push with shard_path + shard_toml -> broadcast carries both fields.
    let shard_path = "targets/relay/shards/comments/000.toml";
    let shard_toml = "[\"0x1000\"]\ntext = \"hi\"\n\n[\"0x1000\".provenance]\nkind = \"User\"\nconfidence_bps = 9000\ntimestamp_ms = 0\n";
    let ops_hex = gndli_agent::encode_hex(br#"{"op":"set_comment","addr":"0x1000","text":"hi"}"#);
    let push = json!({
        "type": "push",
        "base_rev": 0,
        "ops_hex": ops_hex,
        "shard_path": shard_path,
        "shard_toml": shard_toml,
    });
    send_ws_text(&mut a, &push.to_string());
    assert_eq!(recv_ws_json(&mut a)["type"], "ack");
    let bc = recv_ws_json(&mut b);
    assert_eq!(bc["type"], "commit");
    assert_eq!(bc["shard_path"], shard_path);
    assert_eq!(bc["shard_toml"], shard_toml);

    // Trigger conflict so conflict_seq becomes 1.
    let conflict_toml = "[\"0x1000\"]\ntext = \"other\"\n\n[\"0x1000\".provenance]\nkind = \"User\"\nconfidence_bps = 9000\ntimestamp_ms = 0\n";
    let cpush = json!({
        "type": "push",
        "base_rev": 0,
        "ops_hex": "",
        "shard_path": shard_path,
        "shard_toml": conflict_toml,
    });
    send_ws_text(&mut b, &cpush.to_string());
    let mr = recv_ws_json(&mut b);
    assert_eq!(mr["type"], "merge_required", "{mr}");
    assert_eq!(mr["parked_branch"], "conflict/bob-r0-1");
    handle.shutdown();

    // Append torn garbage tail to ws.wal; restart must trim tail and restore rev=1 & conflict_seq=1.
    let wal_path = proj.join(".gndli/relay/ws.wal");
    let mut wf = OpenOptions::new().append(true).open(&wal_path).unwrap();
    wf.write_all(&[0xff, 0x00, 0x00, 0x00, 0xde, 0xad]).unwrap();
    drop(wf);

    let handle2 = CollabRelay::start(
        "127.0.0.1:0",
        CollabConfig {
            project: Some(proj.clone()),
            ..CollabConfig::default()
        },
    )
    .unwrap();
    let (mut c, _) = ws_connect(handle2.local_addr(), "/", "dGhlIHNhbXBsZSBub25jZQ==", "");
    send_ws_text(&mut c, r#"{"type":"hello","client":"carol"}"#);
    let wc = recv_ws_json(&mut c);
    assert_eq!(wc["rev"], 1, "expected restored rev=1, got {wc}");
    send_ws_text(&mut c, r#"{"type":"sync","since_rev":0}"#);
    let snap = recv_ws_json(&mut c);
    assert_eq!(snap["commits"].as_array().unwrap().len(), 1);
    assert_eq!(snap["commits"][0]["shard_path"], shard_path);
    // Next conflict after restart must be conflict_seq=2 (no bookmark collision!).
    send_ws_text(&mut c, &cpush.to_string());
    let mr2 = recv_ws_json(&mut c);
    assert_eq!(mr2["type"], "merge_required", "{mr2}");
    assert_eq!(mr2["parked_branch"], "conflict/carol-r0-2");
    handle2.shutdown();

    // Ring-buffer eviction in memory-only relay: never locks up when pushing many commits.
    let rhandle = CollabRelay::start(
        "127.0.0.1:0",
        CollabConfig {
            max_history_bytes: 1024,
            ..CollabConfig::default()
        },
    )
    .unwrap();
    let (mut r, _) = ws_connect(rhandle.local_addr(), "/", "dGhlIHNhbXBsZSBub25jZQ==", "");
    send_ws_text(&mut r, r#"{"type":"hello","client":"ring"}"#);
    let _wr = recv_ws_json(&mut r);
    let chunk = "ab".repeat(120);
    for rev in 0..12u64 {
        send_ws_text(
            &mut r,
            &json!({"type": "push", "base_rev": rev, "ops_hex": chunk}).to_string(),
        );
        let ack = recv_ws_json(&mut r);
        assert_eq!(ack["type"], "ack", "rev={rev} ack={ack}");
    }
    send_ws_text(&mut r, r#"{"type":"sync","since_rev":0}"#);
    let rsnap = recv_ws_json(&mut r);
    let kept = rsnap["commits"].as_array().unwrap().len();
    assert!(kept > 0 && kept < 12, "expected ring eviction, kept={kept}");
    rhandle.shutdown();

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn dropped_cli_flags_fail_closed_and_new_flags_parse() {
    let dir = tmp_dir("flags");
    let bin = dir.join("dummy.bin");
    fs::write(&bin, [0x90u8, 0x90, 0xc3, 0x00]).unwrap();
    let bin_s = bin.to_str().unwrap();

    // `sys` rejects unsupported user-mode obs flags + `--drcov` + `--attack spectre-v1` + `--gdb --record-ttd=false` with exit 2.
    for extra in [
        vec!["--strace"],
        vec!["--trace-blocks"],
        vec!["--dump-blocks"],
        vec!["--ltrace"],
        vec!["--frontiers"],
        vec!["--jit-stats"],
        vec!["--jit-debug"],
        vec!["--taint"],
        vec!["--sanitize", "asan"],
        vec!["--alloc-mode", "redzone"],
        vec!["--drcov", dir.join("x.drcov").to_str().unwrap()],
        vec!["--attack", "spectre-v1"],
        vec!["--gdb", "127.0.0.1:0", "--record-ttd=false"],
    ] {
        let mut args = vec!["sys", "riscv64_virt"];
        args.extend(extra.iter().copied());
        let (code, _, err) = run_cli(&args);
        assert_eq!(code, EXIT_USAGE, "args={args:?} err={err}");
    }

    // `emu` rejects unexecuted `--attack` modes with exit 2.
    let (code, _, err) = run_cli(&["emu", bin_s, "--attack", "spectre-v1"]);
    assert_eq!(code, EXIT_USAGE, "err={err}");

    // `fuzz --engine builtin` rejects all 9 LibAFL-only flags with exit 2.
    for extra in [
        vec!["--timeout-ms", "1000"],
        vec!["--seed-hex", "4142"],
        vec!["--token-hex", "4142"],
        vec!["--no-calibration"],
        vec!["--colorization"],
        vec!["--no-tokens"],
        vec!["--power-schedule", "fast"],
        vec!["--corpus-dir", dir.to_str().unwrap()],
        vec!["--crashes-dir", dir.to_str().unwrap()],
    ] {
        let mut args = vec!["fuzz", bin_s, "--engine", "builtin"];
        args.extend(extra.iter().copied());
        let (code, _, err) = run_cli(&args);
        assert_eq!(code, EXIT_USAGE, "args={args:?} err={err}");
    }

    // New flags parse cleanly.
    match parse_args(["decompile", bin_s, "--static-stdlib-mode", "idiomatic"]).unwrap() {
        CliCommand::Decompile(d) => assert_eq!(d.static_stdlib_mode, StaticStdlibMode::Idiomatic),
        other => panic!("unexpected {other:?}"),
    }
    match parse_args([
        "verify",
        bin_s,
        "--func",
        "main",
        "--candidate",
        "alt",
        "--z3",
    ])
    .unwrap()
    {
        CliCommand::Verify(v) => {
            assert_eq!(v.func.as_deref(), Some("main"));
            assert_eq!(v.candidate.as_deref(), Some("alt"));
            assert!(v.use_z3);
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["--no-decompile", "web", "--allow-non-loopback"]).unwrap() {
        CliCommand::Web(w) => {
            assert!(w.allow_non_loopback);
            assert_eq!(w.decompile_policy, DecompilePolicy::Forbidden);
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse_args([
        "patch",
        bin_s,
        "--out",
        dir.join("o.bin").to_str().unwrap(),
        "--at",
        "0x0",
        "--hex",
        "aa",
        "--patch-mode",
        "grow-segment",
    ])
    .unwrap()
    {
        CliCommand::Patch(p) => assert_eq!(p.patch_mode, PatchMode::GrowSegment),
        other => panic!("unexpected {other:?}"),
    }
    match parse_args(["sys", "riscv64_virt", "--workbench-ws", "127.0.0.1:0"]).unwrap() {
        CliCommand::Sys(s) => assert_eq!(s.workbench_ws.as_deref(), Some("127.0.0.1:0")),
        other => panic!("unexpected {other:?}"),
    }
    // `--secure` rejects `sys --workbench-ws`.
    let (code, _, err) = run_cli(&[
        "--secure",
        "sys",
        "riscv64_virt",
        "--workbench-ws",
        "127.0.0.1:0",
    ]);
    assert_eq!(code, EXIT_RUNTIME, "err={err}");

    // `patch --bps-out` reports `blake3` (never mislabeled `sha256`).
    let bps = dir.join("d.bps");
    let (code, out, err) = run_cli(&[
        "patch",
        bin_s,
        "--bps-out",
        bps.to_str().unwrap(),
        "--at",
        "0x0",
        "--hex",
        "cc",
        "--json",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let pv: Value = serde_json::from_str(&out).unwrap();
    assert!(
        pv.get("sha256").is_none(),
        "must not emit mislabeled sha256: {pv}"
    );
    let expected_b3 = blake3::hash(&[0xcc, 0x90, 0xc3, 0x00]).to_hex().to_string();
    assert_eq!(pv["blake3"], expected_b3);

    // `patch --patch-mode grow-segment` extends past EOF.
    let grown = dir.join("grown.bin");
    let (code, _, err) = run_cli(&[
        "patch",
        bin_s,
        "--out",
        grown.to_str().unwrap(),
        "--at",
        "0x6",
        "--hex",
        "beef",
        "--patch-mode",
        "grow-segment",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    assert_eq!(
        fs::read(&grown).unwrap(),
        vec![0x90, 0x90, 0xc3, 0x00, 0x00, 0x00, 0xbe, 0xef]
    );

    // Symlink `--out` rejected even in Standard mode.
    #[cfg(unix)]
    {
        let victim = dir.join("victim.bin");
        fs::write(&victim, b"safe").unwrap();
        let link = dir.join("out_link.bin");
        std::os::unix::fs::symlink(&victim, &link).unwrap();
        let (code, _, err) = run_cli(&[
            "patch",
            bin_s,
            "--out",
            link.to_str().unwrap(),
            "--at",
            "0x0",
            "--hex",
            "ff",
        ]);
        assert_ne!(code, EXIT_OK, "expected symlink rejection, err={err}");
        assert_eq!(fs::read(&victim).unwrap(), b"safe");
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn vcs_conflicts_recover_and_index_query_no_decompile() {
    let dir = tmp_dir("vcs");
    let proj = dir.join("p");
    let proj_s = proj.to_str().unwrap();

    let (code, _, err) = run_cli(&["project", "vcs", "init", proj_s]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let (code, out, err) = run_cli(&["project", "vcs", "conflicts", proj_s, "--json"]);
    assert_eq!(code, EXIT_OK, "err={err}");
    assert_eq!(serde_json::from_str::<Value>(&out).unwrap(), json!([]));
    let (code, _, err) = run_cli(&["project", "vcs", "recover", proj_s, "--json"]);
    assert_eq!(code, EXIT_OK, "err={err}");

    // `--custom` parses cleanly on `project vcs resolve`.
    let parsed = parse_args([
        "project",
        "vcs",
        "resolve",
        proj_s,
        "--conflict",
        "c1",
        "--custom",
        "name = \"foo\"",
    ]);
    assert!(parsed.is_ok(), "{parsed:?}");

    // `project index query --no-decompile` strips `decompiled_c_zlib`.
    let idx = dir.join("t.reix");
    {
        let mut w =
            gndli_agent::ReixWriter::create(&idx, gndli_agent::AnalysisPolicy::new()).unwrap();
        w.write_function(gndli_agent::ReixFuncInput {
            target_id: "main".to_string(),
            func_id: 1,
            entry: 0x1000,
            size: 16,
            name: "secret_fn".to_string(),
            stack_locals: Vec::new(),
            source_c_path: None,
            callees: Vec::new(),
            decompiled_c: Some("int secret_fn(void) { return 42; }".to_string()),
        })
        .unwrap();
        let _rep = w.finish().unwrap();
    }
    let idx_s = idx.to_str().unwrap();
    let (code, out_ok, err) = run_cli(&[
        "project",
        "index",
        "query",
        "--index",
        idx_s,
        "--code-name",
        "secret_fn",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let v_ok: Value = serde_json::from_str(&out_ok).unwrap();
    assert!(!v_ok[0]["decompiled_c_zlib"].as_array().unwrap().is_empty());

    let (code, out_nd, err) = run_cli(&[
        "--no-decompile",
        "project",
        "index",
        "query",
        "--index",
        idx_s,
        "--code-name",
        "secret_fn",
    ]);
    assert_eq!(code, EXIT_OK, "err={err}");
    let v_nd: Value = serde_json::from_str(&out_nd).unwrap();
    assert!(v_nd[0]["decompiled_c_zlib"].as_array().unwrap().is_empty());

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn sandbox_os_plan_hardening() {
    // Verify `flag_takes_value` covers newly added value flags so pre-scans skip their values.
    assert!(!wants_json(["sys", "riscv64_virt", "--plugin", "--json"]));
    assert!(!wants_json(["load", "a.bin", "--type-archive", "--json"]));
    assert!(!wants_json([
        "sys",
        "riscv64_virt",
        "--workbench-ws",
        "--json"
    ]));
    assert!(!wants_json(["patch", "a.bin", "--patch-mode", "--json"]));
    assert!(!wants_json([
        "decompile",
        "a.bin",
        "--static-stdlib-mode",
        "--json",
    ]));

    let dir = tmp_dir("sbx");
    let inp = dir.join("a.bin");
    fs::write(&inp, [0x90u8, 0xc3]).unwrap();
    let out_dir = dir.join("exported");
    let exe = std::env::current_exe().unwrap();

    let argv = vec![
        "--secure-os".to_string(),
        "decompile".to_string(),
        inp.to_string_lossy().into_owned(),
        "--format".to_string(),
        "export-c".to_string(),
        "--out".to_string(),
        out_dir.to_string_lossy().into_owned(),
    ];
    let cmd = parse_args(&argv).unwrap();
    let plan = build_bwrap_plan(&exe, &argv, &cmd).unwrap();
    assert!(plan.bwrap_args.contains(&"--disable-userns".to_string()));
    let staged = plan.staged_out_dir.expect("export-c dir must be staged");
    assert_eq!(staged.final_dir, out_dir);
    assert!(
        !out_dir.exists(),
        "final dir must not be created before commit"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&staged.staging_dir)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o700, "staging dir must be 0o700, got {mode:o}");
    }
    let _rm = fs::remove_dir_all(&staged.staging_dir);

    fs::remove_dir_all(&dir).unwrap();
}

#[cfg(unix)]
#[test]
fn serve_daemon_tap_socket_accepts_and_replies() {
    // Keep the Unix domain socket path well below macOS's 104-byte `SUN_LEN` limit
    // (`/var/folders/.../T/` can already be ~50+ bytes on macOS runners).
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let base = if cfg!(target_os = "macos") && PathBuf::from("/tmp").is_dir() {
        PathBuf::from("/tmp")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("gtap_{}_{n}", std::process::id()));
    let _rm = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let sock_path = dir.join("d.s");
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_gndli"))
        .args([
            "serve",
            "daemon",
            "--target",
            "t0",
            "--bind",
            "127.0.0.1:0",
            "--tap-socket",
            sock_path.to_str().unwrap(),
            "--json",
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while !sock_path.exists() && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(sock_path.exists(), "tap socket not created");

    let mut peer =
        gndli_agent::ExternalPeer::connect_tap_socket("test", &sock_path, SandboxMode::Standard)
            .unwrap();
    peer.send_frame(b"hello").unwrap();
    let resp = peer.recv_frame(4096).unwrap().expect("expected tap reply");
    let v: Value = serde_json::from_slice(&resp).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["target"], "t0");
    assert_eq!(v["bytes"], 5);
    drop(peer);

    let _kill = child.kill();
    let _wait = child.wait();
    fs::remove_dir_all(&dir).unwrap();
}
