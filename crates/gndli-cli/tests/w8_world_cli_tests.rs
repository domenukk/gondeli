// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-8 `gndli world` CLI argument, sandbox, `SysBoard::ArmVirt`, and HTTP REST server tests.

#![forbid(unsafe_code)]

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use flate2::read::GzDecoder;
use gndli_agent::SandboxMode;
use gndli_cli::args::{
    ALL_SUBCOMMANDS, CliCommand, DEFAULT_WORLD_BIND, DEFAULT_WORLD_QUANTA, SysBoard, WorldCommand,
    parse_args, usage,
};
use gndli_cli::error::{EXIT_OK, EXIT_RUNTIME, EXIT_USAGE};
use gndli_cli::run_with_io;
use gndli_cli::sandbox_os::build_bwrap_plan;
use gndli_cli::world_srv::{MAX_WORLD_JSON_BODY_BYTES, WorldServer, WorldServerConfig};
use serde_json::Value;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

const EMPTY_WORLD_SPEC_TOML: &str = "quantum_ps = 1000000\nstopped = true\n";
const EMPTY_WORLD_SPEC_JSON: &str = "{\"quantum_ps\":2000000,\"stopped\":true}";

fn make_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gndli_w8_world_{label}_{}_{seq}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct HttpResp {
    status: u16,
    head: String,
    body: Vec<u8>,
}

fn raw_http(addr: SocketAddr, req: &[u8]) -> HttpResp {
    let mut stream = TcpStream::connect(addr).expect("connect to WorldServer");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream.write_all(req).unwrap();
    stream.flush().unwrap();

    let mut raw = Vec::new();
    let _n = stream.read_to_end(&mut raw).unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response missing CRLFCRLF");
    let head = std::str::from_utf8(&raw[..split]).unwrap().to_string();
    let body = raw[split + 4..].to_vec();
    let first_line = head.lines().next().unwrap_or("");
    let status = first_line
        .split_whitespace()
        .nth(1)
        .map_or(0, |s| s.parse::<u16>().unwrap_or(0));
    HttpResp { status, head, body }
}

fn http_req(addr: SocketAddr, method: &str, target: &str, headers: &str, body: &[u8]) -> HttpResp {
    let mut req = format!(
        "{method} {target} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n{headers}\r\n",
        body.len()
    )
    .into_bytes();
    req.extend_from_slice(body);
    raw_http(addr, &req)
}

fn header_value<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    for line in head.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case(name)
        {
            return Some(v.trim());
        }
    }
    None
}

#[test]
fn parse_world_subcommands_and_arm_virt_board() {
    assert!(ALL_SUBCOMMANDS.contains(&"world"));
    assert!(usage(None).contains("world"));
    assert!(usage(Some("world")).contains("inspect-snapshot"));
    assert!(usage(Some("sys")).contains("arm_virt"));
    assert_eq!(
        parse_args(["world", "--help"]).unwrap(),
        CliCommand::Help(Some("world"))
    );

    match parse_args(["sys", "arm_virt"]).unwrap() {
        CliCommand::Sys(s) => {
            assert_eq!(s.board, SysBoard::ArmVirt);
            assert_eq!(s.board.as_str(), "arm_virt");
        }
        other => panic!("unexpected {other:?}"),
    }

    match parse_args(["world", "run", "net.toml"]).unwrap() {
        CliCommand::World(WorldCommand::Run(r)) => {
            assert_eq!(r.spec, PathBuf::from("net.toml"));
            assert_eq!(r.quanta, DEFAULT_WORLD_QUANTA);
            assert_eq!(r.save_snapshot, None);
            assert_eq!(r.load_snapshot, None);
            assert_eq!(r.sleigh_dir, None);
            assert_eq!(r.cache_dir, None);
            assert!(!r.json);
            assert_eq!(r.sandbox, SandboxMode::Standard);
        }
        other => panic!("unexpected {other:?}"),
    }

    match parse_args([
        "world",
        "run",
        "net.toml",
        "--quanta=42",
        "--save-snapshot",
        "out.snap",
        "--load-snapshot=in.snap",
        "--isa-dir",
        "/tmp/isa",
        "--cache-dir",
        "/tmp/cache",
        "--json",
    ])
    .unwrap()
    {
        CliCommand::World(WorldCommand::Run(r)) => {
            assert_eq!(r.quanta, 42);
            assert_eq!(r.save_snapshot, Some(PathBuf::from("out.snap")));
            assert_eq!(r.load_snapshot, Some(PathBuf::from("in.snap")));
            assert_eq!(r.sleigh_dir, Some(PathBuf::from("/tmp/isa")));
            assert_eq!(r.cache_dir, Some(PathBuf::from("/tmp/cache")));
            assert!(r.json);
        }
        other => panic!("unexpected {other:?}"),
    }

    match parse_args([
        "world",
        "status",
        "net.json",
        "--sleigh-dir",
        "/tmp/sleigh",
        "--cache",
        "/tmp/c",
        "--secure",
    ])
    .unwrap()
    {
        CliCommand::World(WorldCommand::Status(s)) => {
            assert_eq!(s.spec, PathBuf::from("net.json"));
            assert_eq!(s.sleigh_dir, Some(PathBuf::from("/tmp/sleigh")));
            assert_eq!(s.cache_dir, Some(PathBuf::from("/tmp/c")));
            assert_eq!(s.sandbox, SandboxMode::Secure);
        }
        other => panic!("unexpected {other:?}"),
    }

    match parse_args(["world", "inspect-snapshot", "state.wsnap", "--json"]).unwrap() {
        CliCommand::World(WorldCommand::InspectSnapshot(i)) => {
            assert_eq!(i.path, PathBuf::from("state.wsnap"));
            assert!(i.json);
        }
        other => panic!("unexpected {other:?}"),
    }

    match parse_args([
        "world",
        "serve",
        "net.toml",
        "--bind",
        "127.0.0.1:0",
        "--allow-non-loopback",
        "--token",
        "s3cr3t",
        "--allow-origin",
        "https://ui.example",
        "--isa-dir",
        "/tmp/isa",
        "--cache-dir",
        "/tmp/cache",
        "--static-dir",
        "/tmp/web",
        "--wasm",
        "/tmp/gndli_web.wasm",
        "--no-decompile",
        "--json",
    ])
    .unwrap()
    {
        CliCommand::World(WorldCommand::Serve(s)) => {
            assert_eq!(s.spec, Some(PathBuf::from("net.toml")));
            assert_eq!(s.bind, "127.0.0.1:0");
            assert!(s.allow_non_loopback);
            assert_eq!(s.token.as_deref(), Some("s3cr3t"));
            assert_eq!(s.allow_origins, vec!["https://ui.example".to_string()]);
            assert_eq!(s.sleigh_dir, Some(PathBuf::from("/tmp/isa")));
            assert_eq!(s.cache_dir, Some(PathBuf::from("/tmp/cache")));
            assert_eq!(s.static_dir, Some(PathBuf::from("/tmp/web")));
            assert_eq!(s.wasm, Some(PathBuf::from("/tmp/gndli_web.wasm")));
            assert!(s.no_decompile);
            assert!(s.json);
        }
        other => panic!("unexpected {other:?}"),
    }

    match parse_args(["world", "serve", "net.toml"]).unwrap() {
        CliCommand::World(WorldCommand::Serve(s)) => {
            assert_eq!(s.bind, DEFAULT_WORLD_BIND);
            assert!(!s.allow_non_loopback);
            assert!(!s.no_decompile);
        }
        other => panic!("unexpected {other:?}"),
    }

    assert!(parse_args(["world"]).is_err());
    assert!(parse_args(["world", "bogus"]).is_err());
    assert!(parse_args(["world", "serve"]).is_err());
    assert!(parse_args(["world", "run"]).is_err());
    assert!(parse_args(["world", "inspect-snapshot"]).is_err());
}

#[test]
fn world_serve_rejects_secure_and_non_loopback() {
    let err_secure = WorldServer::start(
        "127.0.0.1:0",
        EMPTY_WORLD_SPEC_TOML,
        WorldServerConfig {
            sandbox: SandboxMode::Secure,
            ..WorldServerConfig::default()
        },
    )
    .err()
    .expect("secure mode must reject world serve");
    assert!(
        err_secure.to_string().contains("sandbox violation"),
        "err={err_secure}"
    );

    let err_non_lo = WorldServer::start(
        "0.0.0.0:0",
        EMPTY_WORLD_SPEC_TOML,
        WorldServerConfig::default(),
    )
    .err()
    .expect("non-loopback without flag must be rejected");
    assert_eq!(err_non_lo.exit_code(), EXIT_USAGE);

    // CLI entry point also rejects `world serve --secure`.
    let dir = make_temp_dir("secure_cli");
    let spec_path = dir.join("world.toml");
    fs::write(&spec_path, EMPTY_WORLD_SPEC_TOML).unwrap();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_io(
        [
            "world",
            "serve",
            spec_path.to_str().unwrap(),
            "--secure",
            "--bind",
            "127.0.0.1:0",
        ],
        &mut out,
        &mut err,
    );
    assert_eq!(code, EXIT_RUNTIME);
    assert!(
        String::from_utf8_lossy(&err).contains("sandbox violation"),
        "stderr={}",
        String::from_utf8_lossy(&err)
    );

    // `--secure-os` bwrap plan fails closed on `world serve`.
    let argv = vec![
        "--secure-os".to_string(),
        "world".to_string(),
        "serve".to_string(),
        spec_path.to_string_lossy().into_owned(),
    ];
    let cmd = parse_args(&argv).unwrap();
    let exe = std::env::current_exe().unwrap();
    let plan_err = build_bwrap_plan(&exe, &argv, &cmd).unwrap_err();
    assert!(plan_err.to_string().contains("sandbox violation"));

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn world_cli_status_run_and_inspect_snapshot_roundtrip() {
    let dir = make_temp_dir("cli_rt");
    let spec_path = dir.join("world.toml");
    let snap_path = dir.join("saved.wsnap");
    fs::write(&spec_path, EMPTY_WORLD_SPEC_TOML).unwrap();

    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run_with_io(
        ["world", "status", spec_path.to_str().unwrap(), "--json"],
        &mut out,
        &mut err,
    );
    assert_eq!(code, EXIT_OK, "stderr={}", String::from_utf8_lossy(&err));
    let st: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(st["ok"], true);
    assert_eq!(st["status"]["stopped"], true);

    out.clear();
    err.clear();
    let code = run_with_io(
        [
            "world",
            "run",
            spec_path.to_str().unwrap(),
            "--quanta",
            "3",
            "--save-snapshot",
            snap_path.to_str().unwrap(),
            "--json",
        ],
        &mut out,
        &mut err,
    );
    assert_eq!(code, EXIT_OK, "stderr={}", String::from_utf8_lossy(&err));
    let run_val: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(run_val["ok"], true);
    assert!(snap_path.is_file());

    out.clear();
    err.clear();
    let code = run_with_io(
        [
            "world",
            "inspect-snapshot",
            snap_path.to_str().unwrap(),
            "--json",
        ],
        &mut out,
        &mut err,
    );
    assert_eq!(code, EXIT_OK, "stderr={}", String::from_utf8_lossy(&err));
    let insp: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(insp["ok"], true);
    assert_eq!(insp["valid"], true);
    assert!(insp["bytes"].as_u64().unwrap() > 0);
    assert_eq!(insp["blake3"].as_str().unwrap().len(), 64);

    // `--save-snapshot` rejected under `--secure`.
    out.clear();
    err.clear();
    let code = run_with_io(
        [
            "world",
            "run",
            spec_path.to_str().unwrap(),
            "--secure",
            "--save-snapshot",
            snap_path.to_str().unwrap(),
        ],
        &mut out,
        &mut err,
    );
    assert_eq!(code, EXIT_RUNTIME);

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn world_server_rest_lifecycle_snapshots_and_security() {
    let handle = WorldServer::start(
        "127.0.0.1:0",
        EMPTY_WORLD_SPEC_TOML,
        WorldServerConfig {
            bearer_token: Some("tok-wave8-secret".to_string()),
            ..WorldServerConfig::default()
        },
    )
    .expect("start world server");
    assert!(!handle.has_static_ui());
    let addr = handle.local_addr();
    let auth = "Authorization: Bearer tok-wave8-secret\r\n";

    // No static dir -> 404 on `/`.
    let root_r = http_req(addr, "GET", "/", "", b"");
    assert_eq!(root_r.status, 404);

    // Missing or wrong bearer token -> 401.
    let unauth = http_req(addr, "GET", "/api/world/status", "", b"");
    assert_eq!(unauth.status, 401);
    assert!(header_value(&unauth.head, "www-authenticate").is_some());
    let bad_tok = http_req(
        addr,
        "GET",
        "/api/world/status",
        "Authorization: Bearer wrong\r\n",
        b"",
    );
    assert_eq!(bad_tok.status, 401);

    // DNS rebinding Host -> 403; duplicate Host -> 400.
    let bad_host = raw_http(
        addr,
        b"GET /api/world/status HTTP/1.1\r\nHost: evil.example\r\n\r\n",
    );
    assert_eq!(bad_host.status, 403);
    let dup_host = raw_http(
        addr,
        b"GET /api/world/status HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: localhost\r\n\r\n",
    );
    assert_eq!(dup_host.status, 400);

    // Bad Origin -> 403.
    let bad_origin = http_req(
        addr,
        "GET",
        "/api/world/status",
        "Origin: https://evil.example\r\nAuthorization: Bearer tok-wave8-secret\r\n",
        b"",
    );
    assert_eq!(bad_origin.status, 403);

    // Loopback Origin -> CORS headers; OPTIONS preflight succeeds 204 without token.
    let opt_r = http_req(
        addr,
        "OPTIONS",
        "/api/world/status",
        "Origin: http://127.0.0.1:8080\r\n",
        b"",
    );
    assert_eq!(opt_r.status, 204);
    assert_eq!(
        header_value(&opt_r.head, "access-control-allow-origin"),
        Some("http://127.0.0.1:8080")
    );
    assert_eq!(
        header_value(&opt_r.head, "cross-origin-resource-policy"),
        Some("cross-origin")
    );
    assert_eq!(header_value(&opt_r.head, "vary"), Some("Origin"));

    // GET /api/world/status -> 200 with Cache-Control: no-store.
    let st_hdrs = format!("Origin: http://localhost:5173\r\n{auth}");
    let st_r = http_req(addr, "GET", "/api/world/status", &st_hdrs, b"");
    assert_eq!(
        st_r.status,
        200,
        "body={}",
        String::from_utf8_lossy(&st_r.body)
    );
    assert_eq!(header_value(&st_r.head, "cache-control"), Some("no-store"));
    assert_eq!(
        header_value(&st_r.head, "access-control-allow-origin"),
        Some("http://localhost:5173")
    );
    let st_json: Value = serde_json::from_slice(&st_r.body).unwrap();
    assert_eq!(st_json["ok"], true);
    assert_eq!(st_json["status"]["stopped"], true);

    // Start / stop / step / reset lifecycle.
    let start_r = http_req(addr, "POST", "/api/world/start", auth, b"");
    assert_eq!(start_r.status, 200);
    let stop_r = http_req(addr, "POST", "/api/world/stop", auth, b"{}");
    assert_eq!(stop_r.status, 200);
    let stop_val: Value = serde_json::from_slice(&stop_r.body).unwrap();
    assert_eq!(stop_val["status"]["stopped"], true);

    let step_r = http_req(addr, "POST", "/api/world/step", auth, b"{\"quanta\":2}");
    assert_eq!(step_r.status, 200);
    let step_val: Value = serde_json::from_slice(&step_r.body).unwrap();
    assert_eq!(step_val["ok"], true);
    assert!(step_val["report"].is_object());

    // Snapshot / list / blob / reset / import / restore round-trip.
    let snap_r = http_req(
        addr,
        "POST",
        "/api/world/snapshot",
        auth,
        b"{\"name\":\"s1\"}",
    );
    assert_eq!(snap_r.status, 200);
    let snap_val: Value = serde_json::from_slice(&snap_r.body).unwrap();
    assert_eq!(snap_val["kind"], "world");
    assert_eq!(snap_val["name"], "s1");

    let list_r = http_req(addr, "GET", "/api/world/snapshots", auth, b"");
    assert_eq!(list_r.status, 200);
    let list_val: Value = serde_json::from_slice(&list_r.body).unwrap();
    assert_eq!(list_val["world"], serde_json::json!(["s1"]));

    let blob_r = http_req(addr, "GET", "/api/world/snapshot-blob?name=s1", auth, b"");
    assert_eq!(blob_r.status, 200);
    assert_eq!(
        header_value(&blob_r.head, "content-type"),
        Some("application/octet-stream")
    );
    assert!(!blob_r.body.is_empty());

    let miss_blob = http_req(addr, "GET", "/api/world/snapshot-blob?name=nope", auth, b"");
    assert_eq!(miss_blob.status, 404);

    let reset_r = http_req(addr, "POST", "/api/world/reset", auth, b"");
    assert_eq!(reset_r.status, 200);

    let imp_r = http_req(
        addr,
        "POST",
        "/api/world/snapshot-import?name=s2&restore=true",
        auth,
        &blob_r.body,
    );
    assert_eq!(
        imp_r.status,
        200,
        "body={}",
        String::from_utf8_lossy(&imp_r.body)
    );
    let imp_val: Value = serde_json::from_slice(&imp_r.body).unwrap();
    assert_eq!(imp_val["name"], "s2");
    assert_eq!(imp_val["bytes"], blob_r.body.len());

    let rest_r = http_req(
        addr,
        "POST",
        "/api/world/restore",
        auth,
        b"{\"name\":\"s1\"}",
    );
    assert_eq!(rest_r.status, 200);

    // load-spec wrapper replaces world and clears bookmarks.
    let wrapper = serde_json::json!({ "spec": EMPTY_WORLD_SPEC_JSON })
        .to_string()
        .into_bytes();
    let load_r = http_req(addr, "POST", "/api/world/load-spec", auth, &wrapper);
    assert_eq!(load_r.status, 200);
    let load_val: Value = serde_json::from_slice(&load_r.body).unwrap();
    assert_eq!(load_val["status"]["quantum_ps"], 2_000_000);
    let list_after = http_req(addr, "GET", "/api/world/snapshots", auth, b"");
    let list_after_val: Value = serde_json::from_slice(&list_after.body).unwrap();
    assert_eq!(list_after_val["world"], serde_json::json!([]));

    // Oversized Content-Length -> 413, chunked -> 501, duplicate Content-Length -> 400.
    let too_big_req = format!(
        "POST /api/world/start HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth}Content-Length: {}\r\n\r\n",
        MAX_WORLD_JSON_BODY_BYTES + 1
    );
    let big_r = raw_http(addr, too_big_req.as_bytes());
    assert_eq!(big_r.status, 413);

    let chunk_req = format!(
        "POST /api/world/start HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth}Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
    );
    let chunk_r = raw_http(addr, chunk_req.as_bytes());
    assert_eq!(chunk_r.status, 501);

    let dup_cl_req = format!(
        "POST /api/world/start HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth}Content-Length: 2\r\nContent-Length: 2\r\n\r\n{{}}"
    );
    let dup_cl_r = raw_http(addr, dup_cl_req.as_bytes());
    assert_eq!(dup_cl_r.status, 400);

    // Unknown machine on /api/world/frame -> 404.
    let frame_r = http_req(addr, "GET", "/api/world/frame?machine=missing", auth, b"");
    assert_eq!(frame_r.status, 404);

    handle.shutdown();
}

#[test]
fn world_server_serves_static_ui_config_etag_and_gzip() {
    let dir = make_temp_dir("static_ui");
    let js_body = "console.log('gndli world ui');\n".repeat(64);
    fs::write(dir.join("index.html"), b"<!doctype html><title>W</title>").unwrap();
    fs::write(dir.join("app.js"), js_body.as_bytes()).unwrap();

    let handle = WorldServer::start(
        "127.0.0.1:0",
        EMPTY_WORLD_SPEC_TOML,
        WorldServerConfig {
            static_dir: Some(dir.clone()),
            no_decompile: true,
            ..WorldServerConfig::default()
        },
    )
    .expect("start world server with static dir");
    assert!(handle.has_static_ui());
    let addr = handle.local_addr();

    let cfg_r = http_req(addr, "GET", "/gndli-config.json", "", b"");
    assert_eq!(cfg_r.status, 200);
    assert_eq!(header_value(&cfg_r.head, "cache-control"), Some("no-store"));
    let cfg_val: Value = serde_json::from_slice(&cfg_r.body).unwrap();
    assert_eq!(cfg_val["world_api"], true);
    assert_eq!(cfg_val["decompile"], "forbidden");

    let csp = header_value(&cfg_r.head, "content-security-policy").unwrap();
    assert!(csp.contains("http://127.0.0.1:*"), "csp={csp}");
    assert!(csp.contains("http://localhost:*"), "csp={csp}");
    assert!(!csp.contains("[::1]:*"), "invalid CSP source: {csp}");

    // Unconfigured /kernels/index.json and /isa/index.json return 200 [] (no browser 404 noise),
    // while individual missing files still return 404.
    for idx_path in ["/kernels/index.json", "/isa/index.json"] {
        let ir = http_req(addr, "GET", idx_path, "", b"");
        assert_eq!(ir.status, 200, "{idx_path}: {}", ir.head);
        assert_eq!(ir.body, b"[]");
    }
    assert_eq!(
        http_req(addr, "GET", "/kernels/missing.bin", "", b"").status,
        404
    );
    assert_eq!(
        http_req(addr, "GET", "/isa/missing.gisa", "", b"").status,
        404
    );

    // Uncapped quanta/insns and out-of-range vlan_id are rejected with 400.
    let huge_q = format!("{{\"quanta\":{}}}", u64::MAX);
    assert_eq!(
        http_req(addr, "POST", "/api/world/run", "", huge_q.as_bytes()).status,
        400
    );
    assert_eq!(
        http_req(addr, "POST", "/api/world/step", "", huge_q.as_bytes()).status,
        400
    );
    let huge_mq = format!("{{\"machine\":\"m0\",\"quanta\":{}}}", u64::MAX);
    assert_eq!(
        http_req(
            addr,
            "POST",
            "/api/world/step-machine",
            "",
            huge_mq.as_bytes()
        )
        .status,
        400
    );
    let huge_ci = format!("{{\"machine\":\"m0\",\"chip\":0,\"insns\":{}}}", u64::MAX);
    assert_eq!(
        http_req(addr, "POST", "/api/world/step-chip", "", huge_ci.as_bytes()).status,
        400
    );
    assert_eq!(
        http_req(
            addr,
            "POST",
            "/api/world/step-chip",
            "",
            b"{\"machine\":\"m0\",\"chip\":0,\"insns\":0}"
        )
        .status,
        400
    );
    assert_eq!(
        http_req(
            addr,
            "POST",
            "/api/world/link-profile",
            "",
            b"{\"switch\":\"sw0\",\"port\":0,\"vlan_id\":5000}"
        )
        .status,
        400
    );

    let gz_r = raw_http(
        addr,
        b"GET /app.js HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept-Encoding: gzip\r\n\r\n",
    );
    assert_eq!(gz_r.status, 200);
    assert_eq!(header_value(&gz_r.head, "content-encoding"), Some("gzip"));
    let etag = header_value(&gz_r.head, "etag")
        .expect("missing ETag")
        .to_string();
    let mut dec = GzDecoder::new(gz_r.body.as_slice());
    let mut inflated = Vec::new();
    let _n = dec.read_to_end(&mut inflated).unwrap();
    assert_eq!(inflated, js_body.as_bytes());

    let inm_req = format!(
        "GET /app.js HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept-Encoding: gzip\r\nIf-None-Match: {etag}\r\n\r\n"
    );
    let r304 = raw_http(addr, inm_req.as_bytes());
    assert_eq!(r304.status, 304);

    handle.shutdown();

    // WebServer also returns 200 [] for unconfigured catalog indexes in standard mode and 403 in --secure.
    let ws_std = gndli_cli::web_srv::WebServer::start(
        "127.0.0.1:0",
        gndli_cli::web_srv::WebConfig {
            static_dir: dir.clone(),
            ..gndli_cli::web_srv::WebConfig::default()
        },
    )
    .expect("start std web");
    let wa = ws_std.local_addr();
    for idx_path in ["/kernels/index.json", "/isa/index.json"] {
        let ir = http_req(wa, "GET", idx_path, "", b"");
        assert_eq!(ir.status, 200, "web std {idx_path}: {}", ir.head);
        assert_eq!(ir.body, b"[]");
    }
    ws_std.shutdown();

    let ws_sec = gndli_cli::web_srv::WebServer::start(
        "127.0.0.1:0",
        gndli_cli::web_srv::WebConfig {
            static_dir: dir.clone(),
            sandbox: SandboxMode::Secure,
            ..gndli_cli::web_srv::WebConfig::default()
        },
    )
    .expect("start sec web");
    let wsa = ws_sec.local_addr();
    for idx_path in ["/kernels/index.json", "/isa/index.json"] {
        let ir = http_req(wsa, "GET", idx_path, "", b"");
        assert_eq!(ir.status, 403, "web sec {idx_path}: {}", ir.head);
    }
    ws_sec.shutdown();

    fs::remove_dir_all(&dir).unwrap();
}

struct FrameStubDecoder {
    info: gndli_agent::gndli_sleigh::IsaInfo,
}

impl FrameStubDecoder {
    fn new() -> Self {
        use gndli_agent::gndli_sleigh::{ContextState, IsaInfo, RegisterMap, SpaceDef};
        use gndli_core::{AddressSpaceId, AddressSpaceKind, ArchId, Endianness};
        const CONST_SP: AddressSpaceId = AddressSpaceId(0);
        const RAM_SP: AddressSpaceId = AddressSpaceId(1);
        const REG_SP: AddressSpaceId = AddressSpaceId(2);
        const FRAME_ARCH_TAG: u32 = 0x4652_4d31;
        let info = IsaInfo {
            language_id: "frame-stub:LE:64:default".to_string(),
            arch: ArchId::Custom(FRAME_ARCH_TAG),
            endian: Endianness::Little,
            addr_bits: 64,
            spaces: vec![
                SpaceDef {
                    id: CONST_SP,
                    name: "const".to_string(),
                    kind: AddressSpaceKind::Constant,
                    addr_bytes: 8,
                    wordsize: 1,
                    is_default: false,
                    big_endian: false,
                },
                SpaceDef {
                    id: RAM_SP,
                    name: "ram".to_string(),
                    kind: AddressSpaceKind::Ram,
                    addr_bytes: 8,
                    wordsize: 1,
                    is_default: true,
                    big_endian: false,
                },
                SpaceDef {
                    id: REG_SP,
                    name: "register".to_string(),
                    kind: AddressSpaceKind::Register,
                    addr_bytes: 4,
                    wordsize: 1,
                    is_default: false,
                    big_endian: false,
                },
            ],
            default_space: RAM_SP,
            const_space: CONST_SP,
            register_space: REG_SP,
            unique_space: REG_SP,
            registers: RegisterMap::new(REG_SP, Vec::new()),
            context_fields: Vec::new(),
            user_ops: Vec::new(),
            program_counter: None,
            stack_pointer: None,
            default_context: ContextState::ZERO,
            noflow_mask: ContextState::ZERO,
            max_inst_len: 4,
            unique_base: 0,
            unique_mask: 0,
        };
        Self { info }
    }
}

impl gndli_agent::gndli_sleigh::Decoder for FrameStubDecoder {
    fn isa_info(&self) -> &gndli_agent::gndli_sleigh::IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x3cu8; 32]
    }

    fn decode(
        &self,
        addr: gndli_core::Address,
        bytes: &[u8],
        _ctx: gndli_agent::gndli_sleigh::ContextState,
    ) -> Result<gndli_agent::gndli_sleigh::DecodedInst, gndli_agent::gndli_sleigh::SleighError>
    {
        Err(gndli_agent::gndli_sleigh::SleighError::NoMatch {
            addr,
            available: bytes.len(),
        })
    }
}

fn assert_gdfb_dims(body: &[u8], width: u32, height: u32) {
    const HEADER_LEN: usize = 12;
    const BYTES_PER_PIXEL: usize = 4;
    let expected_len = HEADER_LEN + (width as usize) * (height as usize) * BYTES_PER_PIXEL;
    assert_eq!(body.len(), expected_len, "unexpected GDFB length");
    assert_eq!(&body[0..4], b"GDFB");
    assert_eq!(u32::from_le_bytes(body[4..8].try_into().unwrap()), width);
    assert_eq!(u32::from_le_bytes(body[8..12].try_into().unwrap()), height);
}

#[test]
fn world_server_frame_routes_to_requested_chip() {
    use gndli_agent::gndli_system::{
        Chip, ChipConfig, ChipId, Machine, WorldRuntime, attach_virtio_gpu,
    };
    use std::sync::Arc;
    const GPU_BASE: u64 = 0x1000_5000;
    const SECONDARY_W: u32 = 16;
    const SECONDARY_H: u32 = 8;
    const DUAL_PRIMARY_W: u32 = 32;
    const DUAL_PRIMARY_H: u32 = 12;
    const DUAL_SECONDARY_W: u32 = 8;
    const DUAL_SECONDARY_H: u32 = 4;

    let dec: Arc<dyn gndli_agent::gndli_sleigh::Decoder> = Arc::new(FrameStubDecoder::new());

    // Machine `one`: chip 0 has no GPU; chip 1 (`gpu1`) has a 16x8 VirtioGpu.
    let mut one = Machine::new();
    one.add_chip(Chip::new(ChipConfig::new(ChipId(0), "cpu0"), Arc::clone(&dec)).unwrap())
        .unwrap();
    one.add_chip(Chip::new(ChipConfig::new(ChipId(1), "gpu1"), Arc::clone(&dec)).unwrap())
        .unwrap();
    attach_virtio_gpu(
        &mut one,
        ChipId(1),
        GPU_BASE,
        None,
        SECONDARY_W,
        SECONDARY_H,
    )
    .unwrap();

    // Machine `two`: distinct VirtioGpu dimensions on chip 0 (32x12) and chip 1 (8x4).
    let mut two = Machine::new();
    two.add_chip(Chip::new(ChipConfig::new(ChipId(0), "ap0"), Arc::clone(&dec)).unwrap())
        .unwrap();
    two.add_chip(Chip::new(ChipConfig::new(ChipId(1), "disp1"), dec).unwrap())
        .unwrap();
    attach_virtio_gpu(
        &mut two,
        ChipId(0),
        GPU_BASE,
        None,
        DUAL_PRIMARY_W,
        DUAL_PRIMARY_H,
    )
    .unwrap();
    attach_virtio_gpu(
        &mut two,
        ChipId(1),
        GPU_BASE,
        None,
        DUAL_SECONDARY_W,
        DUAL_SECONDARY_H,
    )
    .unwrap();

    let mut world = WorldRuntime::new();
    world.add_machine("one", one).unwrap();
    world.add_machine("two", two).unwrap();
    world.stop_world();

    let handle =
        WorldServer::start_with_world("127.0.0.1:0", world, WorldServerConfig::default()).unwrap();
    let addr = handle.local_addr();

    assert_eq!(
        http_req(addr, "GET", "/api/world/frame?machine=one", "", b"").status,
        204
    );
    assert_eq!(
        http_req(addr, "GET", "/api/world/frame?machine=one&chip=0", "", b"").status,
        204
    );
    let r_one_1 = http_req(addr, "GET", "/api/world/frame?machine=one&chip=1", "", b"");
    assert_eq!(r_one_1.status, 200);
    assert_gdfb_dims(&r_one_1.body, SECONDARY_W, SECONDARY_H);

    let r_one_name = http_req(
        addr,
        "GET",
        "/api/world/frame?machine=one&chip=gpu1",
        "",
        b"",
    );
    assert_eq!(r_one_name.status, 200);
    assert_gdfb_dims(&r_one_name.body, SECONDARY_W, SECONDARY_H);

    let r_two_def = http_req(addr, "GET", "/api/world/frame?machine=two", "", b"");
    assert_eq!(r_two_def.status, 200);
    assert_gdfb_dims(&r_two_def.body, DUAL_PRIMARY_W, DUAL_PRIMARY_H);

    let r_two_0 = http_req(addr, "GET", "/api/world/frame?machine=two&chip=0", "", b"");
    assert_eq!(r_two_0.status, 200);
    assert_gdfb_dims(&r_two_0.body, DUAL_PRIMARY_W, DUAL_PRIMARY_H);

    let r_two_1 = http_req(
        addr,
        "GET",
        "/api/world/frame?machine=two&chip=disp1",
        "",
        b"",
    );
    assert_eq!(r_two_1.status, 200);
    assert_gdfb_dims(&r_two_1.body, DUAL_SECONDARY_W, DUAL_SECONDARY_H);

    assert_eq!(
        http_req(addr, "GET", "/api/world/frame?machine=one&chip=99", "", b"").status,
        404
    );
    assert_eq!(
        http_req(addr, "GET", "/api/world/frame?machine=one&chip=", "", b"").status,
        400
    );
    assert_eq!(
        http_req(
            addr,
            "GET",
            "/api/world/frame?machine=missing&chip=0",
            "",
            b""
        )
        .status,
        404
    );

    handle.shutdown();
}
