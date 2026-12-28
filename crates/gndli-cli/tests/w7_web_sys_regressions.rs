// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-7 regression tests for `gndli web` (gzip, ETag/304, CSP, `/isa/`, `/kernels/`,
//! buffered WebSocket upgrade bytes), `/workbench/ws` (`GDKB`/`GDPT`/`GDTX`), and `gndli sys`
//! (`--interactive`, `--display`, `--simplefb`, `wb_ws` emitted before boot).

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use flate2::read::GzDecoder;
use gndli_agent::SandboxMode;
use gndli_agent::gndli_sleigh::{LanguageRegistry, RegistryLoadOptions};
use gndli_cli::args::{CliCommand, DisplaySize, parse_args};
use gndli_cli::commands::cmd_sys_with_hub_and_stop;
use gndli_cli::web_srv::{WebConfig, WebServer};
use gndli_cli::workbench_ws::{
    GDTX_MAGIC, KEY_VALUE_PRESS, KEY_VALUE_RELEASE, MAX_SERIAL_FRAME_BYTES, TABLET_ABS_MAX,
    WorkbenchFrameKind, WorkbenchKeyEvent, WorkbenchPointerEvent, WorkbenchPointerKind,
    decode_gdkb, decode_gdpt, decode_gdtx, encode_gdkb, encode_gdpt, encode_gdtx,
    validate_workbench_frame,
};
use serde_json::Value;

fn make_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "gndli_w7_test_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct HttpResp {
    head: String,
    body: Vec<u8>,
}

fn raw_http(addr: SocketAddr, req: &[u8]) -> HttpResp {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let _written = stream.write_all(req);
    let _flushed = stream.flush();
    let mut raw = Vec::new();
    let _read = stream.read_to_end(&mut raw);
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response missing header terminator");
    HttpResp {
        head: String::from_utf8(raw[..split].to_vec()).unwrap(),
        body: raw[split + 4..].to_vec(),
    }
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

fn gunzip(bytes: &[u8]) -> Vec<u8> {
    let mut dec = GzDecoder::new(bytes);
    let mut out = Vec::new();
    dec.read_to_end(&mut out).unwrap();
    out
}

fn build_masked_ws_frame(opcode: u8, payload: &[u8]) -> Vec<u8> {
    let mut hdr = Vec::with_capacity(14 + payload.len());
    hdr.push(0x80 | (opcode & 0x0f));
    if payload.len() <= 125 {
        hdr.push(0x80 | (payload.len() as u8));
    } else if payload.len() <= usize::from(u16::MAX) {
        hdr.push(0x80 | 126);
        hdr.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    } else {
        hdr.push(0x80 | 127);
        hdr.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    }
    let mask = [0x5au8, 0xc3, 0x17, 0x88];
    hdr.extend_from_slice(&mask);
    for (i, &b) in payload.iter().enumerate() {
        hdr.push(b ^ mask[i & 3]);
    }
    hdr
}

fn read_server_ws_frame(stream: &mut TcpStream) -> Vec<u8> {
    let mut hdr = [0u8; 2];
    stream.read_exact(&mut hdr).unwrap();
    assert_eq!(hdr[1] & 0x80, 0, "server WS frames must be unmasked");
    let len = match hdr[1] & 0x7f {
        n @ 0..=125 => usize::from(n),
        126 => {
            let mut ext = [0u8; 2];
            stream.read_exact(&mut ext).unwrap();
            usize::from(u16::from_be_bytes(ext))
        }
        127 => {
            let mut ext = [0u8; 8];
            stream.read_exact(&mut ext).unwrap();
            usize::try_from(u64::from_be_bytes(ext)).unwrap()
        }
        _ => unreachable!(),
    };
    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload).unwrap();
    payload
}

#[test]
fn web_srv_gzip_etag_304_csp_and_config_no_store() {
    let root = make_temp_dir("gzip_etag");
    let js_body = "export const payload = 'hello world from gondeli workbench';\n".repeat(128);
    fs::write(root.join("app.js"), js_body.as_bytes()).unwrap();
    let bin_body = vec![0xab_u8; 4096];
    fs::write(root.join("blob.bin"), &bin_body).unwrap();

    let cfg = WebConfig {
        static_dir: root.clone(),
        ..WebConfig::default()
    };
    let handle = WebServer::start("127.0.0.1:0", cfg).unwrap();
    let addr = handle.local_addr();

    // 1. Identity request returns ETag, Vary, Cache-Control, and strict CSP with worker-src.
    let r_raw = raw_http(addr, b"GET /app.js HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(r_raw.head.starts_with("HTTP/1.1 200 OK"), "{}", r_raw.head);
    assert_eq!(header_value(&r_raw.head, "content-encoding"), None);
    assert_eq!(
        header_value(&r_raw.head, "vary"),
        Some("Accept-Encoding"),
        "{}",
        r_raw.head
    );
    assert_eq!(
        header_value(&r_raw.head, "cache-control"),
        Some("public, max-age=0, must-revalidate"),
        "{}",
        r_raw.head
    );
    let csp = header_value(&r_raw.head, "content-security-policy").unwrap();
    assert!(csp.contains("worker-src 'self'"), "{csp}");
    assert!(
        csp.contains("script-src 'self' 'wasm-unsafe-eval'"),
        "{csp}"
    );
    assert!(!csp.contains("'unsafe-eval'"), "{csp}");
    assert_eq!(r_raw.body, js_body.as_bytes());
    let etag_raw = header_value(&r_raw.head, "etag").unwrap().to_string();
    let expected_hex = blake3::hash(js_body.as_bytes()).to_hex();
    assert_eq!(etag_raw, format!("\"{expected_hex}\""));

    // 2. If-None-Match -> 304 Not Modified (including weak prefix and list).
    let req_304 = format!(
        "GET /app.js HTTP/1.1\r\nHost: 127.0.0.1\r\nIf-None-Match: \"other\", W/{etag_raw}\r\n\r\n"
    );
    let r_304 = raw_http(addr, req_304.as_bytes());
    assert!(
        r_304.head.starts_with("HTTP/1.1 304 Not Modified"),
        "{}",
        r_304.head
    );
    assert!(r_304.body.is_empty());
    assert_eq!(header_value(&r_304.head, "etag"), Some(etag_raw.as_str()));
    assert_eq!(header_value(&r_304.head, "vary"), Some("Accept-Encoding"));

    // 3. Accept-Encoding: gzip returns compressed deterministic payload + distinct ETag.
    let r_gz1 = raw_http(
        addr,
        b"GET /app.js HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept-Encoding: br, gzip;q=0.8\r\n\r\n",
    );
    assert!(r_gz1.head.starts_with("HTTP/1.1 200 OK"), "{}", r_gz1.head);
    assert_eq!(header_value(&r_gz1.head, "content-encoding"), Some("gzip"));
    assert!(r_gz1.body.len() < js_body.len());
    assert_eq!(gunzip(&r_gz1.body), js_body.as_bytes());
    let etag_gz = header_value(&r_gz1.head, "etag").unwrap().to_string();
    assert_ne!(etag_gz, etag_raw);

    // Cached repeat yields identical bytes.
    let r_gz2 = raw_http(
        addr,
        b"GET /app.js HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept-Encoding: gzip\r\n\r\n",
    );
    assert_eq!(r_gz1.body, r_gz2.body);

    // If-None-Match with gzip ETag -> 304.
    let req_gz_304 = format!(
        "GET /app.js HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept-Encoding: gzip\r\nIf-None-Match: {etag_gz}\r\n\r\n"
    );
    let r_gz_304 = raw_http(addr, req_gz_304.as_bytes());
    assert!(
        r_gz_304.head.starts_with("HTTP/1.1 304 Not Modified"),
        "{}",
        r_gz_304.head
    );

    // 4. gzip;q=0 disables gzip.
    let r_q0 = raw_http(
        addr,
        b"GET /app.js HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept-Encoding: gzip;q=0\r\n\r\n",
    );
    assert_eq!(header_value(&r_q0.head, "content-encoding"), None);
    assert_eq!(r_q0.body, js_body.as_bytes());

    // 5. Incompressible .bin is sent uncompressed even when gzip is accepted.
    let r_bin = raw_http(
        addr,
        b"GET /blob.bin HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept-Encoding: gzip\r\n\r\n",
    );
    assert_eq!(header_value(&r_bin.head, "content-encoding"), None);
    assert_eq!(r_bin.body, bin_body);

    // 6. /gndli-config.json stays Cache-Control: no-store.
    let r_cfg = raw_http(
        addr,
        b"GET /gndli-config.json HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    );
    assert_eq!(header_value(&r_cfg.head, "cache-control"), Some("no-store"));

    handle.shutdown();
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn web_srv_isa_and_kernels_catalogs_traversal_and_secure() {
    let root = make_temp_dir("catalog_root");
    let isa_dir = make_temp_dir("catalog_isa");
    let kernels_dir = make_temp_dir("catalog_kernels");
    let outside = make_temp_dir("catalog_outside");
    fs::write(root.join("index.html"), b"ok").unwrap();
    fs::write(outside.join("secret.gisa"), b"secret-isa").unwrap();
    fs::write(outside.join("secret.bin"), b"secret-kernel").unwrap();

    fs::write(kernels_dir.join("Image-aarch64"), b"kern-bytes-1234").unwrap();
    fs::write(kernels_dir.join("initramfs-aarch64.cpio.gz"), b"cpio").unwrap();
    fs::create_dir_all(kernels_dir.join("nested")).unwrap();
    fs::write(kernels_dir.join("nested").join("hidden.bin"), b"nope").unwrap();

    // Invalid .gisa file is skipped in /isa/index.json.
    fs::write(isa_dir.join("broken.gisa"), b"not-a-gisa").unwrap();

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(outside.join("secret.gisa"), isa_dir.join("link.gisa")).unwrap();
        std::os::unix::fs::symlink(outside.join("secret.bin"), kernels_dir.join("link.bin"))
            .unwrap();
    }

    // --kernels-dir is strictly forbidden under --secure.
    let sec_res = WebServer::start(
        "127.0.0.1:0",
        WebConfig {
            static_dir: root.clone(),
            kernels_dir: Some(kernels_dir.clone()),
            sandbox: SandboxMode::Secure,
            ..WebConfig::default()
        },
    );
    assert!(sec_res.is_err(), "--kernels-dir must fail under --secure");

    // Prebuilt valid .gisa when SLA dir is available.
    let sla_dir = std::env::var_os("GONDELI_GHIDRA_SLA_DIR")
        .or_else(|| std::env::var_os("GONDELI_SLEIGH_DIR"))
        .map(PathBuf::from)
        .filter(|p| p.is_dir());
    let mut exported_name: Option<String> = None;
    if let Some(ref sdir) = sla_dir {
        let mut reg = LanguageRegistry::new();
        if reg.scan_processors_dir(sdir).is_ok()
            && let Ok(isa) = reg.load_language_with_options(
                "RISCV:LE:64:default",
                None,
                RegistryLoadOptions::with_hot_isa(),
            )
            && let Ok(blob) = isa.to_bytes()
        {
            let fname = "RISCV_LE_64_default.gisa".to_string();
            fs::write(isa_dir.join(&fname), &blob).unwrap();
            exported_name = Some(fname);
        }
    }

    let handle = WebServer::start(
        "127.0.0.1:0",
        WebConfig {
            static_dir: root.clone(),
            isa_dir: Some(isa_dir.clone()),
            kernels_dir: Some(kernels_dir.clone()),
            ..WebConfig::default()
        },
    )
    .unwrap();
    let addr = handle.local_addr();

    // /kernels/index.json lists only direct regular non-symlink files.
    let rk = raw_http(
        addr,
        b"GET /kernels/index.json HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept-Encoding: gzip\r\n\r\n",
    );
    assert!(rk.head.starts_with("HTTP/1.1 200 OK"), "{}", rk.head);
    assert_eq!(header_value(&rk.head, "content-encoding"), Some("gzip"));
    let k_list: Vec<Value> = serde_json::from_slice(&gunzip(&rk.body)).unwrap();
    let k_names: Vec<&str> = k_list
        .iter()
        .map(|v| v["filename"].as_str().unwrap())
        .collect();
    assert_eq!(k_names, vec!["Image-aarch64", "initramfs-aarch64.cpio.gz"]);
    assert_eq!(k_list[0]["kind"], "kernel");
    assert_eq!(k_list[0]["board"], "aarch64_virt");
    assert_eq!(k_list[1]["kind"], "initrd");

    // Fetch kernel with ETag + 304.
    let rf = raw_http(
        addr,
        b"GET /kernels/Image-aarch64 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    );
    assert!(rf.head.starts_with("HTTP/1.1 200 OK"), "{}", rf.head);
    assert_eq!(rf.body, b"kern-bytes-1234");
    let k_etag = header_value(&rf.head, "etag").unwrap();
    let rf_304 = raw_http(
        addr,
        format!(
            "GET /kernels/Image-aarch64 HTTP/1.1\r\nHost: 127.0.0.1\r\nIf-None-Match: {k_etag}\r\n\r\n"
        )
        .as_bytes(),
    );
    assert!(
        rf_304.head.starts_with("HTTP/1.1 304 Not Modified"),
        "{}",
        rf_304.head
    );

    // Traversal, nested path, hidden dotfile, and symlink rejection on both /isa/ and /kernels/.
    for bad in [
        "/isa/../index.html",
        "/isa/..%2findex.html",
        "/isa/sub/foo.gisa",
        "/isa/.hidden.gisa",
        "/kernels/../index.html",
        "/kernels/nested/hidden.bin",
        "/kernels/.hidden",
    ] {
        let r = raw_http(
            addr,
            format!("GET {bad} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes(),
        );
        assert!(
            r.head.starts_with("HTTP/1.1 403 ") || r.head.starts_with("HTTP/1.1 400 "),
            "{bad} -> {}",
            r.head
        );
    }
    #[cfg(unix)]
    {
        for sym in ["/isa/link.gisa", "/kernels/link.bin"] {
            let r = raw_http(
                addr,
                format!("GET {sym} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes(),
            );
            assert!(r.head.starts_with("HTTP/1.1 403 "), "{sym} -> {}", r.head);
        }
    }

    // /isa/index.json contains only valid .gisa entries.
    let ri = raw_http(
        addr,
        b"GET /isa/index.json HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    );
    assert!(ri.head.starts_with("HTTP/1.1 200 OK"), "{}", ri.head);
    let i_list: Vec<Value> = serde_json::from_slice(&ri.body).unwrap();
    if let Some(ref fname) = exported_name {
        assert_eq!(i_list.len(), 1);
        assert_eq!(i_list[0]["language_id"], "RISCV:LE:64:default");
        assert_eq!(i_list[0]["filename"], fname.as_str());
        assert_eq!(i_list[0]["bits"], 64);
        assert_eq!(i_list[0]["endian"], "le");
        assert!(i_list[0]["size_bytes"].as_u64().unwrap() > 0);
        let rg = raw_http(
            addr,
            format!(
                "GET /isa/{fname} HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept-Encoding: gzip\r\n\r\n"
            )
            .as_bytes(),
        );
        assert!(rg.head.starts_with("HTTP/1.1 200 OK"), "{}", rg.head);
        assert_eq!(header_value(&rg.head, "content-encoding"), Some("gzip"));
        assert_eq!(gunzip(&rg.body), fs::read(isa_dir.join(fname)).unwrap());
    } else {
        assert!(i_list.is_empty());
    }

    handle.shutdown();

    // Also test lazy .gisa export rejection under --secure when SLA dir is available.
    if let Some(ref sdir) = sla_dir {
        let sec_isa = WebServer::start(
            "127.0.0.1:0",
            WebConfig {
                static_dir: root.clone(),
                isa_dir: Some(sdir.clone()),
                sandbox: SandboxMode::Secure,
                ..WebConfig::default()
            },
        )
        .unwrap();
        let r_lazy = raw_http(
            sec_isa.local_addr(),
            b"GET /isa/RISCV_LE_64_default.gisa HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        );
        assert!(
            r_lazy.head.starts_with("HTTP/1.1 403 "),
            "lazy export under --secure must be 403: {}",
            r_lazy.head
        );
        sec_isa.shutdown();

        // Non-secure lazy .gisa v2 export into explicit --isa-cache-dir.
        let lazy_cache = make_temp_dir("isa_lazy_cache");
        let lazy_srv = WebServer::start(
            "127.0.0.1:0",
            WebConfig {
                static_dir: root.clone(),
                isa_dir: Some(sdir.clone()),
                isa_cache_dir: Some(lazy_cache.clone()),
                ..WebConfig::default()
            },
        )
        .unwrap();
        let laddr = lazy_srv.local_addr();
        let r_idx = raw_http(
            laddr,
            b"GET /isa/index.json HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        );
        assert!(r_idx.head.starts_with("HTTP/1.1 200 OK"), "{}", r_idx.head);
        let l_list: Vec<Value> = serde_json::from_slice(&r_idx.body).unwrap();
        assert!(
            l_list
                .iter()
                .any(|e| e["filename"] == "RISCV_LE_64_default.gisa"),
            "expected RISCV_LE_64_default.gisa in lazy index"
        );
        let r_exp = raw_http(
            laddr,
            b"GET /isa/RISCV_LE_64_default.gisa HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept-Encoding: gzip\r\n\r\n",
        );
        assert!(r_exp.head.starts_with("HTTP/1.1 200 OK"), "{}", r_exp.head);
        assert_eq!(header_value(&r_exp.head, "content-encoding"), Some("gzip"));
        let raw_gisa = gunzip(&r_exp.body);
        assert_eq!(&raw_gisa[0..4], b"GISA");
        assert!(lazy_cache.join("RISCV_LE_64_default.gisa").is_file());
        lazy_srv.shutdown();
        fs::remove_dir_all(&lazy_cache).unwrap();
    }

    fs::remove_dir_all(&root).unwrap();
    fs::remove_dir_all(&isa_dir).unwrap();
    fs::remove_dir_all(&kernels_dir).unwrap();
    fs::remove_dir_all(&outside).unwrap();
}

#[test]
fn workbench_ws_gdkb_gdpt_gdtx_roundtrip_bounds_and_pipelined_upgrade() {
    // Codec round-trips and bounds checks.
    let kb = encode_gdkb(30, KEY_VALUE_PRESS).unwrap();
    assert_eq!(
        decode_gdkb(&kb).unwrap(),
        WorkbenchKeyEvent {
            code: 30,
            value: KEY_VALUE_PRESS
        }
    );
    assert!(encode_gdkb(30, 3).is_err());
    let mut bad_kb = kb;
    bad_kb[7] = 1; // pad
    assert!(decode_gdkb(&bad_kb).is_err());
    let mut bad_kb2 = kb;
    bad_kb2[8] = 1; // reserved
    assert!(decode_gdkb(&bad_kb2).is_err());
    assert!(decode_gdkb(&kb[..11]).is_err());

    let pt = WorkbenchPointerEvent {
        kind: WorkbenchPointerKind::Abs,
        button: 0,
        pressed: false,
        x: 1000,
        y: TABLET_ABS_MAX,
    };
    let pt_bytes = encode_gdpt(pt).unwrap();
    assert_eq!(decode_gdpt(&pt_bytes).unwrap(), pt);
    assert!(
        encode_gdpt(WorkbenchPointerEvent {
            x: TABLET_ABS_MAX + 1,
            ..pt
        })
        .is_err()
    );
    assert!(encode_gdpt(WorkbenchPointerEvent { y: -1, ..pt }).is_err());
    let mut bad_pt = pt_bytes;
    bad_pt[4] = 4; // kind
    assert!(decode_gdpt(&bad_pt).is_err());
    let mut bad_pt2 = pt_bytes;
    bad_pt2[6] = 2; // pressed
    assert!(decode_gdpt(&bad_pt2).is_err());
    let mut bad_pt3 = pt_bytes;
    bad_pt3[7] = 1; // pad
    assert!(decode_gdpt(&bad_pt3).is_err());

    let tx = encode_gdtx(b"hello serial\n").unwrap();
    assert_eq!(decode_gdtx(&tx).unwrap(), b"hello serial\n");
    assert_eq!(
        validate_workbench_frame(&tx, 1024).unwrap(),
        WorkbenchFrameKind::Gdtx { len: 13 }
    );
    let mut bad_tx = tx.clone();
    bad_tx[8] = 1; // flags
    assert!(decode_gdtx(&bad_tx).is_err());
    assert!(decode_gdtx(&tx[..tx.len() - 1]).is_err());
    let too_big = vec![0u8; MAX_SERIAL_FRAME_BYTES + 1];
    assert!(encode_gdtx(&too_big).is_err());

    // Live pipelined WS upgrade (HTTP request + masked GDKB + GDPT + GDTX in ONE write_all).
    let root = make_temp_dir("wb_pipelined");
    fs::write(root.join("index.html"), b"ok").unwrap();
    let handle = WebServer::start(
        "127.0.0.1:0",
        WebConfig {
            static_dir: root.clone(),
            ..WebConfig::default()
        },
    )
    .unwrap();
    let addr = handle.local_addr();

    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let mut combined = Vec::new();
    combined.extend_from_slice(
        b"GET /workbench/ws HTTP/1.1\r\n\
          Host: 127.0.0.1\r\n\
          Upgrade: websocket\r\n\
          Connection: Upgrade\r\n\
          Sec-WebSocket-Version: 13\r\n\
          Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
    );
    combined.extend_from_slice(&build_masked_ws_frame(
        0x2,
        &encode_gdkb(28, KEY_VALUE_RELEASE).unwrap(),
    ));
    let btn_pt = WorkbenchPointerEvent {
        kind: WorkbenchPointerKind::Button,
        button: 2,
        pressed: true,
        x: 0,
        y: 0,
    };
    combined.extend_from_slice(&build_masked_ws_frame(0x2, &encode_gdpt(btn_pt).unwrap()));
    combined.extend_from_slice(&build_masked_ws_frame(0x2, &encode_gdtx(b"ls\n").unwrap()));
    stream.write_all(&combined).unwrap();
    stream.flush().unwrap();

    // Read 101 response head.
    let mut head_buf = Vec::new();
    let mut byte = [0u8; 1];
    while !head_buf.ends_with(b"\r\n\r\n") {
        let n = stream.read(&mut byte).unwrap();
        assert!(n > 0);
        head_buf.push(byte[0]);
    }
    let head = String::from_utf8(head_buf).unwrap();
    assert!(head.starts_with("HTTP/1.1 101 "), "{head}");

    // Welcome advertises all 6 formats.
    let welcome_raw = read_server_ws_frame(&mut stream);
    let welcome: Value = serde_json::from_slice(&welcome_raw).unwrap();
    assert_eq!(
        welcome["formats"],
        serde_json::json!(["GDFB", "GDAU", "GDIN", "GDKB", "GDPT", "GDTX"])
    );

    // Wait for all 3 pipelined frames to arrive in WorkbenchHub.
    let hub = handle.workbench();
    let mut got_keys = Vec::new();
    let mut got_pts = Vec::new();
    let mut got_rx = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(2);
    while (got_keys.is_empty() || got_pts.is_empty() || got_rx.len() < 3)
        && Instant::now() < deadline
    {
        got_keys.extend(hub.drain_keys());
        got_pts.extend(hub.drain_pointers());
        got_rx.extend(hub.drain_serial_rx());
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        got_keys,
        vec![WorkbenchKeyEvent {
            code: 28,
            value: KEY_VALUE_RELEASE
        }]
    );
    assert_eq!(got_pts, vec![btn_pt]);
    assert_eq!(got_rx, b"ls\n");

    // Outbound GDTX broadcast.
    assert_eq!(hub.publish_gdtx(b"prompt# ").unwrap(), 1);
    let out_frame = read_server_ws_frame(&mut stream);
    assert_eq!(&out_frame[0..4], &GDTX_MAGIC);
    assert_eq!(decode_gdtx(&out_frame).unwrap(), b"prompt# ");

    drop(stream);
    handle.shutdown();
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn cli_args_and_sys_emits_wb_ws_before_boot() {
    match parse_args([
        "web",
        "--isa-dir",
        "/tmp/isa",
        "--isa-cache-dir",
        "/tmp/cache",
        "--kernels-dir",
        "/tmp/kern",
    ])
    .unwrap()
    {
        CliCommand::Web(w) => {
            assert_eq!(w.isa_dir, Some(PathBuf::from("/tmp/isa")));
            assert_eq!(w.isa_cache_dir, Some(PathBuf::from("/tmp/cache")));
            assert_eq!(w.kernels_dir, Some(PathBuf::from("/tmp/kern")));
        }
        other => panic!("unexpected {other:?}"),
    }

    match parse_args([
        "sys",
        "riscv64_virt",
        "--interactive",
        "--display",
        "800x600",
        "--simplefb",
        "--workbench-ws",
        "127.0.0.1:0",
    ])
    .unwrap()
    {
        CliCommand::Sys(s) => {
            assert!(s.interactive);
            assert!(s.simplefb);
            assert_eq!(
                s.display,
                Some(DisplaySize {
                    width: 800,
                    height: 600
                })
            );
        }
        other => panic!("unexpected {other:?}"),
    }

    assert!(parse_args(["sys", "riscv64_virt", "--display", "0x480"]).is_err());
    assert!(parse_args(["sys", "riscv64_virt", "--display", "4000x480"]).is_err());
    assert!(parse_args(["sys", "riscv64_virt", "--display", "bad"]).is_err());

    // Even when the boot step fails (missing --sleigh-dir), `wb_ws:` and `wb_ui:` are already
    // flushed before `sys_boot*` executes (fixing #924 Minor #2).
    let missing_dir = make_temp_dir("empty_sleigh");
    let CliCommand::Sys(args) = parse_args([
        "sys",
        "riscv64_virt",
        "--workbench-ws",
        "127.0.0.1:0",
        "--sleigh-dir",
        missing_dir.to_str().unwrap(),
    ])
    .unwrap() else {
        unreachable!()
    };
    let mut out = Vec::new();
    let mut err = Vec::new();
    let stop = Arc::new(AtomicBool::new(false));
    let _res = cmd_sys_with_hub_and_stop(&args, None, Some(stop), &mut out, &mut err);
    let out_str = String::from_utf8(out).unwrap();
    assert!(
        out_str.contains("wb_ws:   ws://127.0.0.1:"),
        "expected wb_ws emitted before boot: {out_str}"
    );
    assert!(
        out_str.contains("wb_ui:   http://127.0.0.1:"),
        "expected wb_ui emitted before boot: {out_str}"
    );
    if let (Some(ws_pos), Some(board_pos)) = (out_str.find("wb_ws:"), out_str.find("board:")) {
        assert!(ws_pos < board_pos, "wb_ws must precede board:\n{out_str}");
    }
    assert!(err.is_empty() || !out_str.is_empty());

    // In --json mode, listening metadata is emitted to stderr before boot without polluting stdout.
    let CliCommand::Sys(json_args) = parse_args([
        "sys",
        "riscv64_virt",
        "--workbench-ws",
        "127.0.0.1:0",
        "--sleigh-dir",
        missing_dir.to_str().unwrap(),
        "--json",
    ])
    .unwrap() else {
        unreachable!()
    };
    let mut jout = Vec::new();
    let mut jerr = Vec::new();
    let stop2 = Arc::new(AtomicBool::new(true));
    let _jres = cmd_sys_with_hub_and_stop(&json_args, None, Some(stop2), &mut jout, &mut jerr);
    let jerr_str = String::from_utf8(jerr).unwrap();
    let first_line = jerr_str.lines().next().unwrap_or("");
    let listen: Value = serde_json::from_str(first_line)
        .unwrap_or_else(|e| panic!("expected JSON listening line on stderr ({e}): {jerr_str}"));
    assert_eq!(listen["status"], "listening");
    assert!(
        listen["workbench_ws"]
            .as_str()
            .unwrap()
            .starts_with("ws://127.0.0.1:")
    );
    assert!(
        jout.is_empty(),
        "stdout must stay clean on failed boot: {}",
        String::from_utf8_lossy(&jout)
    );

    fs::remove_dir_all(&missing_dir).unwrap();
}
