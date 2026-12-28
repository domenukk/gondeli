//! Loopback static HTTP/1.1 server integration and path-traversal tests.

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use gndli_agent::SandboxMode;
use gndli_cli::sha1::websocket_accept;
use gndli_cli::web_srv::{MAX_HTTP_HEADER_BYTES, WebConfig, WebServer};
use gndli_cli::workbench_ws::{
    GDAU_MAGIC, GDFB_MAGIC, MAX_WORKBENCH_RX_BYTES, WorkbenchFrameKind, encode_gdau, encode_gdfb,
    encode_gdin, validate_workbench_frame,
};

fn make_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "gndli_web_test_{label}_{}_{nanos}",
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
    let _written = stream.write_all(req);
    let _flushed = stream.flush();
    let mut raw = Vec::new();
    let _read = stream.read_to_end(&mut raw);
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response missing header terminator");
    let head = String::from_utf8(raw[..split].to_vec()).unwrap();
    let body = raw[split + 4..].to_vec();
    (head, body)
}

#[test]
fn serves_static_wasm_override_and_security_headers() {
    let root = make_temp_dir("serve");
    let outside = make_temp_dir("wasm");
    fs::write(root.join("index.html"), b"<h1>gondeli</h1>").unwrap();
    fs::write(root.join("app.js"), b"export const x = 1;").unwrap();
    fs::write(root.join("style.css"), b"body { color: #fff; }").unwrap();
    let wasm_path = outside.join("custom_name.bin");
    fs::write(&wasm_path, b"\0asm\x01\0\0\0").unwrap();

    #[cfg(unix)]
    {
        let secret = outside.join("secret.txt");
        fs::write(&secret, b"top-secret").unwrap();
        std::os::unix::fs::symlink(&secret, root.join("escape.txt")).unwrap();
    }

    let cfg = WebConfig {
        static_dir: root.clone(),
        wasm_override: Some(wasm_path),
        ..WebConfig::default()
    };
    let handle = WebServer::start("127.0.0.1:0", cfg).unwrap();
    let addr = handle.local_addr();

    // GET / -> index.html
    let (head, body) = raw_http(addr, b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
    assert!(head.contains("Content-Type: text/html; charset=utf-8"));
    assert!(head.contains("X-Content-Type-Options: nosniff"));
    assert!(head.contains("Cross-Origin-Opener-Policy: same-origin"));
    assert!(head.contains("Cross-Origin-Embedder-Policy: require-corp"));
    assert_eq!(body, b"<h1>gondeli</h1>");

    // GET /index.html?v=1 -> index.html
    let (head, body) = raw_http(
        addr,
        b"GET /index.html?v=1 HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
    assert_eq!(body, b"<h1>gondeli</h1>");

    // HEAD / -> empty body with Content-Length
    let (head, body) = raw_http(addr, b"HEAD / HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
    assert!(head.contains("Content-Length: 16"));
    assert!(body.is_empty());

    // GET /gndli_web.wasm -> override with application/wasm MIME
    let (head, body) = raw_http(
        addr,
        b"GET /gndli_web.wasm HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
    assert!(head.contains("Content-Type: application/wasm"));
    assert_eq!(body, b"\0asm\x01\0\0\0");

    // Path traversal attempts.
    let (head, _) = raw_http(
        addr,
        b"GET /../../etc/passwd HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(
        head.starts_with("HTTP/1.1 403 ") || head.starts_with("HTTP/1.1 404 "),
        "{head}"
    );

    let (head, _) = raw_http(
        addr,
        b"GET /%2e%2e/%2e%2e/etc/passwd HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(
        head.starts_with("HTTP/1.1 403 ") || head.starts_with("HTTP/1.1 404 "),
        "{head}"
    );

    // Raw and percent-encoded NUL bytes.
    let (head, _) = raw_http(
        addr,
        b"GET /index.html\x00.wasm HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(
        head.starts_with("HTTP/1.1 400 ")
            || head.starts_with("HTTP/1.1 403 ")
            || head.starts_with("HTTP/1.1 404 "),
        "{head}"
    );

    let (head, _) = raw_http(
        addr,
        b"GET /index.html%00.wasm HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(head.starts_with("HTTP/1.1 400 "), "{head}");

    // Symlink escaping root.
    #[cfg(unix)]
    {
        let (head, _) = raw_http(addr, b"GET /escape.txt HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(head.starts_with("HTTP/1.1 403 "), "{head}");
    }

    // Disallowed method.
    let (head, _) = raw_http(addr, b"POST / HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(head.starts_with("HTTP/1.1 405 "), "{head}");
    assert!(head.contains("Allow: GET, HEAD"));

    // Oversized header (> 16 KiB).
    let pad = "B".repeat(MAX_HTTP_HEADER_BYTES + 64);
    let big = format!("GET / HTTP/1.1\r\nHost: localhost\r\nX-Big: {pad}\r\n\r\n");
    let (head, _) = raw_http(addr, big.as_bytes());
    assert!(head.starts_with("HTTP/1.1 431 "), "{head}");

    // Missing file.
    let (head, _) = raw_http(addr, b"GET /nope.txt HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(head.starts_with("HTTP/1.1 404 "), "{head}");

    handle.shutdown();
    fs::remove_dir_all(&root).unwrap();
    fs::remove_dir_all(&outside).unwrap();
}

fn send_masked_ws_frame(stream: &mut TcpStream, opcode: u8, payload: &[u8]) {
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
    let mask = [0x37u8, 0xfa, 0x21, 0x3d];
    hdr.extend_from_slice(&mask);
    for (i, &b) in payload.iter().enumerate() {
        hdr.push(b ^ mask[i & 3]);
    }
    stream.write_all(&hdr).unwrap();
    stream.flush().unwrap();
}

fn read_server_ws_frame(stream: &mut TcpStream) -> (u8, Vec<u8>) {
    let mut hdr = [0u8; 2];
    stream.read_exact(&mut hdr).unwrap();
    let opcode = hdr[0] & 0x0f;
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
    (opcode, payload)
}

fn ws_upgrade(addr: SocketAddr, key: &str, origin: Option<&str>) -> (TcpStream, String) {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let origin_line = origin.map_or_else(String::new, |o| format!("Origin: {o}\r\n"));
    let req = format!(
        "GET /workbench/ws HTTP/1.1\r\n\
         Host: 127.0.0.1\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Version: 13\r\n\
         Sec-WebSocket-Key: {key}\r\n\
         {origin_line}\r\n"
    );
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut buf = Vec::new();
    let mut byte = [0u8; 1];
    while !buf.ends_with(b"\r\n\r\n") {
        let n = stream.read(&mut byte).unwrap();
        assert!(n > 0, "unexpected EOF during WS handshake");
        buf.push(byte[0]);
    }
    let head = String::from_utf8(buf).unwrap();
    (stream, head)
}

#[test]
fn workbench_ws_streams_gdfb_gdau_accepts_gdin_and_enforces_caps_and_secure() {
    let root = make_temp_dir("workbench_ws");
    fs::write(root.join("index.html"), b"ok").unwrap();

    // 1. Validate codec bounds independently.
    let fb = encode_gdfb(2, 2, &[0xaa; 16]).unwrap();
    assert_eq!(
        validate_workbench_frame(&fb, 1024).unwrap(),
        WorkbenchFrameKind::Gdfb {
            width: 2,
            height: 2
        }
    );
    assert!(encode_gdfb(0, 2, &[]).is_err());
    assert!(encode_gdfb(2, 2, &[0u8; 15]).is_err());
    assert!(validate_workbench_frame(&fb, fb.len() - 1).is_err());

    let pcm = [100i16, -200, 300, -400];
    let au = encode_gdau(48_000, 2, &pcm).unwrap();
    assert_eq!(
        validate_workbench_frame(&au, 1024).unwrap(),
        WorkbenchFrameKind::Gdau {
            sample_rate: 48_000,
            channels: 2,
            samples: 4
        }
    );
    assert!(encode_gdau(0, 2, &pcm).is_err());
    assert!(encode_gdau(48_000, 0, &[]).is_err());
    assert!(encode_gdau(48_000, 2, &[1i16, 2, 3]).is_err());
    let mut bad_au = au.clone();
    bad_au[10] = 1; // non-zero reserved
    assert!(validate_workbench_frame(&bad_au, 1024).is_err());

    // 2. Standard loopback server with tight outbound frame cap (128 B).
    let cfg = WebConfig {
        static_dir: root.clone(),
        max_ws_frame_bytes: 128,
        ..WebConfig::default()
    };
    let handle = WebServer::start("127.0.0.1:0", cfg).unwrap();
    let addr = handle.local_addr();
    let key = "dGhlIHNhbXBsZSBub25jZQ==";

    // Cross-origin upgrade is rejected with 403.
    let (_s_bad, bad_head) = ws_upgrade(addr, key, Some("http://evil.example"));
    assert!(bad_head.starts_with("HTTP/1.1 403 "), "{bad_head}");

    // Loopback upgrade succeeds with matching RFC 6455 accept key.
    let (mut ws, head) = ws_upgrade(addr, key, Some("http://127.0.0.1:8080"));
    assert!(head.starts_with("HTTP/1.1 101 "), "{head}");
    let expected_accept = format!("Sec-WebSocket-Accept: {}", websocket_accept(key));
    assert!(head.contains(&expected_accept), "{head}");

    // Welcome text frame arrives first.
    let (op, welcome_raw) = read_server_ws_frame(&mut ws);
    assert_eq!(op, 0x1);
    let welcome = String::from_utf8(welcome_raw).unwrap();
    assert!(welcome.contains("gndli-workbench-v1"), "{welcome}");
    assert_eq!(handle.workbench().client_count(), 1);

    // Oversized outbound frame is rejected before broadcast.
    let too_big_rgba = vec![0u8; 256];
    assert!(
        handle
            .workbench()
            .publish_gdfb(8, 8, &too_big_rgba)
            .is_err()
    );

    // Valid GDFB + GDAU frames stream in order.
    let rgba = [0x11u8, 0x22, 0x33, 0xff, 0x44, 0x55, 0x66, 0xff];
    assert_eq!(handle.workbench().publish_gdfb(2, 1, &rgba).unwrap(), 1);
    assert_eq!(handle.workbench().publish_gdau(48_000, 2, &pcm).unwrap(), 1);

    let (op_fb, got_fb) = read_server_ws_frame(&mut ws);
    assert_eq!(op_fb, 0x2);
    assert_eq!(&got_fb[0..4], &GDFB_MAGIC);
    assert_eq!(u32::from_le_bytes(got_fb[4..8].try_into().unwrap()), 2);
    assert_eq!(u32::from_le_bytes(got_fb[8..12].try_into().unwrap()), 1);
    assert_eq!(&got_fb[12..], &rgba);

    let (op_au, got_au) = read_server_ws_frame(&mut ws);
    assert_eq!(op_au, 0x2);
    assert_eq!(&got_au[0..4], &GDAU_MAGIC);
    assert_eq!(u32::from_le_bytes(got_au[4..8].try_into().unwrap()), 48_000);
    assert_eq!(u16::from_le_bytes(got_au[8..10].try_into().unwrap()), 2);
    assert_eq!(u16::from_le_bytes(got_au[10..12].try_into().unwrap()), 0);
    assert_eq!(got_au.len(), 12 + pcm.len() * 2);

    // Client sends GDIN input packet; server records buttons atomically.
    let gdin = encode_gdin(0x0000_00a5);
    send_masked_ws_frame(&mut ws, 0x2, &gdin);
    let deadline = Instant::now() + Duration::from_secs(2);
    while handle.workbench().last_buttons() != 0x0000_00a5 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(handle.workbench().last_buttons(), 0x0000_00a5);

    // JSON ping -> pong text frame.
    send_masked_ws_frame(&mut ws, 0x1, br#"{"type":"ping"}"#);
    let (op_pong, pong) = read_server_ws_frame(&mut ws);
    assert_eq!(op_pong, 0x1);
    assert_eq!(pong, br#"{"type":"pong"}"#);

    // Oversized inbound frame triggers RFC 6455 close 1009.
    let big_rx = vec![0x42u8; MAX_WORKBENCH_RX_BYTES + 1];
    send_masked_ws_frame(&mut ws, 0x2, &big_rx);
    let (op_close, close_body) = read_server_ws_frame(&mut ws);
    assert_eq!(op_close, 0x8);
    assert_eq!(u16::from_be_bytes([close_body[0], close_body[1]]), 1009);
    drop(ws);
    handle.shutdown();

    // 3. --secure server rejects /workbench/ws with 403 while still serving static files.
    let sec_cfg = WebConfig {
        static_dir: root.clone(),
        sandbox: SandboxMode::Secure,
        ..WebConfig::default()
    };
    let sec_handle = WebServer::start("127.0.0.1:0", sec_cfg).unwrap();
    let sec_addr = sec_handle.local_addr();
    let (idx_head, idx_body) = raw_http(sec_addr, b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(idx_head.starts_with("HTTP/1.1 200 OK"), "{idx_head}");
    assert_eq!(idx_body, b"ok");
    let (_s_sec, sec_head) = ws_upgrade(sec_addr, key, None);
    assert!(sec_head.starts_with("HTTP/1.1 403 "), "{sec_head}");
    sec_handle.shutdown();

    fs::remove_dir_all(&root).unwrap();
}
