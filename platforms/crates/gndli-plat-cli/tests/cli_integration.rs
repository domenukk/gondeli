// SPDX-License-Identifier: MIT OR Apache-2.0
//! Integration tests for `gndli-plat-cli`.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use gndli_plat_cli::{
    OP_BIN, OP_CLOSE, OP_PING, OP_PONG, OP_TEXT, ServerConfig, format_platform_list, parse_args,
    resolve_platform, start_server, websocket_accept,
};
use gndli_plat_registry::create_machine;
use gndli_plat_sdk::{ButtonMask, GdfbFrame, GdinFrame, PlatformId};

static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(label: &str) -> PathBuf {
    let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gndli-plat-cli-test-{}-{}-{seq}",
        label,
        std::process::id()
    ));
    let _removed = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Minimal synthetic CHIP-8 ROM that clears the screen, loads font/sprite, draws a pixel, loops.
fn chip8_demo_rom() -> Vec<u8> {
    vec![
        0x00, 0xE0, // CLS
        0x60, 0x00, // V0 = 0
        0x61, 0x00, // V1 = 0
        0xA2, 0x0C, // I = 0x20C
        0xD0, 0x11, // DRW V0, V1, 1
        0x12, 0x0A, // JP 0x20A
        0xFF, 0x00, // 8-pixel sprite row
    ]
}

fn send_masked_frame(stream: &mut TcpStream, opcode: u8, payload: &[u8]) {
    let mask = [0x12u8, 0x34, 0x56, 0x78];
    let mut buf = Vec::with_capacity(14 + payload.len());
    buf.push(0x80 | opcode);
    if payload.len() <= 125 {
        buf.push(0x80 | (payload.len() as u8));
    } else {
        buf.push(0x80 | 126);
        buf.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    }
    buf.extend_from_slice(&mask);
    for (idx, &b) in payload.iter().enumerate() {
        buf.push(b ^ mask[idx & 3]);
    }
    stream.write_all(&buf).expect("send masked");
    stream.flush().expect("flush masked");
}

struct ClientFrame {
    opcode: u8,
    payload: Vec<u8>,
}

fn read_server_frame(reader: &mut BufReader<TcpStream>) -> ClientFrame {
    let mut hdr = [0u8; 2];
    reader.read_exact(&mut hdr).expect("read hdr");
    assert_eq!(hdr[0] & 0x80, 0x80, "expected FIN=1");
    assert_eq!(hdr[1] & 0x80, 0x00, "server frames must be unmasked");
    let opcode = hdr[0] & 0x0F;
    let len7 = hdr[1] & 0x7F;
    let len: usize = match len7 {
        0..=125 => usize::from(len7),
        126 => {
            let mut ext = [0u8; 2];
            reader.read_exact(&mut ext).expect("read len16");
            usize::from(u16::from_be_bytes(ext))
        }
        _ => {
            let mut ext = [0u8; 8];
            reader.read_exact(&mut ext).expect("read len64");
            u64::from_be_bytes(ext) as usize
        }
    };
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload).expect("read payload");
    ClientFrame { opcode, payload }
}

fn ws_handshake(addr: SocketAddr, path: &str, extra_headers: &str) -> BufReader<TcpStream> {
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .expect("set read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(3)))
        .expect("set write timeout");
    let key = "dGhlIHNhbXBsZSBub25jZQ==";
    let req = format!(
        "GET {path} HTTP/1.1\r\n\
         Host: {addr}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: {key}\r\n\
         Sec-WebSocket-Version: 13\r\n\
         {extra_headers}\r\n"
    );
    stream.write_all(req.as_bytes()).expect("write handshake");
    stream.flush().expect("flush handshake");

    let mut reader = BufReader::new(stream);
    let mut response = String::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).expect("read resp line");
        assert!(n > 0, "unexpected EOF during handshake");
        response.push_str(&line);
        if response.ends_with("\r\n\r\n") {
            break;
        }
    }
    assert!(
        response.starts_with("HTTP/1.1 101 Switching Protocols\r\n"),
        "unexpected handshake response: {response}"
    );
    let expected = format!("Sec-WebSocket-Accept: {}\r\n", websocket_accept(key));
    assert!(response.contains(&expected), "missing accept: {response}");
    reader
}

#[test]
fn list_reports_honest_counts_for_all_38_platforms() {
    let listing = format_platform_list();
    assert!(listing.contains("Full: 16, CoreOnly: 0, CatalogOnly: 22"));
    assert!(listing.contains("Total: 38"));
    assert!(listing.contains("atari5200"));
    assert!(listing.contains("msx2"));

    let bin = env!("CARGO_BIN_EXE_gndli-plat-cli");
    let output = Command::new(bin)
        .arg("--list")
        .output()
        .expect("run --list");
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).expect("utf8");
    assert!(stdout.contains("Full: 16, CoreOnly: 0, CatalogOnly: 22"));
    assert!(stdout.contains("Total: 38"));

    assert_eq!(
        resolve_platform("atari5200").expect("slug"),
        PlatformId::Atari5200
    );
    assert_eq!(
        resolve_platform("Atari5200").expect("enum"),
        PlatformId::Atari5200
    );
    assert_eq!(
        resolve_platform("Atari 5200").expect("name"),
        PlatformId::Atari5200
    );
    assert_eq!(resolve_platform("MSX2").expect("msx2"), PlatformId::Msx2);
    assert!(resolve_platform("does-not-exist").is_err());
}

#[test]
fn headless_renders_valid_ppm_and_rejects_symlinks_and_catalog_only() {
    let dir = temp_dir("headless");
    let rom_path = dir.join("demo.ch8");
    let out_ppm = dir.join("frame.ppm");
    fs::write(&rom_path, chip8_demo_rom()).expect("write rom");

    let bin = env!("CARGO_BIN_EXE_gndli-plat-cli");
    let output = Command::new(bin)
        .args([
            "--rom",
            rom_path.to_str().expect("rom str"),
            "--headless",
            "--frames",
            "3",
            "--out-ppm",
            out_ppm.to_str().expect("ppm str"),
        ])
        .output()
        .expect("run headless");
    assert!(output.status.success(), "headless failed: {output:?}");

    let ppm = fs::read(&out_ppm).expect("read ppm");
    let header = b"P6\n64 32\n255\n";
    assert!(ppm.starts_with(header));
    assert_eq!(ppm.len(), header.len() + 64 * 32 * 3);
    // Sprite row 0xFF at (0, 0) guarantees non-black pixels.
    assert!(ppm[header.len()..].iter().any(|&b| b != 0));

    // Explicit CatalogOnly platform fails closed.
    let cat_out = Command::new(bin)
        .args([
            "--rom",
            rom_path.to_str().expect("rom str"),
            "--platform",
            "n64",
            "--headless",
            "--frames",
            "1",
            "--out-ppm",
            out_ppm.to_str().expect("ppm str"),
        ])
        .output()
        .expect("run catalog-only");
    assert!(!cat_out.status.success());

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let link_out = dir.join("link.ppm");
        let target_out = dir.join("target.ppm");
        fs::write(&target_out, b"untouched").expect("write target");
        symlink(&target_out, &link_out).expect("symlink out");
        let sym_out = Command::new(bin)
            .args([
                "--rom",
                rom_path.to_str().expect("rom str"),
                "--headless",
                "--frames",
                "1",
                "--out-ppm",
                link_out.to_str().expect("link str"),
            ])
            .output()
            .expect("run symlink out");
        assert!(!sym_out.status.success(), "symlink output must fail");
        assert_eq!(fs::read(&target_out).expect("read target"), b"untouched");

        let link_rom = dir.join("link.ch8");
        symlink(&rom_path, &link_rom).expect("symlink rom");
        let sym_rom = Command::new(bin)
            .args([
                "--rom",
                link_rom.to_str().expect("link rom str"),
                "--headless",
                "--frames",
                "1",
                "--out-ppm",
                dir.join("never.ppm").to_str().expect("never str"),
            ])
            .output()
            .expect("run symlink rom");
        assert!(!sym_rom.status.success(), "symlink ROM must fail");
    }

    let _removed = fs::remove_dir_all(&dir);
}

#[test]
fn server_rejects_non_loopback_and_streams_gdfb_gdin_and_ping() {
    // Reject non-loopback bind via args and via start_server directly.
    let bad_args = parse_args(vec![
        String::from("--rom"),
        String::from("x.ch8"),
        String::from("--bind"),
        String::from("0.0.0.0:8766"),
    ]);
    assert!(bad_args.is_err());

    let machine_bad = create_machine(PlatformId::Chip8).expect("chip8");
    let bad_srv = start_server(
        machine_bad,
        ServerConfig {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8766),
            fps: 60,
            audio_channels: None,
            max_frames: Some(1),
        },
    );
    assert!(bad_srv.is_err());

    // Start real loopback server on ephemeral port 0.
    let mut machine = create_machine(PlatformId::Chip8).expect("chip8");
    machine.load_rom(&chip8_demo_rom()).expect("load chip8");
    let handle = start_server(
        machine,
        ServerConfig {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            fps: 60,
            audio_channels: None,
            max_frames: None,
        },
    )
    .expect("start server");
    let addr = handle.addr();
    assert!(addr.ip().is_loopback());
    assert_ne!(addr.port(), 0);

    // Wrong path returns 404.
    {
        let mut s = TcpStream::connect(addr).expect("connect wrong path");
        s.set_read_timeout(Some(Duration::from_secs(2)))
            .expect("timeout");
        s.write_all(
            format!(
                "GET /other HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\n\
                 Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
                 Sec-WebSocket-Version: 13\r\n\r\n"
            )
            .as_bytes(),
        )
        .expect("write 404");
        let mut resp = [0u8; 64];
        let n = s.read(&mut resp).expect("read 404");
        assert!(
            std::str::from_utf8(&resp[..n])
                .expect("utf8")
                .starts_with("HTTP/1.1 404")
        );
    }

    // Connect to /workbench/ws with loopback Origin and gndli-workbench-v1 subprotocol.
    let mut reader = ws_handshake(
        addr,
        "/workbench/ws",
        "Origin: http://127.0.0.1:8080\r\nSec-WebSocket-Protocol: gndli-workbench-v1\r\n",
    );

    // First frame must be welcome JSON matching workbench_ws.rs format.
    let welcome = read_server_frame(&mut reader);
    assert_eq!(welcome.opcode, OP_TEXT);
    let welcome_str = String::from_utf8(welcome.payload).expect("welcome utf8");
    assert!(welcome_str.contains("\"type\":\"welcome\""));
    assert!(welcome_str.contains("\"protocol\":\"gndli-workbench-v1\""));
    assert!(welcome_str.contains("\"formats\":[\"GDFB\",\"GDAU\",\"GDIN\"]"));

    // Send GDIN button mask, JSON ping, and WS PING.
    let mask = ButtonMask::EMPTY
        .with(ButtonMask::A, true)
        .with(ButtonMask::START, true);
    let gdin = GdinFrame::new(mask).encode();
    send_masked_frame(reader.get_mut(), OP_BIN, &gdin);
    send_masked_frame(reader.get_mut(), OP_TEXT, br#"{"type": "ping"}"#);
    send_masked_frame(reader.get_mut(), OP_PING, b"hi");

    // Read until we observe a valid GDFB frame, JSON pong, and WS PONG.
    let mut saw_gdfb = false;
    let mut saw_json_pong = false;
    let mut saw_ws_pong = false;
    let deadline = Instant::now() + Duration::from_secs(3);
    while !(saw_gdfb && saw_json_pong && saw_ws_pong) {
        assert!(Instant::now() < deadline, "timed out waiting for frames");
        let frame = read_server_frame(&mut reader);
        match frame.opcode {
            OP_BIN if frame.payload.starts_with(b"GDFB") => {
                let decoded = GdfbFrame::decode(&frame.payload).expect("decode gdfb");
                assert_eq!(decoded.width, 64);
                assert_eq!(decoded.height, 32);
                saw_gdfb = true;
            }
            OP_TEXT if frame.payload == br#"{"type":"pong"}"# => {
                saw_json_pong = true;
            }
            OP_PONG if frame.payload == b"hi" => {
                saw_ws_pong = true;
            }
            _ => {}
        }
    }

    // Confirm GDIN buttons arrived at the hub.
    let wait_end = Instant::now() + Duration::from_secs(2);
    while handle.last_buttons() != mask.bits() {
        assert!(Instant::now() < wait_end, "GDIN mask not observed");
        thread::sleep(Duration::from_millis(5));
    }
    assert!(handle.frames_stepped() >= 1);

    // Send CLOSE and verify clean shutdown.
    send_masked_frame(reader.get_mut(), OP_CLOSE, &1000u16.to_be_bytes());
    drop(reader);
    handle.stop();
    handle.join().expect("clean server join");
}

#[test]
fn cli_binary_prints_ephemeral_bound_address_and_exits_on_max_frames() {
    let dir = temp_dir("serve-bin");
    let rom_path = dir.join("demo.ch8");
    fs::write(&rom_path, chip8_demo_rom()).expect("write rom");
    let bin = env!("CARGO_BIN_EXE_gndli-plat-cli");

    let mut child = Command::new(bin)
        .args([
            "--rom",
            rom_path.to_str().expect("rom str"),
            "--bind",
            "127.0.0.1:0",
            "--fps",
            "120",
            "--max-frames",
            "3",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn serve");

    let mut out = String::new();
    child
        .stdout
        .take()
        .expect("stdout pipe")
        .read_to_string(&mut out)
        .expect("read stdout");
    let status = child.wait().expect("wait child");
    assert!(status.success(), "serve failed: {out}");
    assert!(out.starts_with("listening ws://127.0.0.1:"));
    assert!(out.contains("/workbench/ws (chip8)"));
    assert!(!out.contains("127.0.0.1:0/"));

    let _removed = fs::remove_dir_all(&dir);
}

#[test]
fn server_validates_host_header_and_caps_pre_handshake_connections() {
    let mut machine = create_machine(PlatformId::Chip8).expect("chip8");
    machine.load_rom(&chip8_demo_rom()).expect("load chip8");
    let handle = start_server(
        machine,
        ServerConfig {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            fps: 60,
            audio_channels: None,
            max_frames: None,
        },
    )
    .expect("start server");
    let addr = handle.addr();
    let wrong_port = if addr.port() == u16::MAX {
        1
    } else {
        addr.port() + 1
    };

    for bad_host in [
        String::from("evil.example"),
        format!("evil.example:{}", addr.port()),
        format!("127.0.0.1:{wrong_port}"),
        String::from("127.0.0.2"),
        format!("{addr}, localhost"),
    ] {
        let mut s = TcpStream::connect(addr).expect("connect bad host");
        s.set_read_timeout(Some(Duration::from_secs(2)))
            .expect("timeout");
        let req = format!(
            "GET /workbench/ws HTTP/1.1\r\n\
             Host: {bad_host}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        s.write_all(req.as_bytes()).expect("write bad host");
        let mut resp = [0u8; 64];
        let n = s.read(&mut resp).expect("read bad host");
        let head = std::str::from_utf8(&resp[..n]).expect("utf8");
        assert!(
            head.starts_with("HTTP/1.1 403"),
            "expected 403 for Host `{bad_host}`, got `{head}`"
        );
    }

    // Hold 32 idle pre-handshake connections; the 33rd should be closed immediately without 101.
    let mut idle = Vec::new();
    for _ in 0..32 {
        let s = TcpStream::connect(addr).expect("connect idle");
        s.set_read_timeout(Some(Duration::from_millis(200)))
            .expect("timeout");
        idle.push(s);
    }
    thread::sleep(Duration::from_millis(120));

    let mut extra = TcpStream::connect(addr).expect("connect overflow");
    extra
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let _write = extra.write_all(
        format!(
            "GET /workbench/ws HTTP/1.1\r\n\
             Host: {addr}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        )
        .as_bytes(),
    );
    let mut buf = [0u8; 64];
    let closed_or_err = match extra.read(&mut buf) {
        Ok(0) => true,
        Err(_err) => true,
        Ok(n) => !buf[..n].starts_with(b"HTTP/1.1 101"),
    };
    assert!(closed_or_err, "33rd pre-handshake connection was upgraded");

    // Dropping idle sockets releases pre-handshake slots so a new handshake succeeds.
    drop(idle);
    thread::sleep(Duration::from_millis(150));
    let reader = ws_handshake(addr, "/workbench/ws", "");
    drop(reader);

    handle.stop();
    handle.join().expect("clean join");
}
