//! Loopback RFC 6455 WebSocket collaboration relay integration tests.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use gndli_cli::sha1::websocket_accept;
use gndli_cli::ws_relay::{
    CLOSE_INVALID_PAYLOAD, CLOSE_MESSAGE_TOO_BIG, CLOSE_PROTOCOL_ERROR, CLOSE_UNSUPPORTED_DATA,
    CollabConfig, CollabRelay, MAX_HTTP_HEADER_BYTES, MAX_WS_PAYLOAD,
};
use serde_json::{Value, json};

fn connect_ws(addr: SocketAddr, key: &str) -> TcpStream {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let req = format!(
        "GET /collab HTTP/1.1\r\n\
         Host: {addr}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: {key}\r\n\
         Sec-WebSocket-Version: 13\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();

    let mut resp = Vec::new();
    let mut byte = [0u8; 1];
    while !resp.ends_with(b"\r\n\r\n") {
        let n = stream.read(&mut byte).unwrap();
        assert_eq!(n, 1, "unexpected EOF during WS handshake");
        resp.push(byte[0]);
    }
    let text = String::from_utf8(resp).unwrap();
    assert!(text.starts_with("HTTP/1.1 101 "), "got: {text}");
    let expected = format!("Sec-WebSocket-Accept: {}", websocket_accept(key));
    assert!(text.contains(&expected), "missing accept in: {text}");
    stream
}

fn encode_client_frame(
    fin: bool,
    rsv: u8,
    opcode: u8,
    masked: bool,
    mask: [u8; 4],
    payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(14 + payload.len());
    out.push((if fin { 0x80 } else { 0 }) | (rsv & 0x70) | (opcode & 0x0f));
    let mask_bit = if masked { 0x80 } else { 0 };
    if payload.len() <= 125 {
        out.push(mask_bit | payload.len() as u8);
    } else if let Ok(len16) = u16::try_from(payload.len()) {
        out.push(mask_bit | 126);
        out.extend_from_slice(&len16.to_be_bytes());
    } else {
        out.push(mask_bit | 127);
        out.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    }
    if masked {
        out.extend_from_slice(&mask);
        for (i, b) in payload.iter().enumerate() {
            out.push(b ^ mask[i & 3]);
        }
    } else {
        out.extend_from_slice(payload);
    }
    out
}

fn send_text(stream: &mut TcpStream, msg: &Value) {
    let bytes = serde_json::to_vec(msg).unwrap();
    let frame = encode_client_frame(true, 0, 0x1, true, [0x12, 0x34, 0x56, 0x78], &bytes);
    stream.write_all(&frame).unwrap();
    stream.flush().unwrap();
}

fn read_server_frame(stream: &mut TcpStream) -> (u8, Vec<u8>) {
    let mut hdr = [0u8; 2];
    stream.read_exact(&mut hdr).unwrap();
    assert_eq!(hdr[1] & 0x80, 0, "server frames must be unmasked");
    let opcode = hdr[0] & 0x0f;
    let len7 = hdr[1] & 0x7f;
    let len: usize = match len7 {
        0..=125 => usize::from(len7),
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

fn read_json(stream: &mut TcpStream) -> Value {
    let (op, payload) = read_server_frame(stream);
    assert_eq!(op, 0x1, "expected text frame, got opcode {op:#x}");
    serde_json::from_slice(&payload).unwrap()
}

fn read_close_code(stream: &mut TcpStream) -> u16 {
    let (op, payload) = read_server_frame(stream);
    assert_eq!(op, 0x8, "expected close frame, got opcode {op:#x}");
    assert!(payload.len() >= 2);
    u16::from_be_bytes([payload[0], payload[1]])
}

#[test]
fn two_client_push_broadcast_conflict_sync_and_ping() {
    let handle = CollabRelay::start("127.0.0.1:0", CollabConfig::default()).unwrap();
    let addr = handle.local_addr();

    let mut a = connect_ws(addr, "dGhlIHNhbXBsZSBub25jZQ==");
    let mut b = connect_ws(addr, "MDEyMzQ1Njc4OWFiY2RlZg==");

    send_text(&mut a, &json!({"type": "hello", "client": "alice"}));
    let w_a = read_json(&mut a);
    assert_eq!(w_a["type"], "welcome");
    assert_eq!(w_a["rev"], 0);

    send_text(&mut b, &json!({"type": "hello", "client": "bob"}));
    let w_b = read_json(&mut b);
    assert_eq!(w_b["type"], "welcome");
    assert_eq!(w_b["rev"], 0);

    // Alice pushes rev 0 -> 1.
    send_text(
        &mut a,
        &json!({"type": "push", "base_rev": 0, "ops_hex": "deadbeef", "digest": "abc123"}),
    );
    let ack = read_json(&mut a);
    assert_eq!(ack["type"], "ack");
    assert_eq!(ack["rev"], 1);
    assert_eq!(ack["digest"], "abc123");

    // Bob receives broadcast commit.
    let commit = read_json(&mut b);
    assert_eq!(commit["type"], "commit");
    assert_eq!(commit["rev"], 1);
    assert_eq!(commit["client"], "alice");
    assert_eq!(commit["ops_hex"], "deadbeef");
    assert_eq!(commit["digest"], "abc123");

    // Bob pushes stale base_rev=0 -> conflict.
    send_text(
        &mut b,
        &json!({"type": "push", "base_rev": 0, "ops_hex": "cafe", "digest": "stale"}),
    );
    let conflict = read_json(&mut b);
    assert_eq!(conflict["type"], "conflict");
    assert_eq!(conflict["expected_rev"], 1);
    assert_eq!(conflict["got_base"], 0);

    // Sync from 0 returns snapshot with commit 1.
    send_text(&mut b, &json!({"type": "sync", "since_rev": 0}));
    let snap = read_json(&mut b);
    assert_eq!(snap["type"], "snapshot");
    let commits = snap["commits"].as_array().unwrap();
    assert_eq!(commits.len(), 1);
    assert_eq!(commits[0]["rev"], 1);

    // Ping -> pong echoes payload identically.
    let ping = encode_client_frame(true, 0, 0x9, true, [1, 2, 3, 4], b"hb-42");
    a.write_all(&ping).unwrap();
    let (op, body) = read_server_frame(&mut a);
    assert_eq!(op, 0xA);
    assert_eq!(body, b"hb-42");

    // Fragmented message with interleaved ping.
    let full = br#"{"type":"sync","since_rev":1}"#;
    let f1 = encode_client_frame(false, 0, 0x1, true, [5, 6, 7, 8], &full[..12]);
    let mid_ping = encode_client_frame(true, 0, 0x9, true, [9, 9, 9, 9], b"mid");
    let f2 = encode_client_frame(true, 0, 0x0, true, [4, 3, 2, 1], &full[12..]);
    b.write_all(&f1).unwrap();
    b.write_all(&mid_ping).unwrap();
    b.write_all(&f2).unwrap();
    let (mid_op, mid_body) = read_server_frame(&mut b);
    assert_eq!(mid_op, 0xA);
    assert_eq!(mid_body, b"mid");
    let snap2 = read_json(&mut b);
    assert_eq!(snap2["type"], "snapshot");
    assert_eq!(snap2["commits"].as_array().unwrap().len(), 0);

    handle.shutdown();
}

#[test]
fn rejects_unmasked_oversized_and_protocol_violations() {
    let handle = CollabRelay::start("127.0.0.1:0", CollabConfig::default()).unwrap();
    let addr = handle.local_addr();

    // Unmasked client frame -> 1002.
    let mut c1 = connect_ws(addr, "dGhlIHNhbXBsZSBub25jZQ==");
    let unmasked = encode_client_frame(true, 0, 0x1, false, [0; 4], b"{}");
    c1.write_all(&unmasked).unwrap();
    assert_eq!(read_close_code(&mut c1), CLOSE_PROTOCOL_ERROR);

    // Oversized > 4 MiB frame header (header-only, no payload allocated!) -> 1009.
    let mut c2 = connect_ws(addr, "dGhlIHNhbXBsZSBub25jZQ==");
    let too_big = (MAX_WS_PAYLOAD as u64) + 1;
    let mut hdr = Vec::with_capacity(14);
    hdr.push(0x81);
    hdr.push(0x80 | 127);
    hdr.extend_from_slice(&too_big.to_be_bytes());
    hdr.extend_from_slice(&[0xaa, 0xbb, 0xcc, 0xdd]);
    c2.write_all(&hdr).unwrap();
    assert_eq!(read_close_code(&mut c2), CLOSE_MESSAGE_TOO_BIG);

    // RSV bit set -> 1002.
    let mut c3 = connect_ws(addr, "dGhlIHNhbXBsZSBub25jZQ==");
    let bad_rsv = encode_client_frame(true, 0x40, 0x1, true, [1, 2, 3, 4], b"{}");
    c3.write_all(&bad_rsv).unwrap();
    assert_eq!(read_close_code(&mut c3), CLOSE_PROTOCOL_ERROR);

    // Invalid UTF-8 text frame -> 1007.
    let mut c4 = connect_ws(addr, "dGhlIHNhbXBsZSBub25jZQ==");
    let bad_utf8 = encode_client_frame(true, 0, 0x1, true, [7, 7, 7, 7], &[0xff, 0xfe]);
    c4.write_all(&bad_utf8).unwrap();
    assert_eq!(read_close_code(&mut c4), CLOSE_INVALID_PAYLOAD);

    // Binary frame -> 1003.
    let mut c5 = connect_ws(addr, "dGhlIHNhbXBsZSBub25jZQ==");
    let bin = encode_client_frame(true, 0, 0x2, true, [7, 7, 7, 7], b"bin");
    c5.write_all(&bin).unwrap();
    assert_eq!(read_close_code(&mut c5), CLOSE_UNSUPPORTED_DATA);

    // Non-minimal 16-bit length encoding (len=2 encoded with 126) -> 1002.
    let mut c6 = connect_ws(addr, "dGhlIHNhbXBsZSBub25jZQ==");
    c6.write_all(&[0x81, 0x80 | 126, 0x00, 0x02, 0, 0, 0, 0, b'{', b'}'])
        .unwrap();
    assert_eq!(read_close_code(&mut c6), CLOSE_PROTOCOL_ERROR);

    handle.shutdown();
}

#[test]
fn enforces_max_clients_header_cap_and_pipelining() {
    let cfg = CollabConfig {
        max_clients: 2,
        ..CollabConfig::default()
    };
    let handle = CollabRelay::start("127.0.0.1:0", cfg).unwrap();
    let addr = handle.local_addr();

    // Pipelined handshake + frame with zero bytes in masking key.
    let mut c1 = TcpStream::connect(addr).unwrap();
    c1.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let req = format!(
        "GET / HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\
         Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
    );
    let ping = encode_client_frame(true, 0, 0x9, true, [0x00, 0x00, 0x00, 0x00], b"pipe");
    let mut combined = req.into_bytes();
    combined.extend_from_slice(&ping);
    c1.write_all(&combined).unwrap();
    let mut resp = Vec::new();
    let mut b = [0u8; 1];
    while !resp.ends_with(b"\r\n\r\n") {
        c1.read_exact(&mut b).unwrap();
        resp.push(b[0]);
    }
    assert!(
        String::from_utf8(resp)
            .unwrap()
            .starts_with("HTTP/1.1 101 ")
    );
    let (op, body) = read_server_frame(&mut c1);
    assert_eq!(op, 0xA);
    assert_eq!(body, b"pipe");

    let _c2 = connect_ws(addr, "MDEyMzQ1Njc4OWFiY2RlZg==");

    // 3rd client exceeds max_clients=2 -> 503.
    let mut c3 = TcpStream::connect(addr).unwrap();
    c3.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let mut buf = String::new();
    let read_res = c3.read_to_string(&mut buf);
    assert!(read_res.is_ok());
    assert!(buf.starts_with("HTTP/1.1 503 "), "got: {buf}");

    drop(_c2);
    // Allow worker cleanup before testing oversized header.
    std::thread::sleep(Duration::from_millis(120));

    let mut c4 = TcpStream::connect(addr).unwrap();
    c4.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let big_val = "A".repeat(MAX_HTTP_HEADER_BYTES + 128);
    let big_req = format!("GET / HTTP/1.1\r\nHost: {addr}\r\nX-Pad: {big_val}\r\n\r\n");
    let _write_ignored = c4.write_all(big_req.as_bytes());
    let mut resp_big = String::new();
    let _read_ignored = c4.read_to_string(&mut resp_big);
    assert!(
        resp_big.starts_with("HTTP/1.1 431 "),
        "expected 431, got: {resp_big}"
    );

    handle.shutdown();
}

#[test]
fn rejects_fragmented_overflow_before_reading_second_chunk() {
    let handle = CollabRelay::start("127.0.0.1:0", CollabConfig::default()).unwrap();
    let addr = handle.local_addr();

    let mut c = connect_ws(addr, "dGhlIHNhbXBsZSBub25jZQ==");
    // First fragment: 3 MiB valid payload (fin=false).
    let chunk1 = vec![b'a'; 3 * 1024 * 1024];
    let f1 = encode_client_frame(false, 0, 0x1, true, [0x11, 0x22, 0x33, 0x44], &chunk1);
    c.write_all(&f1).unwrap();
    c.flush().unwrap();

    // Second fragment: OP_CONT header claiming 2 MiB (total 5 MiB > 4 MiB) with NO payload bytes!
    // Server must reject immediately with 1009 before waiting for or allocating the 2nd chunk.
    let mut f2_hdr = Vec::with_capacity(10);
    f2_hdr.push(0x80); // fin=true, opcode=OP_CONT
    f2_hdr.push(0x80 | 127); // masked, 64-bit length
    f2_hdr.extend_from_slice(&((2 * 1024 * 1024) as u64).to_be_bytes());
    c.write_all(&f2_hdr).unwrap();
    c.flush().unwrap();

    let t0 = std::time::Instant::now();
    assert_eq!(read_close_code(&mut c), CLOSE_MESSAGE_TOO_BIG);
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "expected immediate 1009 before reading 2nd chunk"
    );

    handle.shutdown();

    // Also verify an interleaved control frame (ping) succeeds even when remaining data budget is 0.
    let msg = br#"{"type":"sync","since_rev":0}"#;
    let cfg = CollabConfig {
        max_payload: msg.len(),
        ..CollabConfig::default()
    };
    let handle2 = CollabRelay::start("127.0.0.1:0", cfg).unwrap();
    let mut c2 = connect_ws(handle2.local_addr(), "MDEyMzQ1Njc4OWFiY2RlZg==");
    let full_frag = encode_client_frame(false, 0, 0x1, true, [1, 2, 3, 4], msg);
    let ping = encode_client_frame(true, 0, 0x9, true, [5, 6, 7, 8], b"hi");
    let end_frag = encode_client_frame(true, 0, 0x0, true, [9, 9, 9, 9], b"");
    c2.write_all(&full_frag).unwrap();
    c2.write_all(&ping).unwrap();
    c2.write_all(&end_frag).unwrap();
    c2.flush().unwrap();
    let (op, body) = read_server_frame(&mut c2);
    assert_eq!(op, 0xA);
    assert_eq!(body, b"hi");
    let snap = read_json(&mut c2);
    assert_eq!(snap["type"], "snapshot");
    handle2.shutdown();
}

#[test]
fn broadcasts_concurrent_pushes_in_strict_rev_order() {
    use std::sync::{Arc, Barrier};

    const TARGET_REVS: u64 = 30;
    let handle = CollabRelay::start("127.0.0.1:0", CollabConfig::default()).unwrap();
    let addr = handle.local_addr();

    let mut observer = connect_ws(addr, "b2JzZXJ2ZXItbm9uY2UtMQ==");
    send_text(&mut observer, &json!({"type": "hello", "client": "carol"}));
    assert_eq!(read_json(&mut observer)["type"], "welcome");

    let start = Arc::new(Barrier::new(3));
    let spawn_pusher = |name: &'static str, key: &'static str, tag: u8| {
        let barrier = Arc::clone(&start);
        std::thread::spawn(move || {
            let mut s = connect_ws(addr, key);
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            send_text(&mut s, &json!({"type": "hello", "client": name}));
            let w = read_json(&mut s);
            assert_eq!(w["type"], "welcome");
            let mut rev = w["rev"].as_u64().unwrap();
            barrier.wait();
            while rev < TARGET_REVS {
                let hex = format!("{tag:02x}{:04x}", rev + 1);
                send_text(
                    &mut s,
                    &json!({"type": "push", "base_rev": rev, "ops_hex": hex}),
                );
                loop {
                    let msg = read_json(&mut s);
                    match msg["type"].as_str().unwrap() {
                        "ack" => {
                            rev = rev.max(msg["rev"].as_u64().unwrap());
                            break;
                        }
                        "conflict" => {
                            rev = rev.max(msg["expected_rev"].as_u64().unwrap());
                            break;
                        }
                        "commit" => {
                            rev = rev.max(msg["rev"].as_u64().unwrap());
                        }
                        other => panic!("unexpected server message for {name}: {other}"),
                    }
                }
            }
        })
    };

    let t1 = spawn_pusher("alice", "YWxpY2Utbm9uY2UtMTIzNA==", 0xaa);
    let t2 = spawn_pusher("bob", "Ym9iLW5vbmNlLTEyMzQ1Ng==", 0xbb);
    start.wait();

    observer
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut seen = Vec::with_capacity(TARGET_REVS as usize);
    while (seen.len() as u64) < TARGET_REVS {
        let msg = read_json(&mut observer);
        assert_eq!(msg["type"], "commit");
        seen.push(msg["rev"].as_u64().unwrap());
    }
    t1.join().unwrap();
    t2.join().unwrap();

    let expected: Vec<u64> = (1..=TARGET_REVS).collect();
    assert_eq!(seen, expected, "observer received commits out of order");
    handle.shutdown();
}
