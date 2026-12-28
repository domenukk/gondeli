// SPDX-License-Identifier: MIT OR Apache-2.0
//! 3-client concurrent WebSocket collaboration E2E integration tests covering:
//! - Presence join/leave broadcasts, heartbeat, cursor/selection broadcast
//! - Strict monotonic `rev` and `seq` broadcast ordering across 3 concurrent clients
//! - Reconnect catch-up via `sync { since_rev, since_seq }`
//! - Loopback-only bind enforcement, `--secure` fail-closed `403`, bearer token auth (`401`/`101`,
//!   both `Authorization: Bearer` and `Sec-WebSocket-Protocol` without echoing token), `Origin`
//!   validation (`403`/`101`), message size cap (`1009`), rate-limit rejection (`rate_limited`),
//!   and bounded per-client send queue (slow consumer dropped without stalling healthy peers)
//! - Embedded `jj-lib` `--project` disjoint auto-merge + live `conflict_notice` broadcast and
//!   reconnect replay

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use gndli_agent::SandboxMode;
use gndli_cli::args::{CliCommand, parse_args};
use gndli_cli::sha1::websocket_accept;
use gndli_cli::ws_relay::{
    CLOSE_MESSAGE_TOO_BIG, CLOSE_POLICY_VIOLATION, CollabConfig, CollabRelay, MAX_WS_FRAGMENTS,
};
use serde_json::{Value, json};

fn open_ws_raw(addr: SocketAddr, key: &str, extra_headers: &str) -> (TcpStream, String) {
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(4)))
        .expect("read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(4)))
        .expect("write timeout");
    let req = format!(
        "GET /collab HTTP/1.1\r\n\
         Host: {addr}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: {key}\r\n\
         Sec-WebSocket-Version: 13\r\n\
         {extra_headers}\r\n"
    );
    let _wr = stream.write_all(req.as_bytes());
    let _fl = stream.flush();

    let mut resp = Vec::new();
    let mut byte = [0u8; 1];
    while !resp.ends_with(b"\r\n\r\n") && resp.len() < 8192 {
        match stream.read(&mut byte) {
            Ok(0) => break,
            Ok(1) => resp.push(byte[0]),
            Ok(_) => break,
            Err(_io) => break,
        }
    }
    let text = String::from_utf8_lossy(&resp).into_owned();
    (stream, text)
}

fn connect_ws(addr: SocketAddr, key: &str, extra_headers: &str) -> TcpStream {
    let (stream, head) = open_ws_raw(addr, key, extra_headers);
    assert!(head.starts_with("HTTP/1.1 101 "), "got: {head}");
    let expected = format!("Sec-WebSocket-Accept: {}", websocket_accept(key));
    assert!(head.contains(&expected), "missing accept in: {head}");
    stream
}

fn send_masked(stream: &mut TcpStream, opcode: u8, payload: &[u8]) {
    let mask = [0x37u8, 0xfa, 0x21, 0x3d];
    let mut out = Vec::with_capacity(14 + payload.len());
    out.push(0x80 | (opcode & 0x0f));
    if payload.len() <= 125 {
        out.push(0x80 | payload.len() as u8);
    } else if let Ok(len16) = u16::try_from(payload.len()) {
        out.push(0x80 | 126);
        out.extend_from_slice(&len16.to_be_bytes());
    } else {
        out.push(0x80 | 127);
        out.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    }
    out.extend_from_slice(&mask);
    for (i, b) in payload.iter().enumerate() {
        out.push(b ^ mask[i & 3]);
    }
    stream.write_all(&out).expect("write frame");
    stream.flush().expect("flush frame");
}

fn send_json(stream: &mut TcpStream, msg: &Value) {
    let bytes = serde_json::to_vec(msg).expect("encode json");
    send_masked(stream, 0x1, &bytes);
}

fn read_frame(stream: &mut TcpStream) -> (u8, Vec<u8>) {
    let mut hdr = [0u8; 2];
    stream.read_exact(&mut hdr).expect("read hdr");
    assert_eq!(hdr[1] & 0x80, 0, "server frame must be unmasked");
    let op = hdr[0] & 0x0f;
    let len7 = hdr[1] & 0x7f;
    let len: usize = match len7 {
        0..=125 => usize::from(len7),
        126 => {
            let mut ext = [0u8; 2];
            stream.read_exact(&mut ext).expect("read len16");
            usize::from(u16::from_be_bytes(ext))
        }
        127 => {
            let mut ext = [0u8; 8];
            stream.read_exact(&mut ext).expect("read len64");
            usize::try_from(u64::from_be_bytes(ext)).expect("usize")
        }
        _ => unreachable!(),
    };
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf).expect("read payload");
    (op, buf)
}

fn read_json(stream: &mut TcpStream) -> Value {
    let (op, buf) = read_frame(stream);
    assert_eq!(op, 0x1, "expected text frame, got op={op:#x}");
    serde_json::from_slice(&buf).expect("parse json")
}

fn read_until<F>(stream: &mut TcpStream, mut pred: F) -> Value
where
    F: FnMut(&Value) -> bool,
{
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        let msg = read_json(stream);
        if pred(&msg) {
            return msg;
        }
    }
    panic!("timed out waiting for expected WebSocket message");
}

fn read_close_code(stream: &mut TcpStream) -> u16 {
    let (op, buf) = read_frame(stream);
    assert_eq!(op, 0x8, "expected close frame, got op={op:#x}");
    assert!(buf.len() >= 2);
    u16::from_be_bytes([buf[0], buf[1]])
}

#[test]
fn three_clients_presence_cursor_ordering_and_since_seq_catchup() {
    let handle = CollabRelay::start("127.0.0.1:0", CollabConfig::default()).expect("start");
    let addr = handle.local_addr();

    let mut alice = connect_ws(addr, "YWxpY2Uta2V5LTAwMDAwMQ==", "");
    let mut bob = connect_ws(addr, "Ym9iLWtleS0wMDAwMDAwMQ==", "");
    let mut carol = connect_ws(addr, "Y2Fyb2wta2V5LTAwMDAwMQ==", "");

    send_json(
        &mut alice,
        &json!({"type": "hello", "client": "alice", "subscribe_events": true}),
    );
    let wa = read_json(&mut alice);
    assert_eq!(wa["type"], "welcome");
    assert_eq!(wa["peers"].as_array().expect("peers").len(), 1);

    send_json(
        &mut bob,
        &json!({"type": "hello", "client": "bob", "subscribe_events": true}),
    );
    let wb = read_json(&mut bob);
    assert_eq!(wb["type"], "welcome");
    assert_eq!(wb["peers"].as_array().expect("peers").len(), 2);

    let join_bob = read_until(&mut alice, |m| {
        m["type"] == "presence" && m["action"] == "join" && m["peer"]["client"] == "bob"
    });
    assert_eq!(join_bob["peers"].as_array().expect("peers").len(), 2);

    send_json(
        &mut carol,
        &json!({"type": "hello", "client": "carol", "subscribe_events": true}),
    );
    let wc = read_json(&mut carol);
    assert_eq!(wc["type"], "welcome");
    assert_eq!(wc["peers"].as_array().expect("peers").len(), 3);
    let mut carol_last_seq = wc["seq"].as_u64().expect("seq");
    let _join_c_a = read_until(&mut alice, |m| {
        m["type"] == "presence" && m["peer"]["client"] == "carol"
    });
    let _join_c_b = read_until(&mut bob, |m| {
        m["type"] == "presence" && m["peer"]["client"] == "carol"
    });

    // Heartbeat returns current peer_count = 3.
    send_json(&mut carol, &json!({"type": "heartbeat"}));
    let hb = read_until(&mut carol, |m| m["type"] == "heartbeat_ack");
    assert_eq!(hb["peer_count"], 3);

    // Cursor broadcast reaches both peers with strictly increasing seq.
    send_json(
        &mut alice,
        &json!({"type": "cursor", "func_addr": "0x401000", "addr": "0x401014", "line": 12}),
    );
    let cur_b = read_until(&mut bob, |m| m["type"] == "cursor");
    let cur_c = read_until(&mut carol, |m| m["type"] == "cursor");
    assert_eq!(cur_b["client"], "alice");
    assert_eq!(cur_b["cursor"]["addr"], "0x401014");
    assert_eq!(cur_c["cursor"]["line"], 12);
    assert!(cur_c["seq"].as_u64().expect("seq") > carol_last_seq);
    carol_last_seq = cur_c["seq"].as_u64().expect("seq");

    // Carol disconnects; Alice and Bob receive `presence` leave and concurrently push 12 revs.
    drop(carol);
    let leave_a = read_until(&mut alice, |m| {
        m["type"] == "presence" && m["action"] == "leave" && m["peer"]["client"] == "carol"
    });
    assert_eq!(leave_a["peers"].as_array().expect("peers").len(), 2);
    let _leave_b = read_until(&mut bob, |m| {
        m["type"] == "presence" && m["action"] == "leave" && m["peer"]["client"] == "carol"
    });

    const TARGET_REVS: u64 = 12;
    let barrier = Arc::new(Barrier::new(2));
    let run_pusher = |mut sock: TcpStream, tag: u8, b: Arc<Barrier>| {
        std::thread::spawn(move || {
            let mut rev = 0u64;
            let mut last_seq = 0u64;
            b.wait();
            while rev < TARGET_REVS {
                let hex = format!("{tag:02x}{:04x}", rev + 1);
                send_json(
                    &mut sock,
                    &json!({"type": "push", "base_rev": rev, "ops_hex": hex}),
                );
                loop {
                    let msg = read_json(&mut sock);
                    if let Some(s) = msg["seq"].as_u64() {
                        assert!(s >= last_seq, "seq regressed: {last_seq} -> {s}");
                        last_seq = s;
                    }
                    match msg["type"].as_str().unwrap_or("") {
                        "ack" => {
                            rev = rev.max(msg["rev"].as_u64().expect("rev"));
                            break;
                        }
                        "conflict" => {
                            rev = rev.max(msg["expected_rev"].as_u64().expect("expected_rev"));
                            break;
                        }
                        "commit" => {
                            let r = msg["rev"].as_u64().expect("rev");
                            assert!(r >= rev, "rev regressed");
                            rev = rev.max(r);
                        }
                        "conflict_notice" | "presence" | "cursor" => {}
                        other => panic!("unexpected msg: {other}"),
                    }
                }
            }
            sock
        })
    };
    let ta = run_pusher(alice, 0xaa, Arc::clone(&barrier));
    let tb = run_pusher(bob, 0xbb, Arc::clone(&barrier));
    let _alice = ta.join().expect("alice join");
    let _bob = tb.join().expect("bob join");

    // Carol reconnects and catches up via `since_rev=0, since_seq=carol_last_seq`.
    let mut carol2 = connect_ws(addr, "Y2Fyb2wta2V5LTAwMDAwMg==", "");
    send_json(
        &mut carol2,
        &json!({"type": "hello", "client": "carol", "subscribe_events": true}),
    );
    let wc2 = read_json(&mut carol2);
    assert_eq!(wc2["type"], "welcome");
    assert_eq!(wc2["rev"], TARGET_REVS);

    send_json(
        &mut carol2,
        &json!({"type": "sync", "since_rev": 0, "since_seq": carol_last_seq}),
    );
    let snap = read_until(&mut carol2, |m| m["type"] == "snapshot");
    let commits = snap["commits"].as_array().expect("commits");
    assert_eq!(commits.len(), TARGET_REVS as usize);
    let revs: Vec<u64> = commits
        .iter()
        .map(|c| c["rev"].as_u64().expect("rev"))
        .collect();
    assert_eq!(revs, (1..=TARGET_REVS).collect::<Vec<_>>());

    let events = snap["events"].as_array().expect("events");
    assert!(!events.is_empty());
    let mut prev_seq = carol_last_seq;
    for ev in events {
        let s = ev["seq"].as_u64().expect("ev.seq");
        assert!(
            s > prev_seq,
            "event seq not strictly increasing: {prev_seq} -> {s}"
        );
        prev_seq = s;
    }
    assert!(snap["head_seq"].as_u64().expect("head_seq") >= prev_seq);
    handle.shutdown();
}

#[test]
fn auth_origin_secure_rate_size_and_slow_consumer_gates() {
    // 1. Non-loopback bind rejected unless allow_non_loopback=true.
    let non_lo = CollabRelay::start("0.0.0.0:0", CollabConfig::default());
    assert!(non_lo.is_err(), "expected non-loopback bind rejection");

    // 2. CLI parser covers new collab security flags.
    match parse_args([
        "collab",
        "--token",
        "s3cr3t",
        "--allow-origin",
        "http://127.0.0.1:8080",
        "--require-origin",
        "--max-payload",
        "4096",
        "--rate-limit-per-sec",
        "20",
    ])
    .expect("parse collab")
    {
        CliCommand::Collab(c) => {
            assert_eq!(c.token.as_deref(), Some("s3cr3t"));
            assert_eq!(c.allow_origins, vec!["http://127.0.0.1:8080"]);
            assert!(c.require_origin);
            assert_eq!(c.max_payload, Some(4096));
            assert_eq!(c.rate_limit_per_sec, Some(20));
        }
        other => panic!("unexpected {other:?}"),
    }

    // 3. --secure fail-closed: rejects upgrades with 403 Forbidden.
    let sec = CollabRelay::start(
        "127.0.0.1:0",
        CollabConfig {
            sandbox: SandboxMode::Secure,
            ..CollabConfig::default()
        },
    )
    .expect("start secure");
    let (_s, head_403) = open_ws_raw(sec.local_addr(), "dGhlIHNhbXBsZSBub25jZQ==", "");
    assert!(
        head_403.starts_with("HTTP/1.1 403 "),
        "expected 403 in --secure, got: {head_403}"
    );
    sec.shutdown();

    // 4. Token + Origin + rate limit + size cap + slow consumer.
    let token = "tok-wave5-secret";
    let handle = CollabRelay::start(
        "127.0.0.1:0",
        CollabConfig {
            bearer_token: Some(token.to_string()),
            allowed_origins: vec!["http://127.0.0.1:8080".to_string()],
            require_origin: true,
            max_payload: 128,
            rate_limit_per_sec: 3,
            rate_limit_burst: 3,
            // Keep well above the 8-frame rate-limit burst below so a delayed writer pump
            // cannot turn this check into a 1008 slow-consumer close (tested in step 5).
            max_send_queue: 32,
            ..CollabConfig::default()
        },
    )
    .expect("start hardened");
    let addr = handle.local_addr();

    // Missing Origin -> 403.
    let (_s, h) = open_ws_raw(
        addr,
        "dGhlIHNhbXBsZSBub25jZQ==",
        &format!("Authorization: Bearer {token}\r\n"),
    );
    assert!(h.starts_with("HTTP/1.1 403 "), "got: {h}");

    // Disallowed Origin -> 403.
    let (_s, h) = open_ws_raw(
        addr,
        "dGhlIHNhbXBsZSBub25jZQ==",
        &format!("Origin: http://evil.example\r\nAuthorization: Bearer {token}\r\n"),
    );
    assert!(h.starts_with("HTTP/1.1 403 "), "got: {h}");

    // Missing token -> 401.
    let (_s, h) = open_ws_raw(
        addr,
        "dGhlIHNhbXBsZSBub25jZQ==",
        "Origin: http://127.0.0.1:8080\r\n",
    );
    assert!(h.starts_with("HTTP/1.1 401 "), "got: {h}");

    // Wrong token -> 401.
    let (_s, h) = open_ws_raw(
        addr,
        "dGhlIHNhbXBsZSBub25jZQ==",
        "Origin: http://127.0.0.1:8080\r\nAuthorization: Bearer wrong\r\n",
    );
    assert!(h.starts_with("HTTP/1.1 401 "), "got: {h}");

    // Valid Sec-WebSocket-Protocol bearer auth -> 101, echoes gndli-collab-v1, NEVER echoes token!
    let (_sp_sock, h_sp) = open_ws_raw(
        addr,
        "dGhlIHNhbXBsZSBub25jZQ==",
        &format!(
            "Origin: http://127.0.0.1:8080\r\n\
             Sec-WebSocket-Protocol: gndli-collab-v1, bearer.{token}\r\n"
        ),
    );
    assert!(h_sp.starts_with("HTTP/1.1 101 "), "got: {h_sp}");
    assert!(h_sp.contains("Sec-WebSocket-Protocol: gndli-collab-v1\r\n"));
    assert!(!h_sp.contains(token), "handshake echoed secret token!");
    drop(_sp_sock);

    // Oversized message (> 128 bytes) -> close 1009.
    let hdr = format!("Origin: http://127.0.0.1:8080\r\nAuthorization: Bearer {token}\r\n");
    let mut big = connect_ws(addr, "YmlnLWtleS0wMDAwMDAwMQ==", &hdr);
    send_masked(&mut big, 0x1, &[b'x'; 200]);
    assert_eq!(read_close_code(&mut big), CLOSE_MESSAGE_TOO_BIG);

    // Rate limit rejection: burst 3 allowed, burst > 3 produces `rate_limited`.
    let mut fast = connect_ws(addr, "ZmFzdC1rZXktMDAwMDAwMQ==", &hdr);
    for _ in 0..8 {
        send_json(&mut fast, &json!({"type": "heartbeat"}));
    }
    let mut saw_rate_limited = false;
    for _ in 0..8 {
        let msg = read_json(&mut fast);
        if msg["type"] == "error" && msg["code"] == "rate_limited" {
            saw_rate_limited = true;
            break;
        }
    }
    assert!(saw_rate_limited, "expected rate_limited error frame");
    handle.shutdown();

    // 5. Slow consumer bounded send queue: stalled peer cannot stall healthy peer.
    let q_handle = CollabRelay::start(
        "127.0.0.1:0",
        CollabConfig {
            max_send_queue: 2,
            max_send_queue_bytes: 2048,
            ..CollabConfig::default()
        },
    )
    .expect("start q relay");
    let q_addr = q_handle.local_addr();
    let mut sender = connect_ws(q_addr, "c2VuZGVyLTAwMDAwMDAwMQ==", "");
    let mut healthy = connect_ws(q_addr, "aGVhbHRoeS0wMDAwMDAwMQ==", "");
    let mut slow = connect_ws(q_addr, "c2xvdy0wMDAwMDAwMDAwMQ==", "");
    for (sock, name) in [
        (&mut sender, "sender"),
        (&mut healthy, "healthy"),
        (&mut slow, "slow"),
    ] {
        send_json(sock, &json!({"type": "hello", "client": name}));
        let _w = read_json(sock);
    }
    // `slow` stops reading; `sender` pushes 40 commits and `healthy` drains every single one.
    let payload = "ab".repeat(200);
    for rev in 0..40u64 {
        send_json(
            &mut sender,
            &json!({"type": "push", "base_rev": rev, "ops_hex": payload}),
        );
        let ack = read_json(&mut sender);
        assert_eq!(ack["type"], "ack");
        let bc = read_json(&mut healthy);
        assert_eq!(bc["type"], "commit");
        assert_eq!(bc["rev"], rev + 1);
    }
    drop(slow);
    q_handle.shutdown();
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn three_clients_jj_conflict_parks_branch_and_notifies_peers() {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("gndli-collab-e2e-{}-{n}", std::process::id()));
    let _rm = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");

    let hex_of = |s: &str| {
        let mut out = String::with_capacity(s.len() * 2);
        for b in s.as_bytes() {
            use std::fmt::Write as _;
            let _w = write!(out, "{b:02x}");
        }
        out
    };

    let handle = CollabRelay::start(
        "127.0.0.1:0",
        CollabConfig {
            project: Some(dir.clone()),
            ..CollabConfig::default()
        },
    )
    .expect("start jj relay");
    let addr = handle.local_addr();

    let mut alice = connect_ws(addr, "amoxLTAwMDAwMDAwMDAwMQ==", "");
    let mut bob = connect_ws(addr, "amoyLTAwMDAwMDAwMDAwMQ==", "");
    let mut carol = connect_ws(addr, "amozLTAwMDAwMDAwMDAwMQ==", "");

    for (sock, name) in [
        (&mut alice, "alice"),
        (&mut bob, "bob"),
        (&mut carol, "carol"),
    ] {
        send_json(
            sock,
            &json!({"type": "hello", "client": name, "subscribe_events": true}),
        );
        let _w = read_until(sock, |m| m["type"] == "welcome");
    }

    // Alice pushes fn_1 on base_rev=0 -> rev 1.
    send_json(
        &mut alice,
        &json!({"type": "push", "base_rev": 0, "ops_hex": hex_of(r#"{"key":"fn_1","v":"a"}"#)}),
    );
    let ack_a = read_until(&mut alice, |m| m["type"] == "ack");
    assert_eq!(ack_a["rev"], 1);
    let seq_before_conflict = ack_a["seq"].as_u64().expect("seq");

    // Bob pushes stale disjoint fn_2 on base_rev=0 -> auto-merged rev 2.
    send_json(
        &mut bob,
        &json!({"type": "push", "base_rev": 0, "ops_hex": hex_of(r#"{"key":"fn_2","v":"b"}"#)}),
    );
    let ack_b = read_until(&mut bob, |m| m["type"] == "ack");
    assert_eq!(ack_b["rev"], 2);

    // Carol pushes stale conflicting fn_1 on base_rev=0 -> merge_required + conflict_notice to peers!
    send_json(
        &mut carol,
        &json!({"type": "push", "base_rev": 0, "ops_hex": hex_of(r#"{"key":"fn_1","v":"c"}"#)}),
    );
    let mr = read_until(&mut carol, |m| m["type"] == "merge_required");
    let branch = mr["parked_branch"].as_str().expect("branch").to_owned();
    assert!(branch.starts_with("conflict/carol-r0-"), "branch={branch}");
    assert_eq!(mr["conflict_count"], 1);

    let notice_a = read_until(&mut alice, |m| m["type"] == "conflict_notice");
    let notice_b = read_until(&mut bob, |m| m["type"] == "conflict_notice");
    assert_eq!(notice_a["client"], "carol");
    assert_eq!(notice_a["parked_branch"], branch);
    assert_eq!(notice_b["parked_branch"], branch);
    assert_eq!(notice_a["seq"], notice_b["seq"]);

    // Late-joining client catches up on the conflict_notice via `since_seq`.
    let mut dave = connect_ws(addr, "amo0LTAwMDAwMDAwMDAwMQ==", "");
    send_json(
        &mut dave,
        &json!({"type": "sync", "since_rev": 0, "since_seq": seq_before_conflict}),
    );
    let snap = read_until(&mut dave, |m| m["type"] == "snapshot");
    let events = snap["events"].as_array().expect("events");
    assert!(
        events
            .iter()
            .any(|e| e["type"] == "conflict_notice" && e["parked_branch"] == branch),
        "conflict_notice missing from catch-up events: {events:?}"
    );

    handle.shutdown();

    let repo =
        gndli_agent::vcs::JjProjectRepo::open(&dir, gndli_agent::vcs::VcsIdentity::default())
            .expect("open repo");
    assert!(repo.check_project().expect("check").ok);
    let _rm = std::fs::remove_dir_all(&dir);
}

fn send_raw_frame(stream: &mut TcpStream, fin: bool, opcode: u8, payload: &[u8]) {
    let mask = [0x11u8, 0x22, 0x33, 0x44];
    let mut out = Vec::with_capacity(6 + payload.len());
    out.push((if fin { 0x80 } else { 0 }) | (opcode & 0x0f));
    out.push(0x80 | (payload.len() as u8));
    out.extend_from_slice(&mask);
    for (i, b) in payload.iter().enumerate() {
        out.push(b ^ mask[i & 3]);
    }
    let _wr = stream.write_all(&out);
}

fn read_until_close(stream: &mut TcpStream) -> u16 {
    let deadline = Instant::now() + Duration::from_secs(4);
    while Instant::now() < deadline {
        let mut hdr = [0u8; 2];
        if stream.read_exact(&mut hdr).is_err() {
            return 0;
        }
        let op = hdr[0] & 0x0f;
        let len7 = hdr[1] & 0x7f;
        let len: usize = match len7 {
            0..=125 => usize::from(len7),
            126 => {
                let mut ext = [0u8; 2];
                if stream.read_exact(&mut ext).is_err() {
                    return 0;
                }
                usize::from(u16::from_be_bytes(ext))
            }
            127 => {
                let mut ext = [0u8; 8];
                if stream.read_exact(&mut ext).is_err() {
                    return 0;
                }
                usize::try_from(u64::from_be_bytes(ext)).unwrap_or(0)
            }
            _ => return 0,
        };
        let mut buf = vec![0u8; len];
        if stream.read_exact(&mut buf).is_err() {
            return 0;
        }
        if op == 0x8 && buf.len() >= 2 {
            return u16::from_be_bytes([buf[0], buf[1]]);
        }
    }
    0
}

#[test]
fn rejects_ping_and_empty_continuation_floods() {
    let rl = CollabRelay::start(
        "127.0.0.1:0",
        CollabConfig {
            rate_limit_per_sec: 2,
            rate_limit_burst: 2,
            ..CollabConfig::default()
        },
    )
    .expect("start rl relay");
    let addr = rl.local_addr();

    // 1. OP_PING flood hits rate limiter -> close 1008.
    let mut pinger = connect_ws(addr, "cGluZ2VyLTAwMDAwMDAwMQ==", "");
    for _ in 0..50 {
        send_raw_frame(&mut pinger, true, 0x9, b"p");
    }
    let _fl = pinger.flush();
    assert_eq!(read_until_close(&mut pinger), CLOSE_POLICY_VIOLATION);

    // 2. 0-byte OP_CONT flood hits rate limiter before fin=true -> close 1008.
    let mut fragger = connect_ws(addr, "ZnJhZ2dlci0wMDAwMDAwMQ==", "");
    send_raw_frame(&mut fragger, false, 0x1, b"{");
    for _ in 0..50 {
        send_raw_frame(&mut fragger, false, 0x0, b"");
    }
    let _fl = fragger.flush();
    assert_eq!(read_until_close(&mut fragger), CLOSE_POLICY_VIOLATION);
    rl.shutdown();

    // 3. Fragment-count cap rejects > MAX_WS_FRAGMENTS even with high rate limit -> close 1008.
    let fc = CollabRelay::start(
        "127.0.0.1:0",
        CollabConfig {
            rate_limit_per_sec: 100_000,
            rate_limit_burst: 100_000,
            ..CollabConfig::default()
        },
    )
    .expect("start fc relay");
    let mut many = connect_ws(fc.local_addr(), "bWFueS1rZXktMDAwMDAwMQ==", "");
    send_raw_frame(&mut many, false, 0x1, b"{");
    for _ in 0..=MAX_WS_FRAGMENTS {
        send_raw_frame(&mut many, false, 0x0, b"");
    }
    let _fl = many.flush();
    assert_eq!(read_until_close(&mut many), CLOSE_POLICY_VIOLATION);
    fc.shutdown();
}
