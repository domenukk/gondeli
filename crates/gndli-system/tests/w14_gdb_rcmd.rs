// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14 regression tests for GDB `qRcmd` (`monitor <cmd>`) support in [`GdbServer`].

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use gndli_system::Machine;
use gndli_system::gdb::{
    GdbServer, InMemoryConnection, MAX_MONITOR_CMD_BYTES, MAX_MONITOR_REPLY_BYTES, MonitorHandler,
};

const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";
const NIBBLE_BITS: u32 = 4;
const NIBBLE_MASK: u8 = 0x0f;
const HEX_RADIX: u32 = 16;
/// A lone `0xff` byte is never valid UTF-8.
const INVALID_UTF8_HEX: &str = "ff";

fn hex(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for &b in s.as_bytes() {
        out.push(char::from(HEX_DIGITS[usize::from(b >> NIBBLE_BITS)]));
        out.push(char::from(HEX_DIGITS[usize::from(b & NIBBLE_MASK)]));
    }
    out
}

fn unhex(reply: &[u8]) -> String {
    assert!(reply.len().is_multiple_of(2), "odd-length hex reply");
    let bytes: Vec<u8> = reply
        .chunks(2)
        .map(|pair| {
            let text = std::str::from_utf8(pair).expect("ascii hex");
            u8::from_str_radix(text, HEX_RADIX).expect("valid hex digit pair")
        })
        .collect();
    String::from_utf8(bytes).expect("utf-8 monitor output")
}

fn rcmd(srv: &mut GdbServer<'_>, cmd: &str) -> Vec<u8> {
    srv.handle_packet(format!("qRcmd,{}", hex(cmd)).as_bytes())
}

#[test]
fn builtin_help_info_ttd_and_unknown() {
    let mut m = Machine::new();
    let mut srv = GdbServer::new(&mut m);
    let help = unhex(&rcmd(&mut srv, "help"));
    assert!(help.contains("help") && help.contains("info") && help.contains("ttd"));
    assert_eq!(unhex(&srv.handle_packet(b"qRcmd,")), help);
    assert_eq!(unhex(&rcmd(&mut srv, "  help \n")), help);

    let info = unhex(&rcmd(&mut srv, "info"));
    assert!(info.contains("chips: 0"), "{info}");
    assert!(info.contains("selected_chip: 0"), "{info}");
    assert!(info.contains("ttd_sessions: 0"), "{info}");

    let ttd = unhex(&rcmd(&mut srv, "ttd"));
    assert!(ttd.contains("not attached"), "{ttd}");

    let unknown = unhex(&rcmd(&mut srv, "decompile main"));
    assert!(unknown.contains("unknown monitor command"), "{unknown}");
}

#[test]
fn malformed_hex_rejected_with_e22() {
    let mut m = Machine::new();
    let mut srv = GdbServer::new(&mut m);
    assert_eq!(srv.handle_packet(b"qRcmd,686"), b"E22");
    assert_eq!(srv.handle_packet(b"qRcmd,zz"), b"E22");
    assert_eq!(srv.handle_packet(b"qRcmd,6g"), b"E22");
    assert_eq!(
        srv.handle_packet(format!("qRcmd,{INVALID_UTF8_HEX}").as_bytes()),
        b"E22"
    );
    let too_long = "a".repeat(MAX_MONITOR_CMD_BYTES + 1);
    assert_eq!(rcmd(&mut srv, &too_long), b"E22");
    let at_cap = "a".repeat(MAX_MONITOR_CMD_BYTES);
    let reply = unhex(&rcmd(&mut srv, &at_cap));
    assert!(reply.contains("unknown monitor command"));
}

#[test]
fn custom_handler_receives_command_and_replies() {
    let mut m = Machine::new();
    let mut srv = GdbServer::new(&mut m);
    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let handler: MonitorHandler = Box::new(move |cmd: &str| {
        sink.lock().expect("lock").push(cmd.to_string());
        if cmd == "quiet" {
            String::new()
        } else {
            format!("echo:{cmd}\n")
        }
    });
    srv.set_monitor_handler(handler);

    assert_eq!(unhex(&rcmd(&mut srv, "hello world")), "echo:hello world\n");
    assert_eq!(rcmd(&mut srv, "quiet"), b"OK");
    // Handler replaces built-ins entirely.
    assert_eq!(unhex(&rcmd(&mut srv, "help")), "echo:help\n");
    // Invalid hex never reaches the handler.
    assert_eq!(srv.handle_packet(b"qRcmd,0"), b"E22");
    assert_eq!(
        *seen.lock().expect("lock"),
        vec![
            "hello world".to_string(),
            "quiet".to_string(),
            "help".to_string()
        ]
    );

    srv.clear_monitor_handler();
    assert!(unhex(&rcmd(&mut srv, "help")).contains("monitor commands"));
    assert!(format!("{srv:?}").contains("monitor_handler: false"));
}

#[test]
fn oversized_output_truncated_to_packet_budget() {
    let mut m = Machine::new();
    let mut srv = GdbServer::new(&mut m);
    srv.set_monitor_handler(Box::new(|_cmd: &str| {
        "x".repeat(MAX_MONITOR_REPLY_BYTES + 1)
    }));
    let reply = rcmd(&mut srv, "big");
    assert_eq!(reply.len(), MAX_MONITOR_REPLY_BYTES * 2);
}

#[test]
fn rcmd_over_framed_in_memory_connection() {
    let mut m = Machine::new();
    let mut srv = GdbServer::new(&mut m);
    srv.set_monitor_handler(Box::new(|cmd: &str| format!("got {cmd}")));
    let mut conn = InMemoryConnection::new();
    conn.push_packet(format!("qRcmd,{}", hex("reset halt")).as_bytes());
    conn.push_packet(b"qRcmd,xyz");
    assert_eq!(srv.process_available(&mut conn).expect("process"), 2);
    let packets = conn.take_response_packets();
    assert_eq!(packets.len(), 2);
    assert_eq!(unhex(packets[0].as_bytes()), "got reset halt");
    assert_eq!(packets[1], "E22");
}
