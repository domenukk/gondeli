// SPDX-License-Identifier: MIT OR Apache-2.0
//! Minimal RFC 6455 HTTP/1.1 WebSocket upgrade handshake and framing helpers.

use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Shutdown, SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::server::{WORKBENCH_PROTOCOL, WORKBENCH_WS_PATH};
use crate::sha1::websocket_accept;

const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;
const MAX_CONTROL_PAYLOAD: usize = 125;
const READ_CHUNK_LEN: usize = 4_096;

/// WebSocket continuation frame opcode.
const OP_CONT: u8 = 0x0;
/// WebSocket UTF-8 text frame opcode.
pub const OP_TEXT: u8 = 0x1;
/// WebSocket binary frame opcode.
pub const OP_BIN: u8 = 0x2;
/// WebSocket connection-close control opcode.
pub const OP_CLOSE: u8 = 0x8;
/// WebSocket ping control opcode.
pub const OP_PING: u8 = 0x9;
/// WebSocket pong control opcode.
pub const OP_PONG: u8 = 0xA;

/// Decoded RFC 6455 WebSocket frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WsFrame {
    /// Final-fragment flag (`FIN`).
    pub fin: bool,
    /// Four-bit RFC 6455 opcode.
    pub opcode: u8,
    /// Unmasked payload bytes.
    pub payload: Vec<u8>,
}

/// Failure modes reported when reading an inbound WebSocket frame.
pub(crate) enum FrameError {
    Closed,
    Shutdown,
    Timeout,
    Unmasked,
    TooBig,
    Protocol,
}

fn find_crlfcrlf(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn is_valid_port(raw: &str) -> bool {
    !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit()) && raw.parse::<u16>().is_ok()
}

fn is_loopback_origin(origin: &str) -> bool {
    let trimmed = origin.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"));
    let Some(host_port) = rest else {
        return false;
    };
    if host_port.contains('/') || host_port.contains('@') || host_port.contains('?') {
        return false;
    }
    let host = if let Some(after) = host_port.strip_prefix('[') {
        let Some((ipv6, tail)) = after.split_once(']') else {
            return false;
        };
        if !tail.is_empty() && !tail.strip_prefix(':').is_some_and(is_valid_port) {
            return false;
        }
        return ipv6 == "::1";
    } else if let Some((h, port)) = host_port.rsplit_once(':') {
        if !is_valid_port(port) {
            return false;
        }
        h
    } else {
        host_port
    };
    host.eq_ignore_ascii_case("localhost")
        || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn is_valid_loopback_host(raw: &str, bind_addr: SocketAddr) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 255 {
        return false;
    }
    if trimmed.bytes().any(|b| {
        b.is_ascii_control()
            || b.is_ascii_whitespace()
            || matches!(b, b'/' | b'\\' | b'@' | b'?' | b'#' | b',')
    }) {
        return false;
    }
    let (host, port_str) = if let Some(after) = trimmed.strip_prefix('[') {
        let Some((ipv6, tail)) = after.split_once(']') else {
            return false;
        };
        let port = if tail.is_empty() {
            None
        } else {
            let Some(p) = tail.strip_prefix(':') else {
                return false;
            };
            Some(p)
        };
        (ipv6, port)
    } else if let Some((h, port)) = trimmed.rsplit_once(':') {
        (h, Some(port))
    } else {
        (trimmed, None)
    };
    if let Some(p) = port_str {
        if !is_valid_port(p) {
            return false;
        }
        let Ok(port) = p.parse::<u16>() else {
            return false;
        };
        if port != bind_addr.port() {
            return false;
        }
    }
    if host.eq_ignore_ascii_case("localhost") {
        return bind_addr.ip().is_loopback();
    }
    let Ok(ip) = host.parse::<IpAddr>() else {
        return false;
    };
    ip.is_loopback() && ip == bind_addr.ip()
}

fn is_valid_ws_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= 128
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
}

/// Performs the HTTP/1.1 upgrade handshake strictly for `GET /workbench/ws`.
pub(crate) fn perform_handshake(
    reader: &mut BufReader<TcpStream>,
    writer: &Arc<Mutex<TcpStream>>,
    bind_addr: SocketAddr,
    timeout: Duration,
    shutdown: &AtomicBool,
) -> bool {
    let deadline = Instant::now() + timeout;
    let mut head = Vec::with_capacity(512);

    loop {
        if shutdown.load(Ordering::Acquire) {
            return false;
        }
        if Instant::now() >= deadline {
            reply_http_error(writer, 408, "Request Timeout", "handshake timed out", None);
            return false;
        }
        match reader.fill_buf() {
            Ok([]) => return false,
            Ok(avail) => {
                let prev_len = head.len();
                let remaining = MAX_HTTP_HEADER_BYTES.saturating_sub(prev_len);
                let take = avail.len().min(remaining + 1);
                head.extend_from_slice(&avail[..take]);
                if let Some(end_idx) = find_crlfcrlf(&head) {
                    let total = end_idx + 4;
                    let consumed = total.saturating_sub(prev_len);
                    reader.consume(consumed);
                    head.truncate(total);
                    if head.contains(&0) {
                        reply_http_error(writer, 400, "Bad Request", "NUL byte in header", None);
                        return false;
                    }
                    if head.len() > MAX_HTTP_HEADER_BYTES {
                        reply_http_error(
                            writer,
                            431,
                            "Request Header Fields Too Large",
                            "headers exceed 16 KiB limit",
                            None,
                        );
                        return false;
                    }
                    break;
                }
                reader.consume(take);
                if head.len() > MAX_HTTP_HEADER_BYTES {
                    reply_http_error(
                        writer,
                        431,
                        "Request Header Fields Too Large",
                        "headers exceed 16 KiB limit",
                        None,
                    );
                    return false;
                }
            }
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) => {}
            Err(_err) => return false,
        }
    }

    let Ok(head_str) = std::str::from_utf8(&head) else {
        reply_http_error(writer, 400, "Bad Request", "invalid UTF-8 header", None);
        return false;
    };

    let mut lines = head_str.split("\r\n");
    let Some(req_line) = lines.next() else {
        return false;
    };
    let mut parts = req_line.split(' ');
    let Some(method) = parts.next() else {
        reply_http_error(writer, 400, "Bad Request", "malformed request line", None);
        return false;
    };
    let Some(target) = parts.next() else {
        reply_http_error(writer, 400, "Bad Request", "malformed request line", None);
        return false;
    };
    let Some(version) = parts.next() else {
        reply_http_error(writer, 400, "Bad Request", "malformed request line", None);
        return false;
    };
    if parts.next().is_some() {
        reply_http_error(writer, 400, "Bad Request", "malformed request line", None);
        return false;
    }
    if method != "GET" {
        reply_http_error(writer, 405, "Method Not Allowed", "expected GET", None);
        return false;
    }
    let path_only = target.split_once('?').map_or(target, |pair| pair.0);
    if path_only != WORKBENCH_WS_PATH {
        reply_http_error(writer, 404, "Not Found", "expected /workbench/ws", None);
        return false;
    }
    if version != "HTTP/1.1" {
        reply_http_error(
            writer,
            426,
            "Upgrade Required",
            "HTTP/1.1 required",
            Some("Sec-WebSocket-Version: 13"),
        );
        return false;
    }

    let mut headers: BTreeMap<String, String> = BTreeMap::new();
    for line in lines {
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            reply_http_error(writer, 400, "Bad Request", "malformed header line", None);
            return false;
        };
        let key = name.trim().to_ascii_lowercase();
        let val = value.trim();
        headers
            .entry(key)
            .and_modify(|existing| {
                existing.push_str(", ");
                existing.push_str(val);
            })
            .or_insert_with(|| val.to_string());
    }

    let Some(host_hdr) = headers.get("host").map(String::as_str) else {
        reply_http_error(writer, 400, "Bad Request", "missing Host header", None);
        return false;
    };
    if !is_valid_loopback_host(host_hdr, bind_addr) {
        reply_http_error(
            writer,
            403,
            "Forbidden",
            "invalid or non-loopback Host header",
            None,
        );
        return false;
    }
    if let Some(origin) = headers.get("origin")
        && !is_loopback_origin(origin)
    {
        reply_http_error(
            writer,
            403,
            "Forbidden",
            "non-loopback Origin rejected",
            None,
        );
        return false;
    }

    let upgrade_ok = headers.get("upgrade").is_some_and(|v| {
        v.split(',')
            .any(|t| t.trim().eq_ignore_ascii_case("websocket"))
    });
    let conn_ok = headers.get("connection").is_some_and(|v| {
        v.split(',')
            .any(|t| t.trim().eq_ignore_ascii_case("upgrade"))
    });
    if !upgrade_ok || !conn_ok {
        reply_http_error(
            writer,
            400,
            "Bad Request",
            "missing Upgrade/Connection headers",
            None,
        );
        return false;
    }
    if !headers
        .get("sec-websocket-version")
        .is_some_and(|v| v.trim() == "13")
    {
        reply_http_error(
            writer,
            426,
            "Upgrade Required",
            "unsupported WebSocket version",
            Some("Sec-WebSocket-Version: 13"),
        );
        return false;
    }
    let Some(ws_key) = headers.get("sec-websocket-key").map(String::as_str) else {
        reply_http_error(
            writer,
            400,
            "Bad Request",
            "missing Sec-WebSocket-Key",
            None,
        );
        return false;
    };
    if !is_valid_ws_key(ws_key.trim()) {
        reply_http_error(
            writer,
            400,
            "Bad Request",
            "invalid Sec-WebSocket-Key",
            None,
        );
        return false;
    }

    if Instant::now() >= deadline {
        reply_http_error(writer, 408, "Request Timeout", "handshake timed out", None);
        return false;
    }
    let echo_proto = headers
        .get("sec-websocket-protocol")
        .is_some_and(|v| v.split(',').any(|p| p.trim() == WORKBENCH_PROTOCOL));
    let subproto_hdr = if echo_proto {
        format!("Sec-WebSocket-Protocol: {WORKBENCH_PROTOCOL}\r\n")
    } else {
        String::new()
    };
    let accept = websocket_accept(ws_key);
    let response = format!(
        "HTTP/1.1 101 Switching Protocols\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         {subproto_hdr}\
         Sec-WebSocket-Accept: {accept}\r\n\r\n"
    );
    let Ok(mut stream) = writer.lock() else {
        return false;
    };
    stream
        .write_all(response.as_bytes())
        .and_then(|()| stream.flush())
        .is_ok()
}

fn read_exact_timed(
    reader: &mut BufReader<TcpStream>,
    buf: &mut [u8],
    deadline: Instant,
    shutdown: &AtomicBool,
) -> Result<(), FrameError> {
    let mut filled = 0usize;
    while filled < buf.len() {
        if shutdown.load(Ordering::Acquire) {
            return Err(FrameError::Shutdown);
        }
        if Instant::now() >= deadline {
            return Err(FrameError::Timeout);
        }
        match reader.read(&mut buf[filled..]) {
            Ok(0) => return Err(FrameError::Closed),
            Ok(n) => filled += n,
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) => {}
            Err(_err) => return Err(FrameError::Closed),
        }
    }
    Ok(())
}

/// Reads a single masked client-to-server WebSocket frame bounded by `max_payload`.
pub(crate) fn read_frame(
    reader: &mut BufReader<TcpStream>,
    max_payload: usize,
    timeout: Duration,
    shutdown: &AtomicBool,
) -> Result<WsFrame, FrameError> {
    let deadline = Instant::now() + timeout;
    let mut hdr = [0u8; 2];
    read_exact_timed(reader, &mut hdr, deadline, shutdown)?;

    let fin = (hdr[0] & 0x80) != 0;
    let rsv = hdr[0] & 0x70;
    let opcode = hdr[0] & 0x0F;
    let masked = (hdr[1] & 0x80) != 0;
    let len7 = hdr[1] & 0x7F;

    if rsv != 0 {
        return Err(FrameError::Protocol);
    }
    if !matches!(
        opcode,
        OP_CONT | OP_TEXT | OP_BIN | OP_CLOSE | OP_PING | OP_PONG
    ) {
        return Err(FrameError::Protocol);
    }
    if !masked {
        return Err(FrameError::Unmasked);
    }

    let is_control = opcode >= 0x8;
    let payload_len: u64 = match len7 {
        0..=125 => u64::from(len7),
        126 => {
            let mut ext = [0u8; 2];
            read_exact_timed(reader, &mut ext, deadline, shutdown)?;
            let val = u64::from(u16::from_be_bytes(ext));
            if val < 126 {
                return Err(FrameError::Protocol);
            }
            val
        }
        127 => {
            let mut ext = [0u8; 8];
            read_exact_timed(reader, &mut ext, deadline, shutdown)?;
            let val = u64::from_be_bytes(ext);
            if (val >> 63) != 0 || val <= u64::from(u16::MAX) {
                return Err(FrameError::Protocol);
            }
            val
        }
        _ => return Err(FrameError::Protocol),
    };

    if is_control {
        if !fin || payload_len > MAX_CONTROL_PAYLOAD as u64 {
            return Err(FrameError::Protocol);
        }
    } else if payload_len > max_payload as u64 {
        return Err(FrameError::TooBig);
    }
    let len = usize::try_from(payload_len).map_err(|_err| FrameError::TooBig)?;

    let mut mask = [0u8; 4];
    read_exact_timed(reader, &mut mask, deadline, shutdown)?;

    let mut payload = Vec::with_capacity(len.min(READ_CHUNK_LEN));
    let mut scratch = [0u8; READ_CHUNK_LEN];
    let mut remaining = len;
    while remaining > 0 {
        let step = remaining.min(READ_CHUNK_LEN);
        read_exact_timed(reader, &mut scratch[..step], deadline, shutdown)?;
        payload.extend_from_slice(&scratch[..step]);
        remaining -= step;
    }
    for (idx, byte) in payload.iter_mut().enumerate() {
        *byte ^= mask[idx & 3];
    }

    Ok(WsFrame {
        fin,
        opcode,
        payload,
    })
}

/// Writes an unmasked server-to-client WebSocket frame (`FIN = 1`) and flushes `stream`.
pub fn write_raw_frame(stream: &mut TcpStream, opcode: u8, payload: &[u8]) -> bool {
    let mut hdr = [0u8; 10];
    hdr[0] = 0x80 | (opcode & 0x0F);
    let hdr_len = if payload.len() <= 125 {
        hdr[1] = payload.len() as u8;
        2
    } else if let Ok(len16) = u16::try_from(payload.len()) {
        hdr[1] = 126;
        hdr[2..4].copy_from_slice(&len16.to_be_bytes());
        4
    } else {
        hdr[1] = 127;
        hdr[2..10].copy_from_slice(&(payload.len() as u64).to_be_bytes());
        10
    };
    stream
        .write_all(&hdr[..hdr_len])
        .and_then(|()| stream.write_all(payload))
        .and_then(|()| stream.flush())
        .is_ok()
}

pub(crate) fn send_frame(writer: &Arc<Mutex<TcpStream>>, opcode: u8, payload: &[u8]) -> bool {
    let Ok(mut stream) = writer.lock() else {
        return false;
    };
    write_raw_frame(&mut stream, opcode, payload)
}

pub(crate) fn close_and_flush(writer: &Arc<Mutex<TcpStream>>, code: u16, reason: &str) {
    let Ok(mut stream) = writer.lock() else {
        return;
    };
    let rb = reason.as_bytes();
    let take = rb.len().min(MAX_CONTROL_PAYLOAD - 2);
    let mut payload = Vec::with_capacity(2 + take);
    payload.extend_from_slice(&code.to_be_bytes());
    payload.extend_from_slice(&rb[..take]);
    let _sent = write_raw_frame(&mut stream, OP_CLOSE, &payload);
    let _shut = stream.shutdown(Shutdown::Write);
}

fn reply_http_error(
    writer: &Arc<Mutex<TcpStream>>,
    status: u16,
    reason: &str,
    msg: &str,
    extra_header: Option<&str>,
) {
    let Ok(mut stream) = writer.lock() else {
        return;
    };
    let body = format!("{msg}\n");
    let extra = extra_header.map_or_else(String::new, |h| format!("{h}\r\n"));
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         {extra}\
         Content-Type: text/plain; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    let _wrote = stream
        .write_all(resp.as_bytes())
        .and_then(|()| stream.flush());
}

/// Returns `true` when `text` is a compact or whitespace-padded JSON ping object `{"type":"ping"}`.
pub(crate) fn is_ping_json(text: &str) -> bool {
    let compact: String = text.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    compact == "{\"type\":\"ping\"}"
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, TcpListener};
    use std::thread;

    #[test]
    fn host_header_validation_matches_loopback_bind() {
        let v4 = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8766);
        assert!(is_valid_loopback_host("127.0.0.1:8766", v4));
        assert!(is_valid_loopback_host("127.0.0.1", v4));
        assert!(is_valid_loopback_host("localhost:8766", v4));
        assert!(is_valid_loopback_host("LOCALHOST", v4));
        assert!(!is_valid_loopback_host("127.0.0.1:9999", v4));
        assert!(!is_valid_loopback_host("127.0.0.2:8766", v4));
        assert!(!is_valid_loopback_host("[::1]:8766", v4));
        assert!(!is_valid_loopback_host("evil.example:8766", v4));
        assert!(!is_valid_loopback_host("127.0.0.1:8766, localhost", v4));
        assert!(!is_valid_loopback_host("", v4));

        let v6 = SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 8766);
        assert!(is_valid_loopback_host("[::1]:8766", v6));
        assert!(is_valid_loopback_host("[::1]", v6));
        assert!(is_valid_loopback_host("localhost:8766", v6));
        assert!(!is_valid_loopback_host("127.0.0.1:8766", v6));
        assert!(!is_valid_loopback_host("[::1]:1234", v6));

        assert!(is_loopback_origin("http://127.0.0.2:8080"));
        assert!(is_loopback_origin("http://[::1]:8080"));
        assert!(!is_loopback_origin("http://evil.example:8080"));
    }

    #[test]
    fn read_frame_enforces_total_deadline_across_segments() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let sender = thread::spawn(move || {
            let mut client = TcpStream::connect(addr).expect("connect");
            // Send 2-byte header for a 10-byte masked text frame, then trickle mask/payload slowly.
            let _w1 = client.write_all(&[0x81, 0x80 | 10]);
            thread::sleep(Duration::from_millis(80));
            let _w2 = client.write_all(&[1, 2, 3, 4]);
            thread::sleep(Duration::from_millis(250));
        });
        let (server_stream, _peer) = listener.accept().expect("accept");
        server_stream
            .set_read_timeout(Some(Duration::from_millis(20)))
            .expect("timeout");
        let mut reader = BufReader::new(server_stream);
        let shutdown = AtomicBool::new(false);
        let start = Instant::now();
        let res = read_frame(&mut reader, 128, Duration::from_millis(140), &shutdown);
        let elapsed = start.elapsed();
        assert!(matches!(res, Err(FrameError::Timeout)));
        assert!(elapsed >= Duration::from_millis(120) && elapsed < Duration::from_secs(1));
        let _joined = sender.join();
    }
}
