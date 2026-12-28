//! RFC 6455 HTTP upgrade handshake and low-level WebSocket framing helpers.

use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::sha1::websocket_accept;

/// Maximum permitted HTTP upgrade header size (16 KiB).
pub const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;

/// Maximum RFC 6455 control-frame payload length (125 bytes).
pub const MAX_CONTROL_PAYLOAD: usize = 125;

const READ_CHUNK_LEN: usize = 64 * 1024;

pub(crate) const OP_CONT: u8 = 0x0;
pub(crate) const OP_TEXT: u8 = 0x1;
pub(crate) const OP_BIN: u8 = 0x2;
pub(crate) const OP_CLOSE: u8 = 0x8;
pub(crate) const OP_PING: u8 = 0x9;
pub(crate) const OP_PONG: u8 = 0xA;

/// Shared WebSocket protocol identifier negotiated when using `bearer.<token>` subprotocol auth.
pub(crate) const COLLAB_SUBPROTOCOL: &str = "gndli-collab-v1";

/// Security policy enforced during an RFC 6455 HTTP/1.1 upgrade handshake.
pub(crate) struct HandshakePolicy<'a> {
    pub(crate) require_loopback_origin: bool,
    pub(crate) allowed_origins: &'a [String],
    pub(crate) require_origin: bool,
    pub(crate) bearer_token: Option<&'a str>,
}

impl HandshakePolicy<'static> {
    pub(crate) const fn loopback_only() -> Self {
        Self {
            require_loopback_origin: true,
            allowed_origins: &[],
            require_origin: false,
            bearer_token: None,
        }
    }
}

pub(crate) fn perform_handshake(
    reader: &mut BufReader<TcpStream>,
    writer: &Arc<Mutex<TcpStream>>,
    timeout: Duration,
    shutdown: &AtomicBool,
    policy: &HandshakePolicy<'_>,
) -> bool {
    let deadline = Instant::now() + timeout;
    let mut head = Vec::with_capacity(512);

    loop {
        if shutdown.load(Ordering::Acquire) {
            return false;
        }
        if Instant::now() >= deadline {
            if let Ok(mut s) = writer.lock() {
                write_http_error(&mut s, 408, "Request Timeout", "handshake timed out", None);
            }
            return false;
        }
        match reader.fill_buf() {
            Ok([]) => return false,
            Ok(avail) => {
                let prev_len = head.len();
                let remaining_budget = MAX_HTTP_HEADER_BYTES.saturating_sub(prev_len);
                let take = avail.len().min(remaining_budget + 1);
                head.extend_from_slice(&avail[..take]);

                if let Some(end_idx) = find_crlfcrlf(&head) {
                    let total_head = end_idx + 4;
                    let consumed = total_head.saturating_sub(prev_len);
                    reader.consume(consumed);
                    head.truncate(total_head);
                    if head.contains(&0) {
                        if let Ok(mut s) = writer.lock() {
                            write_http_error(
                                &mut s,
                                400,
                                "Bad Request",
                                "NUL byte in header",
                                None,
                            );
                        }
                        return false;
                    }
                    if head.len() > MAX_HTTP_HEADER_BYTES {
                        if let Ok(mut s) = writer.lock() {
                            write_http_error(
                                &mut s,
                                431,
                                "Request Header Fields Too Large",
                                "HTTP headers exceed 16 KiB limit",
                                None,
                            );
                        }
                        return false;
                    }
                    break;
                }
                reader.consume(take);
                if head.len() > MAX_HTTP_HEADER_BYTES {
                    if let Ok(mut s) = writer.lock() {
                        write_http_error(
                            &mut s,
                            431,
                            "Request Header Fields Too Large",
                            "HTTP headers exceed 16 KiB limit",
                            None,
                        );
                    }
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
            Err(err) => {
                log_unexpected_io("ws handshake read", &err);
                return false;
            }
        }
    }

    let Ok(head_str) = std::str::from_utf8(&head) else {
        if let Ok(mut s) = writer.lock() {
            write_http_error(&mut s, 400, "Bad Request", "invalid UTF-8 header", None);
        }
        return false;
    };

    perform_handshake_from_head(head_str, writer, policy)
}

pub(crate) fn perform_handshake_from_head(
    head_str: &str,
    writer: &Arc<Mutex<TcpStream>>,
    policy: &HandshakePolicy<'_>,
) -> bool {
    let mut lines = head_str.split("\r\n");
    let Some(req_line) = lines.next() else {
        return false;
    };
    let mut parts = req_line.split(' ');
    let (Some(method), Some(_target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        if let Ok(mut s) = writer.lock() {
            write_http_error(&mut s, 400, "Bad Request", "malformed request line", None);
        }
        return false;
    };
    if method != "GET" {
        if let Ok(mut s) = writer.lock() {
            write_http_error(&mut s, 405, "Method Not Allowed", "expected GET", None);
        }
        return false;
    }
    if version != "HTTP/1.1" {
        if let Ok(mut s) = writer.lock() {
            write_http_error(
                &mut s,
                426,
                "Upgrade Required",
                "HTTP/1.1 required",
                Some("Sec-WebSocket-Version: 13"),
            );
        }
        return false;
    }

    let mut headers: BTreeMap<String, String> = BTreeMap::new();
    let mut host_count = 0usize;
    for line in lines {
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            if let Ok(mut s) = writer.lock() {
                write_http_error(&mut s, 400, "Bad Request", "malformed header line", None);
            }
            return false;
        };
        let key = name.trim().to_ascii_lowercase();
        let val = value.trim();
        if key == "host" {
            host_count += 1;
        }
        headers
            .entry(key)
            .and_modify(|existing| {
                existing.push_str(", ");
                existing.push_str(val);
            })
            .or_insert_with(|| val.to_string());
    }

    let Some(host_val) = headers.get("host").map(String::as_str) else {
        if let Ok(mut s) = writer.lock() {
            write_http_error(&mut s, 400, "Bad Request", "missing Host header", None);
        }
        return false;
    };
    if host_count != 1 || !is_valid_host_header(host_val, policy.require_loopback_origin) {
        if let Ok(mut s) = writer.lock() {
            write_http_error(
                &mut s,
                403,
                "Forbidden",
                "invalid or rejected Host header",
                None,
            );
        }
        return false;
    }

    if !check_origin(&headers, policy) {
        if let Ok(mut s) = writer.lock() {
            write_http_error(&mut s, 403, "Forbidden", "WebSocket Origin rejected", None);
        }
        return false;
    }

    let mut negotiated_subprotocol: Option<&str> = None;
    if let Some(expected_token) = policy.bearer_token {
        match check_bearer_auth(&headers, expected_token) {
            AuthOutcome::AuthorizedHeader => {}
            AuthOutcome::AuthorizedSubprotocol => {
                negotiated_subprotocol = Some(COLLAB_SUBPROTOCOL);
            }
            AuthOutcome::Unauthorized => {
                if let Ok(mut s) = writer.lock() {
                    write_http_error(
                        &mut s,
                        401,
                        "Unauthorized",
                        "missing or invalid bearer token",
                        Some("WWW-Authenticate: Bearer realm=\"gndli-collab\""),
                    );
                }
                return false;
            }
        }
    } else if headers.get("sec-websocket-protocol").is_some_and(|protos| {
        protos
            .split(',')
            .map(str::trim)
            .any(|p| p == COLLAB_SUBPROTOCOL)
    }) {
        negotiated_subprotocol = Some(COLLAB_SUBPROTOCOL);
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
        if let Ok(mut s) = writer.lock() {
            write_http_error(
                &mut s,
                400,
                "Bad Request",
                "missing Upgrade/Connection websocket headers",
                None,
            );
        }
        return false;
    }

    let version_ok = headers
        .get("sec-websocket-version")
        .is_some_and(|v| v.trim() == "13");
    if !version_ok {
        if let Ok(mut s) = writer.lock() {
            write_http_error(
                &mut s,
                426,
                "Upgrade Required",
                "unsupported WebSocket version",
                Some("Sec-WebSocket-Version: 13"),
            );
        }
        return false;
    }

    let Some(ws_key) = headers.get("sec-websocket-key").map(|s| s.trim()) else {
        if let Ok(mut s) = writer.lock() {
            write_http_error(
                &mut s,
                400,
                "Bad Request",
                "missing Sec-WebSocket-Key",
                None,
            );
        }
        return false;
    };
    if !is_valid_ws_key(ws_key) {
        if let Ok(mut s) = writer.lock() {
            write_http_error(
                &mut s,
                400,
                "Bad Request",
                "invalid Sec-WebSocket-Key",
                None,
            );
        }
        return false;
    }

    let accept = websocket_accept(ws_key);
    let subproto_hdr = negotiated_subprotocol
        .map_or_else(String::new, |p| format!("Sec-WebSocket-Protocol: {p}\r\n"));
    let response = format!(
        "HTTP/1.1 101 Switching Protocols\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         {subproto_hdr}\
         Sec-WebSocket-Accept: {accept}\r\n\r\n"
    );
    if let Ok(mut s) = writer.lock() {
        if let Err(err) = s.write_all(response.as_bytes()).and_then(|()| s.flush()) {
            log_unexpected_io("ws handshake write", &err);
            return false;
        }
        return true;
    }
    false
}

enum AuthOutcome {
    AuthorizedHeader,
    AuthorizedSubprotocol,
    Unauthorized,
}

pub(crate) fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let mut diff = a.len() ^ b.len();
    for i in 0..max_len {
        let ba = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(ba ^ bb);
    }
    diff == 0
}

fn check_bearer_auth(headers: &BTreeMap<String, String>, expected: &str) -> AuthOutcome {
    if let Some(auth) = headers.get("authorization") {
        let trimmed = auth.trim();
        if let Some((scheme, token)) = trimmed.split_once(' ')
            && scheme.eq_ignore_ascii_case("bearer")
            && ct_eq(token.trim().as_bytes(), expected.as_bytes())
        {
            return AuthOutcome::AuthorizedHeader;
        }
    }
    if let Some(protos) = headers.get("sec-websocket-protocol") {
        let mut saw_sub = false;
        let mut tok_ok = false;
        for part in protos.split(',').map(str::trim) {
            if part == COLLAB_SUBPROTOCOL {
                saw_sub = true;
            } else if let Some(tok) = part.strip_prefix("bearer.")
                && ct_eq(tok.as_bytes(), expected.as_bytes())
            {
                tok_ok = true;
            }
        }
        if saw_sub && tok_ok {
            return AuthOutcome::AuthorizedSubprotocol;
        }
    }
    AuthOutcome::Unauthorized
}

fn check_origin(headers: &BTreeMap<String, String>, policy: &HandshakePolicy<'_>) -> bool {
    let Some(origin) = headers.get("origin").map(|s| s.trim()) else {
        return !policy.require_origin;
    };
    if !policy.allowed_origins.is_empty() {
        return policy
            .allowed_origins
            .iter()
            .any(|allowed| allowed.trim().eq_ignore_ascii_case(origin));
    }
    if policy.require_loopback_origin {
        is_loopback_origin(origin)
    } else {
        false
    }
}

pub(crate) fn is_loopback_origin(origin: &str) -> bool {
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
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1"
}

/// Validate an HTTP `Host` header value (and require loopback hostname when `require_loopback`).
pub(crate) fn is_valid_host_header(raw: &str, require_loopback: bool) -> bool {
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
    let host = if let Some(after) = trimmed.strip_prefix('[') {
        let Some((ipv6, tail)) = after.split_once(']') else {
            return false;
        };
        if !tail.is_empty() && !tail.strip_prefix(':').is_some_and(is_valid_port) {
            return false;
        }
        if require_loopback {
            return ipv6 == "::1";
        }
        return !ipv6.is_empty() && ipv6.bytes().all(|b| b.is_ascii_hexdigit() || b == b':');
    } else if let Some((h, port)) = trimmed.rsplit_once(':') {
        if !is_valid_port(port) {
            return false;
        }
        h
    } else {
        trimmed
    };
    if host.is_empty() {
        return false;
    }
    if require_loopback {
        host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1"
    } else {
        host.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
    }
}

fn is_valid_port(raw: &str) -> bool {
    !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit()) && raw.parse::<u16>().is_ok()
}

fn is_valid_ws_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= 128
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
}

fn find_crlfcrlf(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

pub(crate) struct WsFrame {
    pub(crate) fin: bool,
    pub(crate) opcode: u8,
    pub(crate) payload: Vec<u8>,
}

pub(crate) enum FrameError {
    Closed,
    Shutdown,
    Timeout,
    Unmasked,
    TooBig,
    Protocol(&'static str),
}

fn read_exact_until(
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
            Err(err) => {
                log_unexpected_io("ws frame read", &err);
                return Err(FrameError::Closed);
            }
        }
    }
    Ok(())
}

pub(crate) fn read_frame(
    reader: &mut BufReader<TcpStream>,
    max_payload: usize,
    timeout: Duration,
    shutdown: &AtomicBool,
) -> Result<WsFrame, FrameError> {
    let deadline = Instant::now() + timeout;
    let mut hdr = [0u8; 2];
    read_exact_until(reader, &mut hdr, deadline, shutdown)?;

    let fin = (hdr[0] & 0x80) != 0;
    let rsv = hdr[0] & 0x70;
    let opcode = hdr[0] & 0x0f;
    let masked = (hdr[1] & 0x80) != 0;
    let len7 = hdr[1] & 0x7f;

    if rsv != 0 {
        return Err(FrameError::Protocol("non-zero RSV bits"));
    }
    if !matches!(
        opcode,
        OP_CONT | OP_TEXT | OP_BIN | OP_CLOSE | OP_PING | OP_PONG
    ) {
        return Err(FrameError::Protocol("unknown opcode"));
    }
    if !masked {
        return Err(FrameError::Unmasked);
    }

    let is_control = opcode >= 0x8;
    let payload_len: u64 = match len7 {
        0..=125 => u64::from(len7),
        126 => {
            let mut ext = [0u8; 2];
            read_exact_until(reader, &mut ext, deadline, shutdown)?;
            let val = u64::from(u16::from_be_bytes(ext));
            if val < 126 {
                return Err(FrameError::Protocol("non-minimal 16-bit frame length"));
            }
            val
        }
        127 => {
            let mut ext = [0u8; 8];
            read_exact_until(reader, &mut ext, deadline, shutdown)?;
            let val = u64::from_be_bytes(ext);
            if (val >> 63) != 0 {
                return Err(FrameError::Protocol("64-bit length has MSB set"));
            }
            if val <= u64::from(u16::MAX) {
                return Err(FrameError::Protocol("non-minimal 64-bit frame length"));
            }
            val
        }
        _ => return Err(FrameError::Protocol("invalid length byte")),
    };

    if is_control {
        if !fin || payload_len > MAX_CONTROL_PAYLOAD as u64 {
            return Err(FrameError::Protocol("invalid control frame"));
        }
    } else if payload_len > max_payload as u64 {
        return Err(FrameError::TooBig);
    }
    let len = usize::try_from(payload_len).map_err(|_err| FrameError::TooBig)?;

    let mut mask = [0u8; 4];
    read_exact_until(reader, &mut mask, deadline, shutdown)?;

    // Read in bounded chunks so a truncated header-only frame cannot pre-allocate 4 MiB,
    // without zero-initializing 64 KiB on the stack for tiny control/input frames.
    let mut payload = Vec::with_capacity(len.min(READ_CHUNK_LEN));
    if len <= 1024 {
        let mut small = [0u8; 1024];
        if len > 0 {
            read_exact_until(reader, &mut small[..len], deadline, shutdown)?;
            payload.extend_from_slice(&small[..len]);
        }
    } else {
        let mut scratch = vec![0u8; len.min(READ_CHUNK_LEN)];
        let mut remaining = len;
        while remaining > 0 {
            let step = remaining.min(scratch.len());
            read_exact_until(reader, &mut scratch[..step], deadline, shutdown)?;
            payload.extend_from_slice(&scratch[..step]);
            remaining -= step;
        }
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

pub(crate) fn send_frame(writer: &Arc<Mutex<TcpStream>>, opcode: u8, payload: &[u8]) -> bool {
    let Ok(mut stream) = writer.lock() else {
        return false;
    };
    write_raw_frame(&mut stream, opcode, payload)
}

fn write_raw_frame(stream: &mut TcpStream, opcode: u8, payload: &[u8]) -> bool {
    let mut hdr = [0u8; 10];
    hdr[0] = 0x80 | (opcode & 0x0f);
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

    let res = stream
        .write_all(&hdr[..hdr_len])
        .and_then(|()| stream.write_all(payload))
        .and_then(|()| stream.flush());
    if let Err(err) = res {
        log_unexpected_io("ws frame write", &err);
        return false;
    }
    true
}

pub(crate) fn send_close_frame(stream: &mut TcpStream, code: u16, reason: &str) {
    let take = reason.floor_char_boundary(MAX_CONTROL_PAYLOAD - 2);
    let reason_bytes = &reason.as_bytes()[..take];
    let mut payload = Vec::with_capacity(2 + reason_bytes.len());
    payload.extend_from_slice(&code.to_be_bytes());
    payload.extend_from_slice(reason_bytes);
    let _sent = write_raw_frame(stream, OP_CLOSE, &payload);
}

pub(crate) fn close_and_flush(writer: &Arc<Mutex<TcpStream>>, code: u16, reason: &str) {
    if let Ok(mut stream) = writer.lock() {
        send_close_frame(&mut stream, code, reason);
        if let Err(err) = stream.shutdown(Shutdown::Write) {
            log_unexpected_io("ws shutdown write", &err);
        }
    }
}

pub(crate) fn write_http_error(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    msg: &str,
    extra_header: Option<&str>,
) {
    let body = format!("{msg}\n");
    let extra = extra_header.map_or_else(String::new, |h| format!("{h}\r\n"));
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         {extra}\
         Content-Type: text/plain; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Cross-Origin-Opener-Policy: same-origin\r\n\
         Cross-Origin-Embedder-Policy: require-corp\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    if let Err(err) = stream
        .write_all(resp.as_bytes())
        .and_then(|()| stream.flush())
    {
        log_unexpected_io("ws write http error", &err);
    }
}

pub(crate) fn log_unexpected_io(ctx: &str, err: &io::Error) {
    if !matches!(
        err.kind(),
        io::ErrorKind::BrokenPipe
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::TimedOut
            | io::ErrorKind::WouldBlock
            | io::ErrorKind::NotConnected
    ) {
        tracing::warn!("gndli {ctx}: {err}");
    }
}
