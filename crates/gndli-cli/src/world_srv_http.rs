// SPDX-License-Identifier: MIT OR Apache-2.0
//! HTTP/1.1 header/query/body parsing, auth/CORS helpers, and response writers for [`crate::world_srv`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io::{self, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use serde::Serialize;

use crate::web_http::{log_unexpected_io, write_error_response};
use crate::world_srv::{MAX_WORLD_BINARY_BODY_BYTES, MAX_WORLD_JSON_BODY_BYTES};
use crate::ws_frame::{ct_eq, is_loopback_origin};

const BODY_READ_CHUNK: usize = 64 * 1024;

const API_BASE_SECURITY_HEADERS: &str = "\
X-Content-Type-Options: nosniff\r\n\
X-Frame-Options: DENY\r\n\
Referrer-Policy: no-referrer\r\n\
Cache-Control: no-store\r\n\
Vary: Origin\r\n";

pub(crate) struct ParsedHeaders<'a> {
    pub(crate) host: Option<&'a str>,
    pub(crate) host_count: usize,
    pub(crate) origin: Option<&'a str>,
    pub(crate) origin_count: usize,
    pub(crate) authorization: Option<&'a str>,
    pub(crate) auth_count: usize,
    pub(crate) content_length: Option<&'a str>,
    pub(crate) content_length_count: usize,
    pub(crate) has_transfer_encoding: bool,
    pub(crate) accept_encoding: String,
    pub(crate) if_none_match: String,
}

pub(crate) fn parse_headers<'a>(
    lines: impl Iterator<Item = &'a str>,
) -> Result<ParsedHeaders<'a>, ()> {
    let mut out = ParsedHeaders {
        host: None,
        host_count: 0,
        origin: None,
        origin_count: 0,
        authorization: None,
        auth_count: 0,
        content_length: None,
        content_length_count: 0,
        has_transfer_encoding: false,
        accept_encoding: String::new(),
        if_none_match: String::new(),
    };
    for line in lines {
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(());
        };
        let key = name.trim();
        let val = value.trim();
        if key.eq_ignore_ascii_case("host") {
            out.host_count += 1;
            out.host = Some(val);
        } else if key.eq_ignore_ascii_case("origin") {
            out.origin_count += 1;
            out.origin = Some(val);
        } else if key.eq_ignore_ascii_case("authorization") {
            out.auth_count += 1;
            out.authorization = Some(val);
        } else if key.eq_ignore_ascii_case("content-length") {
            out.content_length_count += 1;
            out.content_length = Some(val);
        } else if key.eq_ignore_ascii_case("transfer-encoding") {
            out.has_transfer_encoding = true;
        } else if key.eq_ignore_ascii_case("accept-encoding") && !val.is_empty() {
            if !out.accept_encoding.is_empty() {
                out.accept_encoding.push(',');
            }
            out.accept_encoding.push_str(val);
        } else if key.eq_ignore_ascii_case("if-none-match") && !val.is_empty() {
            if !out.if_none_match.is_empty() {
                out.if_none_match.push(',');
            }
            out.if_none_match.push_str(val);
        }
    }
    Ok(out)
}

/// Parse a URL query string into a percent-decoded sorted map.
pub(crate) fn parse_query_params(raw: Option<&str>) -> Result<BTreeMap<String, String>, String> {
    let mut out = BTreeMap::new();
    let Some(qs) = raw else {
        return Ok(out);
    };
    for pair in qs.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k_raw, v_raw) = pair.split_once('=').unwrap_or((pair, ""));
        let key = percent_decode_query(k_raw)?;
        let val = percent_decode_query(v_raw)?;
        let _prev = out.insert(key, val);
    }
    Ok(out)
}

fn percent_decode_query(raw: &str) -> Result<String, String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == 0 {
            return Err("NUL byte in query string".to_string());
        }
        if b == b'%' {
            if i + 2 >= bytes.len() {
                return Err("truncated percent-encoding in query string".to_string());
            }
            let hi = hex_nibble(bytes[i + 1])
                .ok_or_else(|| "invalid hex digit in query string".to_string())?;
            let lo = hex_nibble(bytes[i + 2])
                .ok_or_else(|| "invalid hex digit in query string".to_string())?;
            let decoded = (hi << 4) | lo;
            if decoded == 0 {
                return Err("encoded NUL byte in query string".to_string());
            }
            out.push(decoded);
            i += 3;
        } else {
            out.push(b);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_err| "invalid UTF-8 in query string".to_string())
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub(crate) fn is_origin_allowed(
    origin: &str,
    local_is_loopback: bool,
    allowed_origins: &[String],
) -> bool {
    if origin.is_empty() || origin.bytes().any(|b| b.is_ascii_control()) {
        return false;
    }
    if local_is_loopback && is_loopback_origin(origin) {
        return true;
    }
    allowed_origins
        .iter()
        .any(|allowed| allowed.trim().eq_ignore_ascii_case(origin))
}

pub(crate) fn is_bearer_authorized(headers: &ParsedHeaders<'_>, expected: &str) -> bool {
    if headers.auth_count != 1 {
        return false;
    }
    let Some(raw) = headers.authorization else {
        return false;
    };
    let Some((scheme, token)) = raw.split_once(' ') else {
        return false;
    };
    scheme.eq_ignore_ascii_case("bearer") && ct_eq(token.trim().as_bytes(), expected.as_bytes())
}

pub(crate) fn body_limit_for(path: &str) -> usize {
    if matches!(
        path,
        "/api/world/snapshot-import" | "/api/world/load-chip-image"
    ) {
        MAX_WORLD_BINARY_BODY_BYTES
    } else {
        MAX_WORLD_JSON_BODY_BYTES
    }
}

pub(crate) enum BodyReadError {
    Status(u16, &'static str),
    Closed,
}

pub(crate) fn read_request_body(
    reader: &mut BufReader<TcpStream>,
    headers: &ParsedHeaders<'_>,
    limit: usize,
    deadline: Instant,
    shutdown: &AtomicBool,
) -> Result<Vec<u8>, BodyReadError> {
    if headers.has_transfer_encoding {
        return Err(BodyReadError::Status(
            501,
            "Transfer-Encoding is not supported; send Content-Length",
        ));
    }
    if headers.content_length_count == 0 {
        return Ok(Vec::new());
    }
    if headers.content_length_count > 1 {
        return Err(BodyReadError::Status(
            400,
            "duplicate Content-Length header",
        ));
    }
    let raw_len = headers.content_length.unwrap_or("");
    if raw_len.is_empty() || !raw_len.bytes().all(|b| b.is_ascii_digit()) {
        return Err(BodyReadError::Status(400, "invalid Content-Length header"));
    }
    let declared = raw_len
        .parse::<u64>()
        .map_err(|_ov| BodyReadError::Status(413, "request body exceeds size limit"))?;
    if declared > limit as u64 {
        return Err(BodyReadError::Status(
            413,
            "request body exceeds size limit",
        ));
    }
    let total = usize::try_from(declared)
        .map_err(|_ov| BodyReadError::Status(413, "request body exceeds size limit"))?;
    if total == 0 {
        return Ok(Vec::new());
    }

    let mut body = Vec::with_capacity(total.min(BODY_READ_CHUNK));
    let mut chunk = vec![0u8; total.min(BODY_READ_CHUNK)];
    let mut remaining = total;
    while remaining > 0 {
        if shutdown.load(Ordering::Acquire) {
            return Err(BodyReadError::Closed);
        }
        if Instant::now() >= deadline {
            return Err(BodyReadError::Status(408, "request body read timed out"));
        }
        let step = remaining.min(chunk.len());
        match reader.read(&mut chunk[..step]) {
            Ok(0) => {
                return Err(BodyReadError::Status(
                    400,
                    "unexpected EOF reading request body",
                ));
            }
            Ok(n) => {
                body.extend_from_slice(&chunk[..n]);
                remaining -= n;
            }
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) => {}
            Err(err) => {
                log_unexpected_io("world read body", &err);
                return Err(BodyReadError::Closed);
            }
        }
    }
    Ok(body)
}

pub(crate) fn send_guard_error(
    stream: &mut TcpStream,
    is_api: bool,
    head_only: bool,
    secure: bool,
    status: u16,
    msg: &str,
) {
    if is_api {
        write_api_error(stream, status, msg, None, None);
    } else {
        write_error_response(
            stream,
            status,
            reason_phrase(status),
            msg,
            head_only,
            secure,
        );
    }
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "Internal Server Error",
    }
}

fn format_cors_headers(origin: Option<&str>) -> String {
    match origin {
        Some(orig) => format!(
            "Access-Control-Allow-Origin: {orig}\r\n\
             Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
             Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
             Cross-Origin-Resource-Policy: cross-origin\r\n"
        ),
        None => String::new(),
    }
}

pub(crate) fn write_no_content(stream: &mut TcpStream, cors_origin: Option<&str>) {
    let cors = format_cors_headers(cors_origin);
    let resp = format!(
        "HTTP/1.1 204 No Content\r\n\
         Content-Length: 0\r\n\
         {API_BASE_SECURITY_HEADERS}\
         {cors}\
         Connection: close\r\n\r\n"
    );
    if let Err(err) = stream
        .write_all(resp.as_bytes())
        .and_then(|()| stream.flush())
    {
        log_unexpected_io("world write 204", &err);
    }
}

#[derive(Serialize)]
struct ApiErrorBody<'a> {
    ok: bool,
    error: &'a str,
}

pub(crate) fn write_api_json(
    stream: &mut TcpStream,
    status: u16,
    json: &str,
    cors_origin: Option<&str>,
    extra_header: Option<&str>,
) {
    write_api_bytes(
        stream,
        status,
        "application/json; charset=utf-8",
        json.as_bytes(),
        cors_origin,
        extra_header,
    );
}

pub(crate) fn write_api_error(
    stream: &mut TcpStream,
    status: u16,
    message: &str,
    cors_origin: Option<&str>,
    extra_header: Option<&str>,
) {
    let payload = ApiErrorBody {
        ok: false,
        error: message,
    };
    let json = match serde_json::to_string(&payload) {
        Ok(s) => s,
        Err(err) => {
            tracing::error!("gndli world serialize json error: {err}");
            "{\"ok\":false,\"error\":\"internal serialization error\"}".to_string()
        }
    };
    write_api_json(stream, status, &json, cors_origin, extra_header);
}

pub(crate) fn write_api_bytes(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
    cors_origin: Option<&str>,
    extra_header: Option<&str>,
) {
    let reason = reason_phrase(status);
    let cors = format_cors_headers(cors_origin);
    let extra = extra_header.map_or_else(String::new, |h| format!("{h}\r\n"));
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         {extra}\
         {API_BASE_SECURITY_HEADERS}\
         {cors}\
         Connection: close\r\n\r\n",
        body.len()
    );
    let res = stream
        .write_all(header.as_bytes())
        .and_then(|()| stream.write_all(body))
        .and_then(|()| stream.flush());
    if let Err(err) = res {
        log_unexpected_io("world write response", &err);
    }
}
