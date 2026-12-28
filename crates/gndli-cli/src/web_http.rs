// SPDX-License-Identifier: MIT OR Apache-2.0
//! HTTP/1.1 response writers, gzip/ETag asset serving, and catalog route handlers for `web_srv`.

#![forbid(unsafe_code)]

use std::io::{self, Read, Seek, SeekFrom, Write};
use std::net::TcpStream;
use std::path::Path;

use gndli_agent::SandboxMode;
use serde::Serialize;

use crate::fs_safe::open_regular_nofollow;
use crate::web_assets::{
    AssetCache, AssetCacheKey, IsaCatalog, KernelCatalog, MAX_GZIP_ENTRY_BYTES,
    gzip_compress_deterministic, if_none_match_matches, is_compressible_path,
};

const COPY_BUF_LEN: usize = 64 * 1024;

pub(crate) const SECURITY_HEADERS: &str = "\
X-Content-Type-Options: nosniff\r\n\
X-Frame-Options: DENY\r\n\
Referrer-Policy: no-referrer\r\n\
Cross-Origin-Resource-Policy: same-origin\r\n\
Cross-Origin-Opener-Policy: same-origin\r\n\
Cross-Origin-Embedder-Policy: require-corp\r\n\
Content-Security-Policy: default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; style-src 'self'; connect-src 'self' http://127.0.0.1:* http://localhost:* ws: wss:; img-src 'self' data: blob:; font-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'\r\n";

pub(crate) const SECURE_SECURITY_HEADERS: &str = "\
X-Content-Type-Options: nosniff\r\n\
X-Frame-Options: DENY\r\n\
Referrer-Policy: no-referrer\r\n\
Cross-Origin-Resource-Policy: same-origin\r\n\
Cross-Origin-Opener-Policy: same-origin\r\n\
Cross-Origin-Embedder-Policy: require-corp\r\n\
Content-Security-Policy: default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data: blob:; font-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'\r\n";

pub(crate) const fn security_headers(secure: bool) -> &'static str {
    if secure {
        SECURE_SECURITY_HEADERS
    } else {
        SECURITY_HEADERS
    }
}

/// Parsed caching and content-negotiation options for one HTTP request.
pub(crate) struct RequestCacheOpts<'a> {
    pub(crate) accept_gzip: bool,
    pub(crate) if_none_match: Option<&'a str>,
    pub(crate) head_only: bool,
    pub(crate) no_decompile: bool,
    pub(crate) secure: bool,
}

/// Parameters controlling `/gndli-config.json` rendering and headers.
#[derive(Clone, Copy)]
pub(crate) struct RuntimeConfigOpts {
    pub(crate) no_decompile: bool,
    pub(crate) secure: bool,
    pub(crate) workbench_ws: bool,
    pub(crate) isa_enabled: bool,
    pub(crate) kernels_enabled: bool,
    pub(crate) world_api: bool,
    pub(crate) head_only: bool,
}

#[derive(Serialize)]
struct RuntimeConfigJson {
    decompile: &'static str,
    allow_disasm: bool,
    allow_ir_output: bool,
    secure: bool,
    workbench_ws: bool,
    isa_enabled: bool,
    kernels_enabled: bool,
    world_api: bool,
}

fn decomp_header(no_decompile: bool) -> &'static str {
    if no_decompile {
        "X-Gndli-Decompile: forbidden\r\n"
    } else {
        ""
    }
}

pub(crate) fn content_type_for(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("js" | "mjs") => "text/javascript; charset=utf-8",
        Some("wasm") => "application/wasm",
        Some("json") => "application/json; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("txt") => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

pub(crate) fn serve_config_json(stream: &mut TcpStream, opts: RuntimeConfigOpts) {
    let payload = RuntimeConfigJson {
        decompile: if opts.no_decompile {
            "forbidden"
        } else {
            "allowed"
        },
        allow_disasm: true,
        allow_ir_output: true,
        secure: opts.secure,
        workbench_ws: opts.workbench_ws,
        isa_enabled: opts.isa_enabled,
        kernels_enabled: opts.kernels_enabled,
        world_api: opts.world_api,
    };
    let mut body = match serde_json::to_string(&payload) {
        Ok(s) => s,
        Err(err) => {
            tracing::error!("gndli web serialize config: {err}");
            write_error_response(
                stream,
                500,
                "Internal Server Error",
                "failed to serialize config",
                opts.head_only,
                opts.secure,
            );
            return;
        }
    };
    body.push('\n');
    let sec_hdrs = security_headers(opts.secure);
    let decomp_hdr = decomp_header(opts.no_decompile);
    let header = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         {sec_hdrs}\
         {decomp_hdr}\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    let res = if opts.head_only {
        stream.write_all(header.as_bytes())
    } else {
        stream
            .write_all(header.as_bytes())
            .and_then(|()| stream.write_all(body.as_bytes()))
    };
    if let Err(err) = res.and_then(|()| stream.flush()) {
        log_unexpected_io("web write config", &err);
    }
}

pub(crate) fn try_serve_isa_route(
    stream: &mut TcpStream,
    decoded: &str,
    catalog: &IsaCatalog,
    sandbox: SandboxMode,
    cache: &AssetCache,
    opts: &RequestCacheOpts<'_>,
) -> bool {
    if decoded == "/isa/index.json" {
        match catalog.index_json() {
            Ok(body) => {
                serve_memory_asset(stream, &body, "application/json; charset=utf-8", true, opts)
            }
            Err(err) => {
                tracing::warn!("gndli web /isa/index.json: {err}");
                write_error_response(
                    stream,
                    500,
                    "Internal Server Error",
                    "failed to build ISA index",
                    opts.head_only,
                    opts.secure,
                );
            }
        }
        return true;
    }
    let Some(name) = decoded.strip_prefix("/isa/") else {
        return false;
    };
    if name.is_empty() {
        write_error_response(
            stream,
            404,
            "Not Found",
            "not found",
            opts.head_only,
            opts.secure,
        );
        return true;
    }
    match catalog.resolve_file(name, sandbox) {
        Ok(file_path) => serve_file(
            stream,
            &file_path,
            Some("application/octet-stream"),
            cache,
            opts,
        ),
        Err(403) => write_error_response(
            stream,
            403,
            "Forbidden",
            "forbidden",
            opts.head_only,
            opts.secure,
        ),
        Err(404) => write_error_response(
            stream,
            404,
            "Not Found",
            "not found",
            opts.head_only,
            opts.secure,
        ),
        Err(_other) => write_error_response(
            stream,
            500,
            "Internal Server Error",
            "failed to export ISA",
            opts.head_only,
            opts.secure,
        ),
    }
    true
}

pub(crate) fn try_serve_kernel_route(
    stream: &mut TcpStream,
    decoded: &str,
    catalog: &KernelCatalog,
    sandbox: SandboxMode,
    cache: &AssetCache,
    opts: &RequestCacheOpts<'_>,
) -> bool {
    if decoded != "/kernels/index.json" && !decoded.starts_with("/kernels/") {
        return false;
    }
    if sandbox.is_secure() {
        write_error_response(
            stream,
            403,
            "Forbidden",
            "forbidden",
            opts.head_only,
            opts.secure,
        );
        return true;
    }
    if decoded == "/kernels/index.json" {
        match catalog.index_json() {
            Ok(body) => {
                serve_memory_asset(stream, &body, "application/json; charset=utf-8", true, opts)
            }
            Err(err) => {
                tracing::warn!("gndli web /kernels/index.json: {err}");
                write_error_response(
                    stream,
                    500,
                    "Internal Server Error",
                    "failed to build kernels index",
                    opts.head_only,
                    opts.secure,
                );
            }
        }
        return true;
    }
    let Some(name) = decoded.strip_prefix("/kernels/") else {
        return false;
    };
    if name.is_empty() {
        write_error_response(
            stream,
            404,
            "Not Found",
            "not found",
            opts.head_only,
            opts.secure,
        );
        return true;
    }
    match catalog.resolve_file(name) {
        Ok(file_path) => serve_file(
            stream,
            &file_path,
            Some("application/octet-stream"),
            cache,
            opts,
        ),
        Err(403) => write_error_response(
            stream,
            403,
            "Forbidden",
            "forbidden",
            opts.head_only,
            opts.secure,
        ),
        Err(_other) => write_error_response(
            stream,
            404,
            "Not Found",
            "not found",
            opts.head_only,
            opts.secure,
        ),
    }
    true
}

fn write_not_modified(stream: &mut TcpStream, etag: &str, no_decompile: bool, secure: bool) {
    let sec_hdrs = security_headers(secure);
    let decomp_hdr = decomp_header(no_decompile);
    let resp = format!(
        "HTTP/1.1 304 Not Modified\r\n\
         ETag: {etag}\r\n\
         Vary: Accept-Encoding\r\n\
         Cache-Control: public, max-age=0, must-revalidate\r\n\
         {sec_hdrs}\
         {decomp_hdr}\
         Connection: close\r\n\r\n"
    );
    if let Err(err) = stream
        .write_all(resp.as_bytes())
        .and_then(|()| stream.flush())
    {
        log_unexpected_io("web write 304", &err);
    }
}

pub(crate) fn serve_memory_asset(
    stream: &mut TcpStream,
    raw: &[u8],
    mime: &str,
    compressible: bool,
    opts: &RequestCacheOpts<'_>,
) {
    let raw_hex = blake3::hash(raw).to_hex();
    let use_gzip = compressible && opts.accept_gzip;
    let etag = if use_gzip {
        format!("\"{raw_hex}-gzip\"")
    } else {
        format!("\"{raw_hex}\"")
    };
    if if_none_match_matches(opts.if_none_match, &etag) {
        write_not_modified(stream, &etag, opts.no_decompile, opts.secure);
        return;
    }
    let compressed_buf = if use_gzip {
        match gzip_compress_deterministic(raw) {
            Ok(buf) => Some(buf),
            Err(err) => {
                log_unexpected_io("web gzip memory", &err);
                None
            }
        }
    } else {
        None
    };
    let (body, encoding_hdr, final_etag) = match compressed_buf.as_deref() {
        Some(gz) => (gz, "Content-Encoding: gzip\r\n", etag),
        None => (raw, "", format!("\"{raw_hex}\"")),
    };
    let sec_hdrs = security_headers(opts.secure);
    let decomp_hdr = decomp_header(opts.no_decompile);
    let header = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: {mime}\r\n\
         Content-Length: {}\r\n\
         {encoding_hdr}\
         ETag: {final_etag}\r\n\
         Vary: Accept-Encoding\r\n\
         Cache-Control: public, max-age=0, must-revalidate\r\n\
         {sec_hdrs}\
         {decomp_hdr}\
         Connection: close\r\n\r\n",
        body.len()
    );
    let res = if opts.head_only {
        stream.write_all(header.as_bytes())
    } else {
        stream
            .write_all(header.as_bytes())
            .and_then(|()| stream.write_all(body))
    };
    if let Err(err) = res.and_then(|()| stream.flush()) {
        log_unexpected_io("web write memory", &err);
    }
}

pub(crate) fn serve_file(
    stream: &mut TcpStream,
    path: &Path,
    mime_override: Option<&str>,
    cache: &AssetCache,
    opts: &RequestCacheOpts<'_>,
) {
    let mime = mime_override.unwrap_or_else(|| content_type_for(path));
    serve_file_with_compress(stream, path, mime, is_compressible_path(path), cache, opts);
}

pub(crate) fn serve_file_with_compress(
    stream: &mut TcpStream,
    path: &Path,
    mime: &str,
    compressible: bool,
    cache: &AssetCache,
    opts: &RequestCacheOpts<'_>,
) {
    let Ok(mut file) = open_regular_nofollow(path) else {
        write_error_response(
            stream,
            404,
            "Not Found",
            "not found",
            opts.head_only,
            opts.secure,
        );
        return;
    };
    let Ok(meta) = file.metadata() else {
        write_error_response(
            stream,
            500,
            "Internal Server Error",
            "failed to stat file",
            opts.head_only,
            opts.secure,
        );
        return;
    };
    if !meta.is_file() {
        write_error_response(
            stream,
            404,
            "Not Found",
            "not found",
            opts.head_only,
            opts.secure,
        );
        return;
    }

    let mut len = meta.len();
    let mut key = AssetCacheKey::from_metadata(path, &meta);
    let sec_hdrs = security_headers(opts.secure);
    let decomp_hdr = decomp_header(opts.no_decompile);

    if compressible && opts.accept_gzip && len <= MAX_GZIP_ENTRY_BYTES {
        let maybe_asset = match cache.get_or_build_gzip(&key, &mut file) {
            Ok(asset) => asset,
            Err(err) => {
                log_unexpected_io("web gzip file", &err);
                write_error_response(
                    stream,
                    500,
                    "Internal Server Error",
                    "failed to read file",
                    opts.head_only,
                    opts.secure,
                );
                return;
            }
        };
        if let Some(asset) = maybe_asset {
            if if_none_match_matches(opts.if_none_match, &asset.etag) {
                write_not_modified(stream, &asset.etag, opts.no_decompile, opts.secure);
                return;
            }
            let header = format!(
                "HTTP/1.1 200 OK\r\n\
                 Content-Type: {mime}\r\n\
                 Content-Length: {}\r\n\
                 Content-Encoding: gzip\r\n\
                 ETag: {}\r\n\
                 Vary: Accept-Encoding\r\n\
                 Cache-Control: public, max-age=0, must-revalidate\r\n\
                 {sec_hdrs}\
                 {decomp_hdr}\
                 Connection: close\r\n\r\n",
                asset.bytes.len(),
                asset.etag
            );
            let res = if opts.head_only {
                stream.write_all(header.as_bytes())
            } else {
                stream
                    .write_all(header.as_bytes())
                    .and_then(|()| stream.write_all(&asset.bytes))
            };
            if let Err(err) = res.and_then(|()| stream.flush()) {
                log_unexpected_io("web write gzip body", &err);
            }
            return;
        }
        // File grew past `MAX_GZIP_ENTRY_BYTES` after `metadata()`: rewind and fall through to raw streaming.
        if let Err(err) = file.seek(SeekFrom::Start(0)) {
            log_unexpected_io("web rewind file", &err);
            write_error_response(
                stream,
                500,
                "Internal Server Error",
                "failed to read file",
                opts.head_only,
                opts.secure,
            );
            return;
        }
        if let Ok(fresh_meta) = file.metadata() {
            len = fresh_meta.len();
            key = AssetCacheKey::from_metadata(path, &fresh_meta);
        }
    }

    let etag = match cache.get_or_hash_raw(&key, &mut file) {
        Ok(etag) => etag,
        Err(err) => {
            log_unexpected_io("web hash file", &err);
            write_error_response(
                stream,
                500,
                "Internal Server Error",
                "failed to read file",
                opts.head_only,
                opts.secure,
            );
            return;
        }
    };
    if if_none_match_matches(opts.if_none_match, &etag) {
        write_not_modified(stream, &etag, opts.no_decompile, opts.secure);
        return;
    }
    let header = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: {mime}\r\n\
         Content-Length: {len}\r\n\
         ETag: {etag}\r\n\
         Vary: Accept-Encoding\r\n\
         Cache-Control: public, max-age=0, must-revalidate\r\n\
         {sec_hdrs}\
         {decomp_hdr}\
         Connection: close\r\n\r\n"
    );

    if let Err(err) = stream.write_all(header.as_bytes()) {
        log_unexpected_io("web write header", &err);
        return;
    }
    if opts.head_only {
        if let Err(err) = stream.flush() {
            log_unexpected_io("web flush head", &err);
        }
        return;
    }

    let mut limited = file.take(len);
    let mut buf = [0u8; COPY_BUF_LEN];
    loop {
        match limited.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if let Err(err) = stream.write_all(&buf[..n]) {
                    log_unexpected_io("web stream body", &err);
                    return;
                }
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                log_unexpected_io("web read file", &err);
                return;
            }
        }
    }
    if let Err(err) = stream.flush() {
        log_unexpected_io("web flush body", &err);
    }
}

pub(crate) fn write_method_not_allowed(stream: &mut TcpStream, allow: &str, secure: bool) {
    let sec_hdrs = security_headers(secure);
    let body = "method not allowed\n";
    let resp = format!(
        "HTTP/1.1 405 Method Not Allowed\r\n\
         Allow: {allow}\r\n\
         Content-Type: text/plain; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         {sec_hdrs}\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    if let Err(err) = stream
        .write_all(resp.as_bytes())
        .and_then(|()| stream.flush())
    {
        log_unexpected_io("web write 405", &err);
    }
}

pub(crate) fn write_error_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    msg: &str,
    head_only: bool,
    secure: bool,
) {
    let sec_hdrs = security_headers(secure);
    let body = format!("{msg}\n");
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: text/plain; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         {sec_hdrs}\
         Connection: close\r\n\r\n",
        body.len()
    );
    let write_res = if head_only {
        stream.write_all(header.as_bytes())
    } else {
        stream
            .write_all(header.as_bytes())
            .and_then(|()| stream.write_all(body.as_bytes()))
    };
    if let Err(err) = write_res.and_then(|()| stream.flush()) {
        log_unexpected_io("web write error", &err);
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
