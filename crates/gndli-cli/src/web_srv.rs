//! Clean-room loopback HTTP/1.1 static file server for the `gndli-web` workbench.

#![forbid(unsafe_code)]

use std::io::{self, BufRead, BufReader};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use gndli_agent::SandboxMode;

use crate::error::CliError;
use crate::fs_safe::reject_symlink_if_exists;
use crate::web_assets::{AssetCache, IsaCatalog, KernelCatalog, accepts_gzip};
use crate::web_http::{
    RequestCacheOpts, RuntimeConfigOpts, log_unexpected_io, serve_config_json, serve_file,
    serve_file_with_compress, serve_memory_asset, try_serve_isa_route, try_serve_kernel_route,
    write_error_response, write_method_not_allowed,
};
use crate::workbench_ws::{MAX_WORKBENCH_FRAME_BYTES, WorkbenchHub, handle_workbench_ws};
use crate::ws_frame::is_valid_host_header;

/// Default loopback bind address for [`WebServer`].
pub const DEFAULT_WEB_BIND: &str = "127.0.0.1:8080";

/// Default static asset directory served by [`WebServer`].
pub const DEFAULT_STATIC_DIR: &str = "crates/gndli-web/web";

/// Maximum accepted HTTP request header size in bytes (16 KiB).
pub const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;

/// Default cap on concurrent HTTP worker threads.
pub const DEFAULT_MAX_CONNECTIONS: usize = 64;

/// Default cap on concurrent `/workbench/ws` WebSocket connections (separate pool from HTTP).
pub const DEFAULT_MAX_WS_CONNECTIONS: usize = 16;

const POLL_SLICE: Duration = Duration::from_millis(50);
const MAX_REJECT_THREADS: usize = 16;

/// Configuration for [`WebServer`].
#[derive(Clone, Debug)]
pub struct WebConfig {
    /// Root directory containing static files.
    pub static_dir: PathBuf,
    /// Optional `.wasm` file served specifically at `/gndli_web.wasm`.
    pub wasm_override: Option<PathBuf>,
    /// Optional prebuilt `.gisa` directory or Ghidra `Processors` directory served at `/isa/`.
    pub isa_dir: Option<PathBuf>,
    /// Optional `.gisa` v2 cache directory for lazy exports from a `Processors` `isa_dir`.
    pub isa_cache_dir: Option<PathBuf>,
    /// Optional single-directory local kernel/initrd catalog served at `/kernels/` (forbidden under `--secure`).
    pub kernels_dir: Option<PathBuf>,
    /// Maximum total time allowed to read a request header.
    pub read_timeout: Duration,
    /// Socket write timeout applied to responses.
    pub write_timeout: Duration,
    /// Maximum concurrent active HTTP connections.
    pub max_connections: usize,
    /// Maximum concurrent `/workbench/ws` WebSocket connections (isolated from HTTP pool).
    pub max_ws_connections: usize,
    /// Allow binding to a non-loopback address (default `false`; always rejected in `--secure`).
    pub allow_non_loopback: bool,
    /// Propagate `--no-decompile` to the browser UI via `/gndli-config.json` and response headers.
    pub no_decompile: bool,
    /// Sandbox mode (`SandboxMode::Secure` rejects `/workbench/ws` upgrades with `403`).
    pub sandbox: SandboxMode,
    /// Maximum outbound `GDFB`/`GDAU` binary frame size in bytes on `/workbench/ws`.
    pub max_ws_frame_bytes: usize,
    /// Optional shared [`WorkbenchHub`] used by `/workbench/ws` (created automatically if `None`).
    pub workbench_hub: Option<Arc<WorkbenchHub>>,
}

impl Default for WebConfig {
    fn default() -> Self {
        Self {
            static_dir: PathBuf::from(DEFAULT_STATIC_DIR),
            wasm_override: None,
            isa_dir: None,
            isa_cache_dir: None,
            kernels_dir: None,
            read_timeout: Duration::from_secs(10),
            write_timeout: Duration::from_secs(10),
            max_connections: DEFAULT_MAX_CONNECTIONS,
            max_ws_connections: DEFAULT_MAX_WS_CONNECTIONS,
            allow_non_loopback: false,
            no_decompile: false,
            sandbox: SandboxMode::Standard,
            max_ws_frame_bytes: MAX_WORKBENCH_FRAME_BYTES,
            workbench_hub: None,
        }
    }
}

/// Handle to a running [`WebServer`] background thread.
pub struct WebHandle {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    workbench: Arc<WorkbenchHub>,
    accept_thread: Mutex<Option<JoinHandle<()>>>,
    workers: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

impl WebHandle {
    /// Return the local address the server is bound to (useful with `127.0.0.1:0`).
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Return the shared [`WorkbenchHub`] streaming `GDFB`/`GDAU` frames to `/workbench/ws`.
    #[must_use]
    pub const fn workbench(&self) -> &Arc<WorkbenchHub> {
        &self.workbench
    }

    /// Return `true` while shutdown has not been requested.
    #[must_use]
    pub fn is_running(&self) -> bool {
        !self.shutdown.load(Ordering::Acquire)
    }

    /// Signal graceful shutdown and wait for the listener and active worker threads to exit.
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        if let Ok(mut slot) = self.accept_thread.lock()
            && let Some(handle) = slot.take()
            && let Err(panic_payload) = handle.join()
        {
            tracing::error!("gndli web accept thread panicked: {panic_payload:?}");
        }
        if let Ok(mut list) = self.workers.lock() {
            for handle in list.drain(..) {
                if let Err(panic_payload) = handle.join() {
                    tracing::error!("gndli web worker thread panicked: {panic_payload:?}");
                }
            }
        }
    }
}

impl Drop for WebHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct SharedWeb {
    canon_root: PathBuf,
    canon_wasm: Option<PathBuf>,
    asset_cache: AssetCache,
    isa_catalog: Option<IsaCatalog>,
    kernel_catalog: Option<KernelCatalog>,
    read_timeout: Duration,
    write_timeout: Duration,
    max_connections: usize,
    max_ws_connections: usize,
    no_decompile: bool,
    sandbox: SandboxMode,
    local_is_loopback: bool,
    workbench: Arc<WorkbenchHub>,
    active_http: AtomicUsize,
    active_ws: AtomicUsize,
    shutdown: Arc<AtomicBool>,
}

struct ConnSlot {
    shared: Arc<SharedWeb>,
}

impl Drop for ConnSlot {
    fn drop(&mut self) {
        self.shared.active_http.fetch_sub(1, Ordering::AcqRel);
    }
}

struct WsSlot {
    shared: Arc<SharedWeb>,
}

impl Drop for WsSlot {
    fn drop(&mut self) {
        self.shared.active_ws.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Minimal clean-room HTTP/1.1 static file server.
pub struct WebServer;

impl WebServer {
    /// Start serving static files from `config.static_dir` on `bind_addr`.
    pub fn start(bind_addr: &str, config: WebConfig) -> Result<WebHandle, CliError> {
        if config.sandbox.is_secure() && config.allow_non_loopback {
            return Err(CliError::runtime(
                "sandbox violation: --allow-non-loopback is forbidden in --secure mode",
            ));
        }
        let resolved: Vec<SocketAddr> = bind_addr
            .to_socket_addrs()
            .map_err(|err| CliError::usage(format!("invalid bind address `{bind_addr}`: {err}")))?
            .collect();
        if resolved.is_empty() {
            return Err(CliError::usage(format!(
                "bind address `{bind_addr}` did not resolve"
            )));
        }
        if !config.allow_non_loopback && resolved.iter().any(|a| !a.ip().is_loopback()) {
            return Err(CliError::usage(format!(
                "refusing to bind web server to non-loopback address `{bind_addr}` without --allow-non-loopback"
            )));
        }

        if config.sandbox.is_secure() {
            reject_symlink_if_exists(&config.static_dir)?;
            if let Some(ref wasm_p) = config.wasm_override {
                reject_symlink_if_exists(wasm_p)?;
            }
        }
        let canon_root = std::fs::canonicalize(&config.static_dir).map_err(|err| {
            CliError::runtime(format!(
                "failed to resolve static directory `{}`: {err}",
                config.static_dir.display()
            ))
        })?;
        if !canon_root.is_dir() {
            return Err(CliError::runtime(format!(
                "static path `{}` is not a directory",
                canon_root.display()
            )));
        }

        let canon_wasm = match &config.wasm_override {
            Some(path) => {
                let resolved_wasm = std::fs::canonicalize(path).map_err(|err| {
                    CliError::runtime(format!(
                        "failed to resolve --wasm path `{}`: {err}",
                        path.display()
                    ))
                })?;
                if !resolved_wasm.is_file() {
                    return Err(CliError::runtime(format!(
                        "--wasm path `{}` is not a regular file",
                        resolved_wasm.display()
                    )));
                }
                Some(resolved_wasm)
            }
            None => None,
        };

        let isa_catalog = match &config.isa_dir {
            Some(dir) => Some(IsaCatalog::open(
                dir,
                config.isa_cache_dir.as_deref(),
                config.sandbox,
            )?),
            None => None,
        };
        let kernel_catalog = match &config.kernels_dir {
            Some(dir) => Some(KernelCatalog::open(dir, config.sandbox)?),
            None => None,
        };

        let listener = TcpListener::bind(resolved.as_slice())?;
        let addr = listener.local_addr()?;
        if !config.allow_non_loopback && !addr.ip().is_loopback() {
            return Err(CliError::usage(format!(
                "refusing non-loopback listener `{addr}` without --allow-non-loopback"
            )));
        }
        listener.set_nonblocking(true)?;

        let shutdown = Arc::new(AtomicBool::new(false));
        let workers: Arc<Mutex<Vec<JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));
        let workbench = config
            .workbench_hub
            .unwrap_or_else(|| Arc::new(WorkbenchHub::new(config.max_ws_frame_bytes)));
        let shared = Arc::new(SharedWeb {
            canon_root,
            canon_wasm,
            asset_cache: AssetCache::default(),
            isa_catalog,
            kernel_catalog,
            read_timeout: config.read_timeout.max(Duration::from_millis(100)),
            write_timeout: config.write_timeout.max(Duration::from_millis(100)),
            max_connections: config.max_connections.max(1),
            max_ws_connections: config.max_ws_connections.max(1),
            no_decompile: config.no_decompile,
            sandbox: config.sandbox,
            local_is_loopback: addr.ip().is_loopback(),
            workbench: Arc::clone(&workbench),
            active_http: AtomicUsize::new(0),
            active_ws: AtomicUsize::new(0),
            shutdown: Arc::clone(&shutdown),
        });

        let accept_shared = Arc::clone(&shared);
        let accept_workers = Arc::clone(&workers);
        let accept_thread = thread::Builder::new()
            .name("gndli-web-accept".to_string())
            .spawn(move || accept_loop(listener, accept_shared, accept_workers))?;

        Ok(WebHandle {
            addr,
            shutdown,
            workbench,
            accept_thread: Mutex::new(Some(accept_thread)),
            workers,
        })
    }
}

fn accept_loop(
    listener: TcpListener,
    shared: Arc<SharedWeb>,
    workers: Arc<Mutex<Vec<JoinHandle<()>>>>,
) {
    let rejectors = Arc::new(AtomicUsize::new(0));
    while !shared.shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, peer)) => {
                reap_finished(&workers);
                if !try_acquire_counter(&shared.active_http, shared.max_connections) {
                    reject_busy_async(&rejectors, stream, shared.sandbox.is_secure());
                    continue;
                }
                let slot = ConnSlot {
                    shared: Arc::clone(&shared),
                };
                match thread::Builder::new()
                    .name("gndli-web-conn".to_string())
                    .spawn(move || handle_connection(stream, peer, slot))
                {
                    Ok(handle) => {
                        if let Ok(mut list) = workers.lock() {
                            list.push(handle);
                        }
                    }
                    Err(err) => {
                        log_unexpected_io("web spawn worker", &err);
                    }
                }
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(15));
            }
            Err(err) => {
                log_unexpected_io("web accept", &err);
                thread::sleep(Duration::from_millis(25));
            }
        }
    }
}

fn reject_busy_async(rejectors: &Arc<AtomicUsize>, mut stream: TcpStream, secure: bool) {
    let prev = rejectors.fetch_add(1, Ordering::AcqRel);
    if prev >= MAX_REJECT_THREADS {
        rejectors.fetch_sub(1, Ordering::AcqRel);
        return;
    }
    let counter = Arc::clone(rejectors);
    let spawned = thread::Builder::new()
        .name("gndli-web-reject".to_string())
        .spawn(move || {
            let _nb = stream.set_nonblocking(false);
            let _wt = stream.set_write_timeout(Some(Duration::from_secs(2)));
            write_error_response(
                &mut stream,
                503,
                "Service Unavailable",
                "busy",
                false,
                secure,
            );
            counter.fetch_sub(1, Ordering::AcqRel);
        });
    if spawned.is_err() {
        rejectors.fetch_sub(1, Ordering::AcqRel);
    }
}

pub(crate) fn try_acquire_counter(counter: &AtomicUsize, limit: usize) -> bool {
    let mut current = counter.load(Ordering::Acquire);
    while current < limit {
        match counter.compare_exchange_weak(
            current,
            current + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return true,
            Err(observed) => current = observed,
        }
    }
    false
}

pub(crate) fn reap_finished(workers: &Mutex<Vec<JoinHandle<()>>>) {
    if let Ok(mut list) = workers.lock() {
        let mut i = 0;
        while i < list.len() {
            if list[i].is_finished() {
                let handle = list.swap_remove(i);
                if let Err(panic_payload) = handle.join() {
                    tracing::error!("gndli web worker panicked: {panic_payload:?}");
                }
            } else {
                i += 1;
            }
        }
    }
}

pub(crate) enum HeadReadError {
    TooLarge,
    Timeout,
    BadRequest,
    Closed,
}

pub(crate) fn read_request_head(
    reader: &mut BufReader<TcpStream>,
    deadline: Instant,
    shutdown: &AtomicBool,
) -> Result<Vec<u8>, HeadReadError> {
    let mut buf = Vec::with_capacity(512);
    loop {
        if shutdown.load(Ordering::Acquire) {
            return Err(HeadReadError::Closed);
        }
        if Instant::now() >= deadline {
            return Err(HeadReadError::Timeout);
        }
        match reader.fill_buf() {
            Ok([]) => return Err(HeadReadError::Closed),
            Ok(avail) => {
                let prev_len = buf.len();
                let remaining = MAX_HTTP_HEADER_BYTES.saturating_sub(prev_len);
                let take = avail.len().min(remaining + 1);
                buf.extend_from_slice(&avail[..take]);
                if let Some(end_idx) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let total = end_idx + 4;
                    let consumed = total.saturating_sub(prev_len);
                    reader.consume(consumed);
                    buf.truncate(total);
                    if buf.contains(&0) {
                        return Err(HeadReadError::BadRequest);
                    }
                    if buf.len() > MAX_HTTP_HEADER_BYTES {
                        return Err(HeadReadError::TooLarge);
                    }
                    return Ok(buf);
                }
                reader.consume(take);
                if buf.contains(&0) {
                    return Err(HeadReadError::BadRequest);
                }
                if buf.len() > MAX_HTTP_HEADER_BYTES {
                    return Err(HeadReadError::TooLarge);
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
                log_unexpected_io("web read header", &err);
                return Err(HeadReadError::Closed);
            }
        }
    }
}

fn handle_connection(stream: TcpStream, peer: SocketAddr, slot: ConnSlot) {
    let shared = Arc::clone(&slot.shared);
    let secure = shared.sandbox.is_secure();
    if let Err(err) = stream.set_nonblocking(false) {
        log_unexpected_io("web set_nonblocking", &err);
        return;
    }
    if let Err(err) = stream.set_read_timeout(Some(POLL_SLICE.min(shared.read_timeout))) {
        log_unexpected_io("web set_read_timeout", &err);
        return;
    }
    if let Err(err) = stream.set_write_timeout(Some(shared.write_timeout)) {
        log_unexpected_io("web set_write_timeout", &err);
        return;
    }

    let deadline = Instant::now() + shared.read_timeout;
    let mut reader = BufReader::with_capacity(4096, stream);
    let raw_head_res = read_request_head(&mut reader, deadline, &shared.shutdown);
    let raw_head = match raw_head_res {
        Ok(head) => head,
        Err(HeadReadError::TooLarge) => {
            let mut stream = reader.into_inner();
            write_error_response(
                &mut stream,
                431,
                "Request Header Fields Too Large",
                "request headers exceed 16 KiB limit",
                false,
                secure,
            );
            return;
        }
        Err(HeadReadError::Timeout) => {
            let mut stream = reader.into_inner();
            write_error_response(
                &mut stream,
                408,
                "Request Timeout",
                "request header read timed out",
                false,
                secure,
            );
            return;
        }
        Err(HeadReadError::BadRequest) => {
            let mut stream = reader.into_inner();
            write_error_response(
                &mut stream,
                400,
                "Bad Request",
                "malformed HTTP request",
                false,
                secure,
            );
            return;
        }
        Err(HeadReadError::Closed) => return,
    };

    let Ok(head_str) = std::str::from_utf8(&raw_head) else {
        let mut stream = reader.into_inner();
        write_error_response(
            &mut stream,
            400,
            "Bad Request",
            "invalid UTF-8 in request",
            false,
            secure,
        );
        return;
    };

    let mut lines = head_str.split("\r\n");
    let Some(req_line) = lines.next() else {
        let mut stream = reader.into_inner();
        write_error_response(
            &mut stream,
            400,
            "Bad Request",
            "empty request",
            false,
            secure,
        );
        return;
    };

    let mut parts = req_line.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        let mut stream = reader.into_inner();
        write_error_response(
            &mut stream,
            400,
            "Bad Request",
            "malformed request line",
            false,
            secure,
        );
        return;
    };

    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        let mut stream = reader.into_inner();
        write_error_response(
            &mut stream,
            505,
            "HTTP Version Not Supported",
            "unsupported HTTP version",
            false,
            secure,
        );
        return;
    }

    let head_only = match method {
        "GET" => false,
        "HEAD" => true,
        _ => {
            let mut stream = reader.into_inner();
            write_method_not_allowed(&mut stream, "GET, HEAD", secure);
            return;
        }
    };

    let mut host_header: Option<&str> = None;
    let mut host_count = 0usize;
    let mut accept_encoding = String::new();
    let mut if_none_match = String::new();
    for line in lines {
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            let mut stream = reader.into_inner();
            write_error_response(
                &mut stream,
                400,
                "Bad Request",
                "malformed header line",
                head_only,
                secure,
            );
            return;
        };
        let key = name.trim();
        let val = value.trim();
        if key.eq_ignore_ascii_case("host") {
            host_count += 1;
            host_header = Some(val);
        } else if key.eq_ignore_ascii_case("accept-encoding") && !val.is_empty() {
            if !accept_encoding.is_empty() {
                accept_encoding.push(',');
            }
            accept_encoding.push_str(val);
        } else if key.eq_ignore_ascii_case("if-none-match") && !val.is_empty() {
            if !if_none_match.is_empty() {
                if_none_match.push(',');
            }
            if_none_match.push_str(val);
        }
    }
    let req_opts = RequestCacheOpts {
        accept_gzip: accepts_gzip(
            (!accept_encoding.is_empty()).then_some(accept_encoding.as_str()),
        ),
        if_none_match: (!if_none_match.is_empty()).then_some(if_none_match.as_str()),
        head_only,
        no_decompile: shared.no_decompile,
        secure,
    };
    if (version == "HTTP/1.1" && host_count != 1) || host_count > 1 {
        let mut stream = reader.into_inner();
        write_error_response(
            &mut stream,
            400,
            "Bad Request",
            "missing or duplicate Host header",
            head_only,
            secure,
        );
        return;
    }
    if let Some(host_val) = host_header
        && !is_valid_host_header(host_val, shared.local_is_loopback)
    {
        let mut stream = reader.into_inner();
        write_error_response(
            &mut stream,
            403,
            "Forbidden",
            "invalid or rejected Host header",
            head_only,
            secure,
        );
        return;
    }

    let no_query = target.split_once('?').map_or(target, |(p, _)| p);
    let path_only = no_query.split_once('#').map_or(no_query, |(p, _)| p);

    if !path_only.starts_with('/') {
        let mut stream = reader.into_inner();
        write_error_response(
            &mut stream,
            400,
            "Bad Request",
            "request target must start with '/'",
            head_only,
            secure,
        );
        return;
    }

    let decoded = match percent_decode_path(path_only) {
        Ok(d) => d,
        Err(status) => {
            let mut stream = reader.into_inner();
            let (reason, msg) = if status == 403 {
                ("Forbidden", "path forbidden")
            } else {
                ("Bad Request", "invalid percent-encoding or path")
            };
            write_error_response(&mut stream, status, reason, msg, head_only, secure);
            return;
        }
    };

    if decoded == "/workbench/ws" {
        if secure {
            let mut stream = reader.into_inner();
            write_error_response(
                &mut stream,
                403,
                "Forbidden",
                "sandbox violation: /workbench/ws is forbidden in --secure mode",
                head_only,
                secure,
            );
            return;
        }
        if !peer.ip().is_loopback() || !shared.local_is_loopback {
            let mut stream = reader.into_inner();
            write_error_response(
                &mut stream,
                403,
                "Forbidden",
                "/workbench/ws is restricted to loopback listeners and peers",
                head_only,
                secure,
            );
            return;
        }
        if head_only {
            let mut stream = reader.into_inner();
            write_method_not_allowed(&mut stream, "GET", secure);
            return;
        }
        if !try_acquire_counter(&shared.active_ws, shared.max_ws_connections) {
            let mut stream = reader.into_inner();
            write_error_response(
                &mut stream,
                503,
                "Service Unavailable",
                "workbench websocket pool full",
                false,
                secure,
            );
            return;
        }
        let _ws_slot = WsSlot {
            shared: Arc::clone(&shared),
        };
        // Release the HTTP connection slot before entering the long-lived WebSocket loop,
        // passing `reader` intact so any bytes already buffered past `\r\n\r\n` are preserved.
        drop(slot);
        handle_workbench_ws(reader, head_str, &shared.workbench, &shared.shutdown);
        return;
    }

    let mut stream = reader.into_inner();

    if decoded == "/gndli-config.json" {
        serve_config_json(
            &mut stream,
            RuntimeConfigOpts {
                no_decompile: shared.no_decompile,
                secure,
                workbench_ws: !secure && shared.local_is_loopback,
                isa_enabled: shared.isa_catalog.is_some(),
                kernels_enabled: shared.kernel_catalog.is_some() && !secure,
                world_api: false,
                head_only,
            },
        );
        return;
    }

    if let Some(ref catalog) = shared.isa_catalog
        && try_serve_isa_route(
            &mut stream,
            &decoded,
            catalog,
            shared.sandbox,
            &shared.asset_cache,
            &req_opts,
        )
    {
        return;
    } else if shared.isa_catalog.is_none() && decoded == "/isa/index.json" {
        if secure {
            write_error_response(
                &mut stream,
                403,
                "Forbidden",
                "forbidden",
                head_only,
                secure,
            );
        } else {
            serve_memory_asset(
                &mut stream,
                b"[]",
                "application/json; charset=utf-8",
                true,
                &req_opts,
            );
        }
        return;
    }

    if let Some(ref catalog) = shared.kernel_catalog
        && try_serve_kernel_route(
            &mut stream,
            &decoded,
            catalog,
            shared.sandbox,
            &shared.asset_cache,
            &req_opts,
        )
    {
        return;
    } else if shared.kernel_catalog.is_none() && decoded == "/kernels/index.json" {
        if secure {
            write_error_response(
                &mut stream,
                403,
                "Forbidden",
                "forbidden",
                head_only,
                secure,
            );
        } else {
            serve_memory_asset(
                &mut stream,
                b"[]",
                "application/json; charset=utf-8",
                true,
                &req_opts,
            );
        }
        return;
    }

    if decoded == "/gndli_web.wasm"
        && let Some(wasm_path) = &shared.canon_wasm
    {
        serve_file_with_compress(
            &mut stream,
            wasm_path,
            "application/wasm",
            true,
            &shared.asset_cache,
            &req_opts,
        );
        return;
    }

    match resolve_static_path(&shared.canon_root, &decoded) {
        Ok(file_path) => serve_file(
            &mut stream,
            &file_path,
            None,
            &shared.asset_cache,
            &req_opts,
        ),
        Err(403) => write_error_response(
            &mut stream,
            403,
            "Forbidden",
            "forbidden",
            head_only,
            secure,
        ),
        Err(_other) => write_error_response(
            &mut stream,
            404,
            "Not Found",
            "not found",
            head_only,
            secure,
        ),
    }
}

pub(crate) fn percent_decode_path(raw: &str) -> Result<String, u16> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == 0 || b == b'\\' {
            return Err(400);
        }
        if b == b'%' {
            if i + 2 >= bytes.len() {
                return Err(400);
            }
            let hi = hex_nibble(bytes[i + 1]).ok_or(400u16)?;
            let lo = hex_nibble(bytes[i + 2]).ok_or(400u16)?;
            let decoded = (hi << 4) | lo;
            if decoded == 0 || decoded == b'\\' {
                return Err(400);
            }
            if decoded == b'/' {
                return Err(403);
            }
            out.push(decoded);
            i += 3;
        } else {
            out.push(b);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_err| 400u16)
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub(crate) fn resolve_static_path(canon_root: &Path, decoded: &str) -> Result<PathBuf, u16> {
    for segment in decoded.split('/') {
        if segment == ".." {
            return Err(403);
        }
    }

    let trimmed = decoded.trim_start_matches('/');
    let mut rel = PathBuf::new();
    for segment in trimmed.split('/') {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if segment == ".." || segment.contains('\\') || segment.contains('\0') {
            return Err(403);
        }
        rel.push(segment);
    }

    if rel.as_os_str().is_empty() || decoded.ends_with('/') {
        rel.push("index.html");
    }

    for comp in rel.components() {
        if !matches!(comp, Component::Normal(_)) {
            return Err(403);
        }
    }

    let candidate = canon_root.join(&rel);
    let canon = std::fs::canonicalize(&candidate).map_err(|err| {
        if err.kind() == io::ErrorKind::PermissionDenied {
            403u16
        } else {
            404u16
        }
    })?;

    if !canon.starts_with(canon_root) {
        return Err(403);
    }

    if canon.is_dir() {
        let index = std::fs::canonicalize(canon.join("index.html")).map_err(|_err| 404u16)?;
        if !index.starts_with(canon_root) {
            return Err(403);
        }
        if !index.is_file() {
            return Err(404);
        }
        return Ok(index);
    }

    if !canon.is_file() {
        return Err(404);
    }
    Ok(canon)
}
