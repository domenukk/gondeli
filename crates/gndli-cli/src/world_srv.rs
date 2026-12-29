// SPDX-License-Identifier: MIT OR Apache-2.0
//! Loopback HTTP/1.1 REST server and optional static UI server for `gndli world serve`.

#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufReader};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use gndli_agent::SandboxMode;
use gndli_agent::gndli_system::{
    ChipId, ChipSnapshot, ClusterSnapshot, MachineSnapshot, WorldExit, WorldRuntime, WorldSnapshot,
};
use gndli_agent::session_world::{WorldIsaCache, load_world_from_spec_with_cache};

use crate::error::CliError;
use crate::web_assets::{AssetCache, IsaCatalog, accepts_gzip};
use crate::web_http::{
    RequestCacheOpts, RuntimeConfigOpts, log_unexpected_io, serve_config_json, serve_file,
    serve_file_with_compress, serve_memory_asset, try_serve_isa_route, write_error_response,
    write_method_not_allowed,
};
use crate::web_srv::{
    DEFAULT_MAX_CONNECTIONS, HeadReadError, percent_decode_path, read_request_head, reap_finished,
    resolve_static_path, try_acquire_counter,
};
use crate::world_srv_api::{ApiError, ApiResponse, dispatch_world_api};
use crate::world_srv_http::{
    BodyReadError, ParsedHeaders, body_limit_for, is_bearer_authorized, is_origin_allowed,
    parse_headers, parse_query_params, read_request_body, send_guard_error, write_api_bytes,
    write_api_error, write_api_json, write_no_content,
};
use crate::ws_frame::is_valid_host_header;

/// Environment variable providing an optional bearer token for `gndli world serve`.
pub const WORLD_TOKEN_ENV: &str = "GNDLI_WORLD_TOKEN";

/// Default maximum request body size for JSON `/api/world/*` endpoints (`16 MiB`).
pub const MAX_WORLD_JSON_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Maximum request body size for `/api/world/snapshot-import` and `/api/world/load-chip-image` (`64 MiB`).
pub const MAX_WORLD_BINARY_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Maximum stored snapshot bookmarks per kind (`world`, `machine`, `cluster`, `chip`).
pub const MAX_WORLD_BOOKMARKS: usize = 256;

const POLL_SLICE: Duration = Duration::from_millis(50);
const IDLE_STEP_SLEEP: Duration = Duration::from_millis(2);
const BUSY_STEP_SLEEP: Duration = Duration::from_millis(1);
const MAX_REJECT_THREADS: usize = 16;

static NEXT_SERVER_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static ACTIVE_WORLD_SERVERS: RefCell<BTreeSet<u64>> = const { RefCell::new(BTreeSet::new()) };
}

/// RAII guard preventing same-thread re-entrant locking of a [`WorldServer`] state mutex.
pub(crate) struct WorldReentryGuard {
    server_id: u64,
}

impl WorldReentryGuard {
    pub(crate) fn enter(server_id: u64) -> Result<Self, &'static str> {
        let res = ACTIVE_WORLD_SERVERS.try_with(|cell| match cell.try_borrow_mut() {
            Ok(mut set) => Ok(set.insert(server_id)),
            Err(_borrowed) => Err(()),
        });
        match res {
            Ok(Ok(true)) => Ok(Self { server_id }),
            Ok(Ok(false)) => Err("re-entrant call on locked world server state"),
            Ok(Err(())) => Err("thread-local state unavailable while locking world server"),
            Err(_access) => Err("thread-local state unavailable while locking world server"),
        }
    }
}

impl Drop for WorldReentryGuard {
    fn drop(&mut self) {
        let res = ACTIVE_WORLD_SERVERS.try_with(|cell| {
            if let Ok(mut set) = cell.try_borrow_mut() {
                let _removed = set.remove(&self.server_id);
            }
        });
        if let Err(_tls) = res {
            tracing::trace!("world server thread-local guard dropped during teardown");
        }
    }
}

/// Configuration for [`WorldServer`].
#[derive(Clone, Debug)]
pub struct WorldServerConfig {
    /// Allow binding to a non-loopback address (default `false`).
    pub allow_non_loopback: bool,
    /// Optional shared bearer token required via `Authorization: Bearer <token>` on `/api/world/*`.
    pub bearer_token: Option<String>,
    /// Explicit allowlist of HTTP `Origin` headers accepted alongside loopback origins.
    pub allowed_origins: Vec<String>,
    /// Optional SLEIGH processor / ISA directory used for decoding and optional `/isa/` catalog.
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory.
    pub cache_dir: Option<PathBuf>,
    /// Optional static web workbench directory (`None` disables static UI and returns `404`).
    pub static_dir: Option<PathBuf>,
    /// Optional `.wasm` binary override served at `/gndli_web.wasm` when `static_dir` is enabled.
    pub wasm_override: Option<PathBuf>,
    /// Propagate `--no-decompile` to `/gndli-config.json` and static responses.
    pub no_decompile: bool,
    /// Active sandbox mode (`SandboxMode::Secure` is unconditionally rejected).
    pub sandbox: SandboxMode,
    /// Maximum total time allowed to read an HTTP request head and body.
    pub read_timeout: Duration,
    /// Socket write timeout applied to responses.
    pub write_timeout: Duration,
    /// Maximum concurrent active HTTP worker threads.
    pub max_connections: usize,
}

impl Default for WorldServerConfig {
    fn default() -> Self {
        Self {
            allow_non_loopback: false,
            bearer_token: None,
            allowed_origins: Vec::new(),
            sleigh_dir: None,
            cache_dir: None,
            static_dir: None,
            wasm_override: None,
            no_decompile: false,
            sandbox: SandboxMode::Standard,
            read_timeout: Duration::from_secs(15),
            write_timeout: Duration::from_secs(15),
            max_connections: DEFAULT_MAX_CONNECTIONS,
        }
    }
}

/// Stored machine-level snapshot bookmark.
pub(crate) struct MachineBookmark {
    pub(crate) machine: String,
    pub(crate) snapshot: MachineSnapshot,
}

/// Stored cluster-level snapshot bookmark.
pub(crate) struct ClusterBookmark {
    pub(crate) machine: String,
    pub(crate) cluster: String,
    pub(crate) snapshot: ClusterSnapshot,
}

/// Stored chip-level snapshot bookmark.
pub(crate) struct ChipBookmark {
    pub(crate) machine: String,
    pub(crate) chip: ChipId,
    pub(crate) snapshot: ChipSnapshot,
}

/// Mutable world runtime and bounded snapshot bookmark state protected by a mutex.
pub(crate) struct WorldServerState {
    pub(crate) world: WorldRuntime,
    pub(crate) isa_cache: WorldIsaCache,
    pub(crate) world_bookmarks: BTreeMap<String, WorldSnapshot>,
    pub(crate) machine_bookmarks: BTreeMap<String, MachineBookmark>,
    pub(crate) cluster_bookmarks: BTreeMap<String, ClusterBookmark>,
    pub(crate) chip_bookmarks: BTreeMap<String, ChipBookmark>,
}

impl WorldServerState {
    pub(crate) fn clear_bookmarks(&mut self) {
        self.world_bookmarks.clear();
        self.machine_bookmarks.clear();
        self.cluster_bookmarks.clear();
        self.chip_bookmarks.clear();
    }
}

struct SharedWorld {
    server_id: u64,
    state: Arc<Mutex<WorldServerState>>,
    canon_root: Option<PathBuf>,
    canon_wasm: Option<PathBuf>,
    asset_cache: AssetCache,
    isa_catalog: Option<IsaCatalog>,
    bearer_token: Option<String>,
    allowed_origins: Vec<String>,
    no_decompile: bool,
    sandbox: SandboxMode,
    local_is_loopback: bool,
    read_timeout: Duration,
    write_timeout: Duration,
    max_connections: usize,
    active_http: AtomicUsize,
    shutdown: Arc<AtomicBool>,
}

struct ConnSlot {
    shared: Arc<SharedWorld>,
}

impl Drop for ConnSlot {
    fn drop(&mut self) {
        self.shared.active_http.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Handle to a running [`WorldServer`] background server.
pub struct WorldServerHandle {
    addr: SocketAddr,
    has_static_ui: bool,
    shutdown: Arc<AtomicBool>,
    accept_thread: Mutex<Option<JoinHandle<()>>>,
    stepper_thread: Mutex<Option<JoinHandle<()>>>,
    workers: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

impl WorldServerHandle {
    /// Return the local socket address the server is bound to (useful with `127.0.0.1:0`).
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Return `true` when static web workbench files are enabled on this server.
    #[must_use]
    pub const fn has_static_ui(&self) -> bool {
        self.has_static_ui
    }

    /// Return `true` while shutdown has not been requested.
    #[must_use]
    pub fn is_running(&self) -> bool {
        !self.shutdown.load(Ordering::Acquire)
    }

    /// Signal graceful shutdown and join the listener, stepper, and active worker threads.
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        if let Ok(mut slot) = self.accept_thread.lock()
            && let Some(handle) = slot.take()
            && let Err(panic_payload) = handle.join()
        {
            tracing::error!("gndli world accept thread panicked: {panic_payload:?}");
        }
        if let Ok(mut slot) = self.stepper_thread.lock()
            && let Some(handle) = slot.take()
            && let Err(panic_payload) = handle.join()
        {
            tracing::error!("gndli world stepper thread panicked: {panic_payload:?}");
        }
        if let Ok(mut list) = self.workers.lock() {
            for handle in list.drain(..) {
                if let Err(panic_payload) = handle.join() {
                    tracing::error!("gndli world worker thread panicked: {panic_payload:?}");
                }
            }
        }
    }
}

impl Drop for WorldServerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Loopback HTTP/1.1 REST API and optional static web workbench server for a [`WorldRuntime`].
pub struct WorldServer;

fn validate_world_server_config(config: &WorldServerConfig) -> Result<(), CliError> {
    if config.sandbox.is_secure() {
        return Err(CliError::runtime(
            "sandbox violation: gndli world serve is forbidden in --secure mode",
        ));
    }
    if let Some(ref tok) = config.bearer_token {
        if tok.trim().is_empty() {
            return Err(CliError::usage("world bearer token must not be empty"));
        }
        if tok
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace() || b == b',')
        {
            return Err(CliError::usage(
                "world bearer token must not contain control characters, whitespace, or commas",
            ));
        }
    }
    for origin in &config.allowed_origins {
        if origin.trim().is_empty() {
            return Err(CliError::usage("--allow-origin must not be empty"));
        }
        if origin.bytes().any(|b| b.is_ascii_control()) {
            return Err(CliError::usage(
                "--allow-origin must not contain ASCII control characters",
            ));
        }
    }
    Ok(())
}

impl WorldServer {
    /// Load `spec_text` (TOML or JSON) and start serving `/api/world/*` on `bind_addr`.
    pub fn start(
        bind_addr: &str,
        spec_text: &str,
        config: WorldServerConfig,
    ) -> Result<WorldServerHandle, CliError> {
        validate_world_server_config(&config)?;
        Self::start_inner(bind_addr, config, |isa_cache| {
            load_world_from_spec_with_cache(spec_text, isa_cache).map_err(CliError::from)
        })
    }

    /// Start serving `/api/world/*` on `bind_addr` for an already-constructed [`WorldRuntime`].
    pub fn start_with_world(
        bind_addr: &str,
        world: WorldRuntime,
        config: WorldServerConfig,
    ) -> Result<WorldServerHandle, CliError> {
        validate_world_server_config(&config)?;
        Self::start_inner(bind_addr, config, |_isa_cache| Ok(world))
    }

    fn start_inner<F>(
        bind_addr: &str,
        config: WorldServerConfig,
        build_world: F,
    ) -> Result<WorldServerHandle, CliError>
    where
        F: FnOnce(&mut WorldIsaCache) -> Result<WorldRuntime, CliError>,
    {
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
                "refusing to bind world server to non-loopback address `{bind_addr}` without --allow-non-loopback"
            )));
        }

        let canon_root = match &config.static_dir {
            Some(dir) => {
                let canon = std::fs::canonicalize(dir).map_err(|err| {
                    CliError::runtime(format!(
                        "failed to resolve --static-dir `{}`: {err}",
                        dir.display()
                    ))
                })?;
                if !canon.is_dir() {
                    return Err(CliError::runtime(format!(
                        "--static-dir `{}` is not a directory",
                        canon.display()
                    )));
                }
                Some(canon)
            }
            None => None,
        };

        let canon_wasm = match &config.wasm_override {
            Some(path) => {
                let canon = std::fs::canonicalize(path).map_err(|err| {
                    CliError::runtime(format!(
                        "failed to resolve --wasm path `{}`: {err}",
                        path.display()
                    ))
                })?;
                if !canon.is_file() {
                    return Err(CliError::runtime(format!(
                        "--wasm path `{}` is not a regular file",
                        canon.display()
                    )));
                }
                Some(canon)
            }
            None => None,
        };

        let isa_catalog = if canon_root.is_some() {
            match &config.sleigh_dir {
                Some(dir) => {
                    match IsaCatalog::open(dir, config.cache_dir.as_deref(), config.sandbox) {
                        Ok(cat) => Some(cat),
                        Err(err) => {
                            tracing::warn!(
                                "gndli world serve: disabling /isa/ catalog for `{}`: {err}",
                                dir.display()
                            );
                            None
                        }
                    }
                }
                None => None,
            }
        } else {
            None
        };

        let mut isa_cache = WorldIsaCache::new(config.sleigh_dir, config.cache_dir);
        let world = build_world(&mut isa_cache)?;
        let listener = TcpListener::bind(resolved.as_slice())?;
        let addr = listener.local_addr()?;
        let local_is_loopback = addr.ip().is_loopback();
        if !config.allow_non_loopback && !local_is_loopback {
            return Err(CliError::usage(format!(
                "refusing non-loopback listener `{addr}` without --allow-non-loopback"
            )));
        }
        listener.set_nonblocking(true)?;

        let has_static_ui = canon_root.is_some();
        let shutdown = Arc::new(AtomicBool::new(false));
        let workers: Arc<Mutex<Vec<JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::new(Mutex::new(WorldServerState {
            world,
            isa_cache,
            world_bookmarks: BTreeMap::new(),
            machine_bookmarks: BTreeMap::new(),
            cluster_bookmarks: BTreeMap::new(),
            chip_bookmarks: BTreeMap::new(),
        }));
        let shared = Arc::new(SharedWorld {
            server_id: NEXT_SERVER_ID.fetch_add(1, Ordering::Relaxed),
            state,
            canon_root,
            canon_wasm,
            asset_cache: AssetCache::default(),
            isa_catalog,
            bearer_token: config.bearer_token,
            allowed_origins: config.allowed_origins,
            no_decompile: config.no_decompile,
            sandbox: config.sandbox,
            local_is_loopback,
            read_timeout: config.read_timeout.max(Duration::from_millis(100)),
            write_timeout: config.write_timeout.max(Duration::from_millis(100)),
            max_connections: config.max_connections.max(1),
            active_http: AtomicUsize::new(0),
            shutdown: Arc::clone(&shutdown),
        });

        let stepper_shared = Arc::clone(&shared);
        let stepper_thread = thread::Builder::new()
            .name("gndli-world-step".to_string())
            .spawn(move || stepper_loop(stepper_shared))?;

        let accept_shared = Arc::clone(&shared);
        let accept_workers = Arc::clone(&workers);
        let accept_thread = match thread::Builder::new()
            .name("gndli-world-accept".to_string())
            .spawn(move || accept_loop(listener, accept_shared, accept_workers))
        {
            Ok(h) => h,
            Err(err) => {
                shutdown.store(true, Ordering::Release);
                if let Err(panic_payload) = stepper_thread.join() {
                    tracing::error!("gndli world stepper panicked during abort: {panic_payload:?}");
                }
                return Err(CliError::Io(err));
            }
        };

        Ok(WorldServerHandle {
            addr,
            has_static_ui,
            shutdown,
            accept_thread: Mutex::new(Some(accept_thread)),
            stepper_thread: Mutex::new(Some(stepper_thread)),
            workers,
        })
    }
}

fn stepper_loop(shared: Arc<SharedWorld>) {
    while !shared.shutdown.load(Ordering::Acquire) {
        let sleep_dur = match WorldReentryGuard::enter(shared.server_id) {
            Ok(_reentry) => match shared.state.lock() {
                Ok(mut state) => {
                    if state.world.is_world_stopped() {
                        IDLE_STEP_SLEEP
                    } else {
                        match state.world.run_quanta(1) {
                            Ok(rep) if matches!(rep.exit, WorldExit::QuantumLimit) => {
                                BUSY_STEP_SLEEP
                            }
                            Ok(_) => IDLE_STEP_SLEEP,
                            Err(err) => {
                                tracing::warn!("gndli world stepper error (stopping world): {err}");
                                state.world.stop_world();
                                IDLE_STEP_SLEEP
                            }
                        }
                    }
                }
                Err(_poisoned) => {
                    tracing::error!("gndli world stepper: state mutex poisoned");
                    IDLE_STEP_SLEEP
                }
            },
            Err(msg) => {
                tracing::error!("gndli world stepper: {msg}");
                IDLE_STEP_SLEEP
            }
        };
        thread::sleep(sleep_dur);
    }
}

fn accept_loop(
    listener: TcpListener,
    shared: Arc<SharedWorld>,
    workers: Arc<Mutex<Vec<JoinHandle<()>>>>,
) {
    let rejectors = Arc::new(AtomicUsize::new(0));
    while !shared.shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                reap_finished(&workers);
                if !try_acquire_counter(&shared.active_http, shared.max_connections) {
                    reject_busy_async(&rejectors, stream);
                    continue;
                }
                let slot = ConnSlot {
                    shared: Arc::clone(&shared),
                };
                match thread::Builder::new()
                    .name("gndli-world-conn".to_string())
                    .spawn(move || handle_connection(stream, slot))
                {
                    Ok(handle) => {
                        if let Ok(mut list) = workers.lock() {
                            list.push(handle);
                        }
                    }
                    Err(err) => {
                        log_unexpected_io("world spawn worker", &err);
                    }
                }
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(15));
            }
            Err(err) => {
                log_unexpected_io("world accept", &err);
                thread::sleep(Duration::from_millis(25));
            }
        }
    }
}

fn reject_busy_async(rejectors: &Arc<AtomicUsize>, mut stream: TcpStream) {
    let prev = rejectors.fetch_add(1, Ordering::AcqRel);
    if prev >= MAX_REJECT_THREADS {
        rejectors.fetch_sub(1, Ordering::AcqRel);
        return;
    }
    let counter = Arc::clone(rejectors);
    let spawned = thread::Builder::new()
        .name("gndli-world-reject".to_string())
        .spawn(move || {
            let _nb = stream.set_nonblocking(false);
            let _wt = stream.set_write_timeout(Some(Duration::from_secs(2)));
            write_api_error(&mut stream, 503, "server busy", None, None);
            counter.fetch_sub(1, Ordering::AcqRel);
        });
    if spawned.is_err() {
        rejectors.fetch_sub(1, Ordering::AcqRel);
    }
}

fn handle_connection(stream: TcpStream, slot: ConnSlot) {
    let shared = Arc::clone(&slot.shared);
    if let Err(err) = stream.set_nonblocking(false) {
        log_unexpected_io("world set_nonblocking", &err);
        return;
    }
    if let Err(err) = stream.set_read_timeout(Some(POLL_SLICE.min(shared.read_timeout))) {
        log_unexpected_io("world set_read_timeout", &err);
        return;
    }
    if let Err(err) = stream.set_write_timeout(Some(shared.write_timeout)) {
        log_unexpected_io("world set_write_timeout", &err);
        return;
    }

    let deadline = Instant::now() + shared.read_timeout;
    let mut reader = BufReader::with_capacity(4096, stream);
    let raw_head = match read_request_head(&mut reader, deadline, &shared.shutdown) {
        Ok(head) => head,
        Err(HeadReadError::TooLarge) => {
            let mut s = reader.into_inner();
            write_api_error(
                &mut s,
                431,
                "request headers exceed 16 KiB limit",
                None,
                None,
            );
            return;
        }
        Err(HeadReadError::Timeout) => {
            let mut s = reader.into_inner();
            write_api_error(&mut s, 408, "request header read timed out", None, None);
            return;
        }
        Err(HeadReadError::BadRequest) => {
            let mut s = reader.into_inner();
            write_api_error(&mut s, 400, "malformed HTTP request", None, None);
            return;
        }
        Err(HeadReadError::Closed) => return,
    };

    let Ok(head_str) = std::str::from_utf8(&raw_head) else {
        let mut s = reader.into_inner();
        write_api_error(&mut s, 400, "invalid UTF-8 in request", None, None);
        return;
    };

    let mut lines = head_str.split("\r\n");
    let Some(req_line) = lines.next() else {
        let mut s = reader.into_inner();
        write_api_error(&mut s, 400, "empty request", None, None);
        return;
    };
    let mut parts = req_line.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        let mut s = reader.into_inner();
        write_api_error(&mut s, 400, "malformed request line", None, None);
        return;
    };
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        let mut s = reader.into_inner();
        write_api_error(&mut s, 505, "unsupported HTTP version", None, None);
        return;
    }

    let Ok(headers) = parse_headers(lines) else {
        let mut s = reader.into_inner();
        write_api_error(&mut s, 400, "malformed header line", None, None);
        return;
    };

    let no_frag = target.split_once('#').map_or(target, |(p, _)| p);
    let (raw_path, raw_query) = match no_frag.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (no_frag, None),
    };
    if !raw_path.starts_with('/') {
        let mut s = reader.into_inner();
        write_api_error(
            &mut s,
            400,
            "request target must start with '/'",
            None,
            None,
        );
        return;
    }
    let decoded = match percent_decode_path(raw_path) {
        Ok(d) => d,
        Err(status) => {
            let mut s = reader.into_inner();
            let msg = if status == 403 {
                "path forbidden"
            } else {
                "invalid percent-encoding or path"
            };
            write_api_error(&mut s, status, msg, None, None);
            return;
        }
    };
    let is_api = decoded == "/api/world" || decoded.starts_with("/api/world/");
    let head_only = method == "HEAD";
    let secure = shared.sandbox.is_secure();

    if (version == "HTTP/1.1" && headers.host_count != 1) || headers.host_count > 1 {
        let mut s = reader.into_inner();
        send_guard_error(
            &mut s,
            is_api,
            head_only,
            secure,
            400,
            "missing or duplicate Host header",
        );
        return;
    }
    if let Some(host_val) = headers.host
        && !is_valid_host_header(host_val, shared.local_is_loopback)
    {
        let mut s = reader.into_inner();
        send_guard_error(
            &mut s,
            is_api,
            head_only,
            secure,
            403,
            "invalid or rejected Host header",
        );
        return;
    }
    if headers.origin_count > 1 {
        let mut s = reader.into_inner();
        send_guard_error(
            &mut s,
            is_api,
            head_only,
            secure,
            400,
            "duplicate Origin header",
        );
        return;
    }
    let valid_origin = match headers.origin {
        Some(origin)
            if is_origin_allowed(origin, shared.local_is_loopback, &shared.allowed_origins) =>
        {
            Some(origin)
        }
        Some(_) => {
            let mut s = reader.into_inner();
            send_guard_error(
                &mut s,
                is_api,
                head_only,
                secure,
                403,
                "Origin header rejected",
            );
            return;
        }
        None => None,
    };

    if is_api {
        let ctx = ApiRequestCtx {
            method,
            path: &decoded,
            raw_query,
            headers: &headers,
            cors_origin: valid_origin,
            deadline,
        };
        handle_api_request(reader, &shared, &ctx);
        return;
    }

    let mut stream = reader.into_inner();
    if method != "GET" && method != "HEAD" {
        write_method_not_allowed(&mut stream, "GET, HEAD", secure);
        return;
    }
    let Some(ref canon_root) = shared.canon_root else {
        write_error_response(
            &mut stream,
            404,
            "Not Found",
            "not found",
            head_only,
            secure,
        );
        return;
    };
    let req_opts = RequestCacheOpts {
        accept_gzip: accepts_gzip(
            (!headers.accept_encoding.is_empty()).then_some(headers.accept_encoding.as_str()),
        ),
        if_none_match: (!headers.if_none_match.is_empty())
            .then_some(headers.if_none_match.as_str()),
        head_only,
        no_decompile: shared.no_decompile,
        secure,
    };
    if decoded == "/gndli-config.json" {
        serve_config_json(
            &mut stream,
            RuntimeConfigOpts {
                no_decompile: shared.no_decompile,
                secure,
                workbench_ws: false,
                isa_enabled: shared.isa_catalog.is_some(),
                kernels_enabled: false,
                world_api: true,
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
    }
    if (shared.isa_catalog.is_none() && decoded == "/isa/index.json")
        || decoded == "/kernels/index.json"
    {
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
        && let Some(ref wasm_path) = shared.canon_wasm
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
    match resolve_static_path(canon_root, &decoded) {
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

struct ApiRequestCtx<'a> {
    method: &'a str,
    path: &'a str,
    raw_query: Option<&'a str>,
    headers: &'a ParsedHeaders<'a>,
    cors_origin: Option<&'a str>,
    deadline: Instant,
}

fn handle_api_request(
    mut reader: BufReader<TcpStream>,
    shared: &SharedWorld,
    ctx: &ApiRequestCtx<'_>,
) {
    let method = ctx.method;
    let path = ctx.path;
    let cors_origin = ctx.cors_origin;
    if method == "OPTIONS" {
        let mut s = reader.into_inner();
        write_no_content(&mut s, cors_origin);
        return;
    }
    if let Some(ref expected) = shared.bearer_token
        && !is_bearer_authorized(ctx.headers, expected)
    {
        let mut s = reader.into_inner();
        write_api_error(
            &mut s,
            401,
            "missing or invalid bearer token",
            cors_origin,
            Some("WWW-Authenticate: Bearer realm=\"gndli-world\""),
        );
        return;
    }
    let query = match parse_query_params(ctx.raw_query) {
        Ok(q) => q,
        Err(msg) => {
            let mut s = reader.into_inner();
            write_api_error(&mut s, 400, &msg, cors_origin, None);
            return;
        }
    };
    let body = if method == "POST" {
        match read_request_body(
            &mut reader,
            ctx.headers,
            body_limit_for(path),
            ctx.deadline,
            &shared.shutdown,
        ) {
            Ok(b) => b,
            Err(BodyReadError::Status(code, msg)) => {
                let mut s = reader.into_inner();
                write_api_error(&mut s, code, msg, cors_origin, None);
                return;
            }
            Err(BodyReadError::Closed) => return,
        }
    } else if method == "GET" {
        Vec::new()
    } else {
        let mut s = reader.into_inner();
        write_api_error(
            &mut s,
            405,
            "method not allowed",
            cors_origin,
            Some("Allow: GET, POST, OPTIONS"),
        );
        return;
    };
    let mut stream = reader.into_inner();
    let _reentry = match WorldReentryGuard::enter(shared.server_id) {
        Ok(guard) => guard,
        Err(msg) => {
            write_api_error(&mut stream, 409, msg, cors_origin, None);
            return;
        }
    };
    let mut guard = match shared.state.lock() {
        Ok(g) => g,
        Err(_poisoned) => {
            write_api_error(
                &mut stream,
                500,
                "world server state mutex poisoned",
                cors_origin,
                None,
            );
            return;
        }
    };
    let result = dispatch_world_api(&mut guard, method, path, &query, &body);
    drop(guard);
    match result {
        Ok(ApiResponse::Json(val)) => write_api_json(&mut stream, 200, &val, cors_origin, None),
        Ok(ApiResponse::Binary(bytes)) => {
            write_api_bytes(
                &mut stream,
                200,
                "application/octet-stream",
                &bytes,
                cors_origin,
                None,
            );
        }
        Ok(ApiResponse::NoContent) => write_no_content(&mut stream, cors_origin),
        Err(ApiError {
            status,
            message,
            allow,
        }) => {
            let extra = allow.map(|a| format!("Allow: {a}"));
            write_api_error(&mut stream, status, &message, cors_origin, extra.as_deref());
        }
    }
}
