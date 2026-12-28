// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room pure-Rust RFC 6455 loopback WebSocket collaboration relay.
//!
//! Features:
//! - Loopback-only binding by default (explicit `allow_non_loopback` opt-in; always forbidden
//!   under `SandboxMode::Secure`).
//! - `--secure` fail-closed (`403 Forbidden` on every upgrade request).
//! - Optional shared bearer token auth (`Authorization: Bearer` or `Sec-WebSocket-Protocol:
//!   gndli-collab-v1, bearer.<token>` using constant-time comparison; `401 Unauthorized` on fail).
//! - Strict `Origin` validation (loopback-only by default, or explicit allowlist; `403 Forbidden`).
//! - Per-client bounded outbound send queue (dedicated writer thread; slow consumers are closed
//!   with `1008` without stalling healthy peers), message size cap (`1009`), and per-client
//!   token-bucket rate limiting.
//! - Presence join/leave/heartbeat, cursor/selection broadcast, live conflict notifications
//!   (including parked `jj` bookmarks in `--project` mode), and monotonic `seq` numbers with
//!   `Sync { since_seq }` reconnect catch-up.

use std::collections::{BTreeMap, VecDeque};
use std::io::{self, BufReader};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::error::CliError;
use crate::ws_frame::{
    FrameError, HandshakePolicy, OP_BIN, OP_CLOSE, OP_CONT, OP_PING, OP_PONG, OP_TEXT,
    log_unexpected_io, perform_handshake, read_frame, write_http_error,
};
pub use crate::ws_frame::{MAX_CONTROL_PAYLOAD, MAX_HTTP_HEADER_BYTES};
use crate::ws_relay_dispatch::{dispatch_payload, enqueue_json_many, send_rate_limited};
pub use crate::ws_relay_proto::{
    CLOSE_GOING_AWAY, CLOSE_INVALID_PAYLOAD, CLOSE_MESSAGE_TOO_BIG, CLOSE_NORMAL,
    CLOSE_POLICY_VIOLATION, CLOSE_PROTOCOL_ERROR, CLOSE_UNSUPPORTED_DATA, ClientMessage,
    CollabConfig, CollabEvent, CommitRecord, CursorInfo, DEFAULT_BIND_ADDR, DEFAULT_MAX_CLIENTS,
    DEFAULT_MAX_EVENT_HISTORY, DEFAULT_MAX_HISTORY_BYTES, DEFAULT_MAX_SEND_QUEUE,
    DEFAULT_MAX_SEND_QUEUE_BYTES, DEFAULT_RATE_LIMIT_BURST, DEFAULT_RATE_LIMIT_PER_SEC,
    MAX_WS_FRAGMENTS, MAX_WS_PAYLOAD, PeerInfo, ServerMessage,
};
use crate::ws_relay_tx::{ClientTx, RateDecision, RateLimiter};

const POLL_SLICE: Duration = Duration::from_millis(50);
const RATE_DISCONNECT_AFTER: u32 = 32;
const MAX_REJECT_THREADS: usize = 16;

pub(crate) struct ConnectedClient {
    pub(crate) id: u64,
    pub(crate) name: String,
    pub(crate) announced: bool,
    pub(crate) subscribe_events: bool,
    pub(crate) cursor: Option<CursorInfo>,
    pub(crate) tx: Arc<ClientTx>,
}

impl ConnectedClient {
    pub(crate) fn peer_info(&self) -> PeerInfo {
        PeerInfo {
            client_id: self.id,
            client: self.name.clone(),
            cursor: self.cursor.clone(),
        }
    }
}

pub(crate) struct RelayState {
    pub(crate) current_rev: u64,
    pub(crate) current_seq: u64,
    pub(crate) current_digest: String,
    pub(crate) commits: VecDeque<CommitRecord>,
    pub(crate) events: VecDeque<CollabEvent>,
    pub(crate) history_bytes: usize,
    next_client_id: u64,
    active_slots: usize,
    pub(crate) clients: BTreeMap<u64, ConnectedClient>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) bridge: Option<crate::ws_relay_jj::RelayProjectBridge>,
}

impl RelayState {
    fn new(
        #[cfg(not(target_arch = "wasm32"))] bridge: Option<crate::ws_relay_jj::RelayProjectBridge>,
    ) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let (current_rev, current_seq, initial_digest, commits, history_bytes) = match &bridge {
            Some(b) => {
                let st = b.restored_state();
                let bytes = st
                    .commits
                    .iter()
                    .map(crate::ws_relay_jj::commit_record_bytes)
                    .fold(0usize, usize::saturating_add);
                (
                    st.current_rev,
                    st.current_seq,
                    st.head_digest,
                    st.commits,
                    bytes,
                )
            }
            None => (
                0,
                0,
                blake3::hash(b"").to_hex().to_string(),
                VecDeque::new(),
                0,
            ),
        };
        #[cfg(target_arch = "wasm32")]
        let (current_rev, current_seq, initial_digest, commits, history_bytes) = (
            0,
            0,
            blake3::hash(b"").to_hex().to_string(),
            VecDeque::new(),
            0,
        );
        Self {
            current_rev,
            current_seq,
            current_digest: initial_digest,
            commits,
            events: VecDeque::new(),
            history_bytes,
            next_client_id: 1,
            active_slots: 0,
            clients: BTreeMap::new(),
            #[cfg(not(target_arch = "wasm32"))]
            bridge,
        }
    }

    pub(crate) fn next_seq(&mut self) -> u64 {
        self.current_seq = self.current_seq.saturating_add(1);
        self.current_seq
    }

    pub(crate) fn push_event(&mut self, ev: CollabEvent, cap: usize) {
        if cap == 0 {
            return;
        }
        while self.events.len() >= cap {
            let _dropped = self.events.pop_front();
        }
        self.events.push_back(ev);
    }

    pub(crate) fn peer_roster(&self) -> Vec<PeerInfo> {
        self.clients
            .values()
            .filter(|c| c.announced)
            .map(ConnectedClient::peer_info)
            .collect()
    }

    pub(crate) fn subscribers_except(&self, exclude_id: u64) -> Vec<Arc<ClientTx>> {
        self.clients
            .values()
            .filter(|c| c.id != exclude_id && c.subscribe_events)
            .map(|c| Arc::clone(&c.tx))
            .collect()
    }

    pub(crate) fn all_peers_except(&self, exclude_id: u64) -> Vec<Arc<ClientTx>> {
        self.clients
            .values()
            .filter(|c| c.id != exclude_id)
            .map(|c| Arc::clone(&c.tx))
            .collect()
    }
}

pub(crate) struct SharedRelay {
    pub(crate) config: CollabConfig,
    local_is_loopback: bool,
    shutdown: Arc<AtomicBool>,
    /// Serializes `rev`/`seq` assignment and non-blocking peer queue enqueues so every peer's
    /// writer thread drains commits and events in strictly ascending order.
    ///
    /// Lock hierarchy (never reversed): `broadcast_lock` -> `state` -> per-client `ClientTx`.
    pub(crate) broadcast_lock: Mutex<()>,
    pub(crate) state: Mutex<RelayState>,
}

/// Handle to a running [`CollabRelay`] instance.
pub struct CollabHandle {
    addr: SocketAddr,
    shared: Arc<SharedRelay>,
    accept_thread: Mutex<Option<JoinHandle<()>>>,
    workers: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

impl CollabHandle {
    /// Return the bound socket address (useful with `127.0.0.1:0`).
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Return `true` while shutdown has not been requested.
    #[must_use]
    pub fn is_running(&self) -> bool {
        !self.shared.shutdown.load(Ordering::Acquire)
    }

    /// Signal graceful shutdown, wake/close active clients, and join all relay threads.
    pub fn shutdown(&self) {
        self.shared.shutdown.store(true, Ordering::Release);

        let txs: Vec<Arc<ClientTx>> = match self.shared.state.lock() {
            Ok(guard) => guard.clients.values().map(|c| Arc::clone(&c.tx)).collect(),
            Err(poisoned) => poisoned
                .into_inner()
                .clients
                .values()
                .map(|c| Arc::clone(&c.tx))
                .collect(),
        };
        for tx in txs {
            tx.close_with(CLOSE_GOING_AWAY, "server shutting down");
            tx.shutdown_socket_both();
        }

        if let Ok(mut slot) = self.accept_thread.lock()
            && let Some(handle) = slot.take()
            && let Err(panic_payload) = handle.join()
        {
            tracing::error!("gndli collab accept thread panicked: {panic_payload:?}");
        }
        if let Ok(mut list) = self.workers.lock() {
            for handle in list.drain(..) {
                if let Err(panic_payload) = handle.join() {
                    tracing::error!("gndli collab worker thread panicked: {panic_payload:?}");
                }
            }
        }
    }
}

impl Drop for CollabHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct ClientGuard {
    shared: Arc<SharedRelay>,
    client_id: Option<u64>,
}

impl Drop for ClientGuard {
    fn drop(&mut self) {
        let broadcast_guard = match self.shared.broadcast_lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let leave_broadcast = {
            let mut guard = match self.shared.state.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.active_slots = guard.active_slots.saturating_sub(1);
            if let Some(id) = self.client_id
                && let Some(removed) = guard.clients.remove(&id)
                && removed.announced
                && !self.shared.shutdown.load(Ordering::Acquire)
            {
                let seq = guard.next_seq();
                let peer = removed.peer_info();
                let peers = guard.peer_roster();
                guard.push_event(
                    CollabEvent::Presence {
                        seq,
                        action: "leave".to_string(),
                        peer: peer.clone(),
                        peers: peers.clone(),
                    },
                    self.shared.config.max_event_history,
                );
                let subs = guard.subscribers_except(id);
                let msg = ServerMessage::Presence {
                    seq,
                    action: "leave".to_string(),
                    peer,
                    peers,
                };
                Some((msg, subs))
            } else {
                None
            }
        };
        if let Some((msg, subs)) = leave_broadcast {
            enqueue_json_many(&subs, &msg);
        }
        drop(broadcast_guard);
    }
}

/// Deterministic revision-ordered RFC 6455 WebSocket collaboration relay.
pub struct CollabRelay;

impl CollabRelay {
    /// Bind to `bind_addr` and start accepting RFC 6455 WebSocket clients.
    pub fn start(bind_addr: &str, config: CollabConfig) -> Result<CollabHandle, CliError> {
        if config.sandbox.is_secure() && config.allow_non_loopback {
            return Err(CliError::runtime(
                "sandbox violation: --allow-non-loopback is forbidden in --secure mode",
            ));
        }
        if let Some(ref tok) = config.bearer_token {
            if tok.trim().is_empty() {
                return Err(CliError::usage("collab bearer token must not be empty"));
            }
            if tok
                .bytes()
                .any(|b| b.is_ascii_control() || b.is_ascii_whitespace() || b == b',')
            {
                return Err(CliError::usage(
                    "collab bearer token must not contain control characters, whitespace, or commas",
                ));
            }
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
                "refusing to bind collab relay to non-loopback address `{bind_addr}` without --allow-non-loopback"
            )));
        }

        let normalized = CollabConfig {
            max_clients: config.max_clients.max(1),
            max_payload: config.max_payload.clamp(1, MAX_WS_PAYLOAD),
            read_timeout: config.read_timeout.max(Duration::from_millis(100)),
            write_timeout: config.write_timeout.max(Duration::from_millis(100)),
            max_history_bytes: config.max_history_bytes.max(1024),
            project: config.project,
            allow_non_loopback: config.allow_non_loopback,
            sandbox: config.sandbox,
            bearer_token: config.bearer_token,
            allowed_origins: config.allowed_origins,
            require_origin: config.require_origin,
            max_send_queue: config.max_send_queue.max(1),
            max_send_queue_bytes: config.max_send_queue_bytes.max(1024),
            rate_limit_per_sec: config.rate_limit_per_sec.clamp(1, 100_000),
            rate_limit_burst: config.rate_limit_burst.max(1),
            max_event_history: config.max_event_history,
        };

        #[cfg(not(target_arch = "wasm32"))]
        let bridge = match &normalized.project {
            Some(dir) => {
                if normalized.sandbox.is_secure() {
                    return Err(CliError::runtime(
                        "sandbox violation: collab --project is forbidden in --secure mode",
                    ));
                }
                Some(crate::ws_relay_jj::RelayProjectBridge::open_or_init(
                    dir,
                    normalized.max_history_bytes,
                )?)
            }
            None => None,
        };
        #[cfg(target_arch = "wasm32")]
        if normalized.project.is_some() {
            return Err(CliError::runtime(
                "collab --project requires a non-wasm32 host target",
            ));
        }

        let listener = TcpListener::bind(resolved.as_slice())?;
        let addr = listener.local_addr()?;
        let local_is_loopback = addr.ip().is_loopback();
        if !normalized.allow_non_loopback && !local_is_loopback {
            return Err(CliError::usage(format!(
                "refusing non-loopback listener `{addr}` without --allow-non-loopback"
            )));
        }
        listener.set_nonblocking(true)?;

        let shared = Arc::new(SharedRelay {
            config: normalized,
            local_is_loopback,
            shutdown: Arc::new(AtomicBool::new(false)),
            broadcast_lock: Mutex::new(()),
            state: Mutex::new(RelayState::new(
                #[cfg(not(target_arch = "wasm32"))]
                bridge,
            )),
        });
        let workers: Arc<Mutex<Vec<JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));

        let accept_shared = Arc::clone(&shared);
        let accept_workers = Arc::clone(&workers);
        let accept_thread = thread::Builder::new()
            .name("gndli-ws-accept".to_string())
            .spawn(move || accept_loop(listener, accept_shared, accept_workers))?;

        Ok(CollabHandle {
            addr,
            shared,
            accept_thread: Mutex::new(Some(accept_thread)),
            workers,
        })
    }
}

fn accept_loop(
    listener: TcpListener,
    shared: Arc<SharedRelay>,
    workers: Arc<Mutex<Vec<JoinHandle<()>>>>,
) {
    let rejectors = Arc::new(AtomicUsize::new(0));
    while !shared.shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, peer)) => {
                reap_finished(&workers);
                if shared.config.sandbox.is_secure() {
                    reject_async(
                        &rejectors,
                        stream,
                        403,
                        "Forbidden",
                        "sandbox violation: collab WebSocket upgrades are forbidden in --secure mode",
                    );
                    continue;
                }
                if !shared.config.allow_non_loopback && !peer.ip().is_loopback() {
                    reject_async(
                        &rejectors,
                        stream,
                        403,
                        "Forbidden",
                        "non-loopback peer rejected",
                    );
                    continue;
                }
                let acquired = {
                    let mut st = match shared.state.lock() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    if st.active_slots < shared.config.max_clients {
                        st.active_slots += 1;
                        true
                    } else {
                        false
                    }
                };
                if !acquired {
                    reject_async(
                        &rejectors,
                        stream,
                        503,
                        "Service Unavailable",
                        "max clients reached",
                    );
                    continue;
                }

                let guard = ClientGuard {
                    shared: Arc::clone(&shared),
                    client_id: None,
                };
                match thread::Builder::new()
                    .name("gndli-ws-client".to_string())
                    .spawn(move || handle_client(stream, guard))
                {
                    Ok(handle) => {
                        if let Ok(mut list) = workers.lock() {
                            list.push(handle);
                        }
                    }
                    Err(err) => {
                        log_unexpected_io("ws spawn worker", &err);
                    }
                }
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(15));
            }
            Err(err) => {
                log_unexpected_io("ws accept", &err);
                thread::sleep(Duration::from_millis(25));
            }
        }
    }
}

fn reject_async(
    rejectors: &Arc<AtomicUsize>,
    mut stream: TcpStream,
    status: u16,
    reason: &'static str,
    msg: &'static str,
) {
    let prev = rejectors.fetch_add(1, Ordering::AcqRel);
    if prev >= MAX_REJECT_THREADS {
        rejectors.fetch_sub(1, Ordering::AcqRel);
        return;
    }
    let counter = Arc::clone(rejectors);
    let spawned = thread::Builder::new()
        .name("gndli-ws-reject".to_string())
        .spawn(move || {
            prepare_reject_stream(&stream);
            write_http_error(&mut stream, status, reason, msg, None);
            counter.fetch_sub(1, Ordering::AcqRel);
        });
    if spawned.is_err() {
        rejectors.fetch_sub(1, Ordering::AcqRel);
    }
}

fn prepare_reject_stream(stream: &TcpStream) {
    if let Err(err) = stream.set_nonblocking(false) {
        log_unexpected_io("ws reject set_nonblocking", &err);
    }
    if let Err(err) = stream.set_write_timeout(Some(Duration::from_secs(2))) {
        log_unexpected_io("ws reject set_write_timeout", &err);
    }
}

fn reap_finished(workers: &Mutex<Vec<JoinHandle<()>>>) {
    if let Ok(mut list) = workers.lock() {
        let mut i = 0;
        while i < list.len() {
            if list[i].is_finished() {
                let handle = list.swap_remove(i);
                if let Err(panic_payload) = handle.join() {
                    tracing::error!("gndli collab worker panicked: {panic_payload:?}");
                }
            } else {
                i += 1;
            }
        }
    }
}

fn handle_client(stream: TcpStream, mut guard: ClientGuard) {
    let shared = Arc::clone(&guard.shared);
    if let Err(err) = stream.set_nonblocking(false) {
        log_unexpected_io("ws set_nonblocking", &err);
        return;
    }
    let poll = POLL_SLICE.min(shared.config.read_timeout);
    if let Err(err) = stream.set_read_timeout(Some(poll)) {
        log_unexpected_io("ws set_read_timeout", &err);
        return;
    }
    if let Err(err) = stream.set_write_timeout(Some(shared.config.write_timeout)) {
        log_unexpected_io("ws set_write_timeout", &err);
        return;
    }

    let write_clone = match stream.try_clone() {
        Ok(cloned) => cloned,
        Err(err) => {
            log_unexpected_io("ws clone socket", &err);
            return;
        }
    };
    let writer = Arc::new(Mutex::new(write_clone));
    let mut reader = BufReader::with_capacity(4096, stream);

    let policy = HandshakePolicy {
        require_loopback_origin: shared.local_is_loopback,
        allowed_origins: &shared.config.allowed_origins,
        require_origin: shared.config.require_origin,
        bearer_token: shared.config.bearer_token.as_deref(),
    };
    let handshake_timeout = shared.config.read_timeout.min(Duration::from_secs(10));
    if !perform_handshake(
        &mut reader,
        &writer,
        handshake_timeout,
        &shared.shutdown,
        &policy,
    ) {
        return;
    }

    let ctrl_clone = match writer.lock() {
        Ok(s) => match s.try_clone() {
            Ok(c) => Some(c),
            Err(err) => {
                log_unexpected_io("ws clone ctrl socket", &err);
                None
            }
        },
        Err(_p) => None,
    };
    let tx = Arc::new(ClientTx::new(
        Arc::clone(&writer),
        ctrl_clone,
        shared.config.max_send_queue,
        shared.config.max_send_queue_bytes,
    ));
    let pump_tx = Arc::clone(&tx);
    let pump_shutdown = Arc::clone(&shared.shutdown);
    let pump = match thread::Builder::new()
        .name("gndli-ws-tx".to_string())
        .spawn(move || pump_tx.pump(&pump_shutdown))
    {
        Ok(h) => h,
        Err(err) => {
            log_unexpected_io("ws spawn tx pump", &err);
            return;
        }
    };

    let client_id = {
        let mut st = match shared.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let id = st.next_client_id;
        st.next_client_id = st.next_client_id.wrapping_add(1);
        let _prev = st.clients.insert(
            id,
            ConnectedClient {
                id,
                name: format!("client-{id}"),
                announced: false,
                subscribe_events: false,
                cursor: None,
                tx: Arc::clone(&tx),
            },
        );
        id
    };
    guard.client_id = Some(client_id);

    let mut client_name = format!("client-{client_id}");
    let mut frag_opcode: Option<u8> = None;
    let mut frag_buf: Vec<u8> = Vec::new();
    let mut frag_count: usize = 0;
    let mut frag_throttled = false;
    let max_payload = shared.config.max_payload;
    let mut limiter = RateLimiter::new(
        shared.config.rate_limit_per_sec,
        shared.config.rate_limit_burst,
    );

    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            tx.close_with(CLOSE_GOING_AWAY, "server shutting down");
            break;
        }
        let frame_budget = if frag_opcode.is_some() {
            max_payload.saturating_sub(frag_buf.len())
        } else {
            max_payload
        };
        let frame = match read_frame(
            &mut reader,
            frame_budget,
            shared.config.read_timeout,
            &shared.shutdown,
        ) {
            Ok(frame) => frame,
            Err(FrameError::Closed) => break,
            Err(FrameError::Shutdown) => {
                tx.close_with(CLOSE_GOING_AWAY, "server shutting down");
                break;
            }
            Err(FrameError::Timeout) => {
                tx.close_with(CLOSE_GOING_AWAY, "read timeout");
                break;
            }
            Err(FrameError::Unmasked) => {
                tx.close_with(CLOSE_PROTOCOL_ERROR, "client frame must be masked");
                break;
            }
            Err(FrameError::Protocol(reason)) => {
                tx.close_with(CLOSE_PROTOCOL_ERROR, reason);
                break;
            }
            Err(FrameError::TooBig) => {
                tx.close_with(CLOSE_MESSAGE_TOO_BIG, "frame exceeds payload limit");
                break;
            }
        };

        // Charge every non-close inbound frame (including `OP_PING`, `OP_PONG`, non-final
        // data frames, and 0-byte `OP_CONT`) once before dispatch so control/fragment floods
        // cannot bypass the rate limiter.
        if frame.opcode == OP_CLOSE {
            let code = if frame.payload.len() == 1 {
                CLOSE_PROTOCOL_ERROR
            } else {
                CLOSE_NORMAL
            };
            tx.close_with(code, "");
            break;
        }
        let throttled = match limiter.check(RATE_DISCONNECT_AFTER) {
            RateDecision::Allow => false,
            RateDecision::Throttle => true,
            RateDecision::Disconnect => {
                tx.close_with(CLOSE_POLICY_VIOLATION, "sustained rate limit violation");
                break;
            }
        };

        match frame.opcode {
            OP_PING => {
                if !throttled && !tx.enqueue(OP_PONG, Arc::from(frame.payload)) {
                    break;
                }
            }
            OP_PONG => {}
            OP_TEXT | OP_BIN => {
                if frag_opcode.is_some() {
                    tx.close_with(CLOSE_PROTOCOL_ERROR, "interleaved data frame");
                    break;
                }
                if frame.fin {
                    if throttled {
                        if !send_rate_limited(&tx) {
                            break;
                        }
                    } else if !dispatch_payload(
                        &shared,
                        client_id,
                        &mut client_name,
                        &tx,
                        frame.opcode,
                        frame.payload,
                    ) {
                        break;
                    }
                } else {
                    frag_opcode = Some(frame.opcode);
                    frag_count = 1;
                    frag_throttled = throttled;
                    if throttled {
                        frag_buf.clear();
                    } else {
                        frag_buf = frame.payload;
                    }
                }
            }
            OP_CONT => {
                if frag_opcode.is_none() {
                    tx.close_with(CLOSE_PROTOCOL_ERROR, "unexpected continuation");
                    break;
                }
                frag_count = frag_count.saturating_add(1);
                if frag_count > MAX_WS_FRAGMENTS {
                    tx.close_with(
                        CLOSE_POLICY_VIOLATION,
                        "fragmented message exceeds fragment limit",
                    );
                    break;
                }
                if frag_buf.len().saturating_add(frame.payload.len()) > max_payload {
                    tx.close_with(
                        CLOSE_MESSAGE_TOO_BIG,
                        "fragmented message exceeds payload limit",
                    );
                    break;
                }
                if throttled {
                    frag_throttled = true;
                    frag_buf.clear();
                } else if !frag_throttled {
                    frag_buf.extend_from_slice(&frame.payload);
                }
                if frame.fin
                    && let Some(op) = frag_opcode.take()
                {
                    let assembled = std::mem::take(&mut frag_buf);
                    let was_throttled = frag_throttled;
                    frag_count = 0;
                    frag_throttled = false;
                    if was_throttled {
                        if !send_rate_limited(&tx) {
                            break;
                        }
                    } else if !dispatch_payload(
                        &shared,
                        client_id,
                        &mut client_name,
                        &tx,
                        op,
                        assembled,
                    ) {
                        break;
                    }
                }
            }
            _ => {
                tx.close_with(CLOSE_PROTOCOL_ERROR, "unknown opcode");
                break;
            }
        }
    }

    drop(guard);
    tx.mark_closed();
    if let Err(payload) = pump.join() {
        tracing::error!("gndli collab tx pump panicked: {payload:?}");
    }
}
