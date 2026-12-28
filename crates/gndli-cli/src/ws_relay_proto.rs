// SPDX-License-Identifier: MIT OR Apache-2.0
//! Protocol types, configuration, and constants for [`crate::ws_relay`].

use std::path::PathBuf;
use std::time::Duration;

use gndli_agent::SandboxMode;
use serde::{Deserialize, Serialize};

/// Default loopback bind address for [`crate::ws_relay::CollabRelay`].
pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8765";

/// Default maximum number of concurrent WebSocket clients.
pub const DEFAULT_MAX_CLIENTS: usize = 32;

/// Maximum permitted incoming WebSocket frame or reassembled message size (4 MiB).
pub const MAX_WS_PAYLOAD: usize = 4 * 1024 * 1024;

/// Maximum permitted number of WebSocket frames in a single fragmented message.
pub const MAX_WS_FRAGMENTS: usize = 1_024;

/// Default total byte cap for retained commit history (64 MiB).
pub const DEFAULT_MAX_HISTORY_BYTES: usize = 64 * 1024 * 1024;

/// Default maximum queued outbound frames per connected client.
pub const DEFAULT_MAX_SEND_QUEUE: usize = 256;

/// Default maximum queued outbound bytes per connected client (8 MiB).
pub const DEFAULT_MAX_SEND_QUEUE_BYTES: usize = 8 * 1024 * 1024;

/// Default sustained inbound message rate limit per client (messages per second).
pub const DEFAULT_RATE_LIMIT_PER_SEC: u32 = 250;

/// Default token-bucket burst size per client (messages).
pub const DEFAULT_RATE_LIMIT_BURST: u32 = 500;

/// Default maximum number of retained monotonic collaboration events for `since_seq` catch-up.
pub const DEFAULT_MAX_EVENT_HISTORY: usize = 4_096;

/// RFC 6455 close code: normal closure.
pub const CLOSE_NORMAL: u16 = 1000;
/// RFC 6455 close code: endpoint going away (server shutdown).
pub const CLOSE_GOING_AWAY: u16 = 1001;
/// RFC 6455 close code: protocol error (e.g., unmasked client frame).
pub const CLOSE_PROTOCOL_ERROR: u16 = 1002;
/// RFC 6455 close code: unsupported data (e.g., binary frame on JSON relay).
pub const CLOSE_UNSUPPORTED_DATA: u16 = 1003;
/// RFC 6455 close code: invalid frame payload data (e.g., invalid UTF-8 in text frame).
pub const CLOSE_INVALID_PAYLOAD: u16 = 1007;
/// RFC 6455 close code: policy violation (slow consumer queue overflow or rate-limit abuse).
pub const CLOSE_POLICY_VIOLATION: u16 = 1008;
/// RFC 6455 close code: message too big (exceeds [`MAX_WS_PAYLOAD`]).
pub const CLOSE_MESSAGE_TOO_BIG: u16 = 1009;

/// Configuration for [`crate::ws_relay::CollabRelay`].
#[derive(Clone, Debug)]
pub struct CollabConfig {
    /// Maximum concurrent connected clients (including active handshakes).
    pub max_clients: usize,
    /// Maximum incoming frame or reassembled message payload in bytes.
    pub max_payload: usize,
    /// Idle/stall read timeout per client socket.
    pub read_timeout: Duration,
    /// Write timeout per client socket.
    pub write_timeout: Duration,
    /// Total byte cap on the retained revision history log.
    pub max_history_bytes: usize,
    /// Optional Gondeli `jj-lib` project directory enabling durable `WAL -> TOML -> jj`
    /// persistence, automatic 3-way disjoint shard merge on stale pushes, and parking of true
    /// semantic conflicts on a sibling `jj` bookmark (`ServerMessage::MergeRequired`).
    pub project: Option<PathBuf>,
    /// Allow binding to a non-loopback address (default `false`; always rejected in `--secure`).
    pub allow_non_loopback: bool,
    /// Active sandbox mode; when [`SandboxMode::Secure`], non-loopback binds and `--project` are
    /// rejected and every incoming WebSocket upgrade fails closed with `403 Forbidden`.
    pub sandbox: SandboxMode,
    /// Optional shared bearer token required on upgrade (`Authorization: Bearer <token>` or
    /// `Sec-WebSocket-Protocol: gndli-collab-v1, bearer.<token>`).
    pub bearer_token: Option<String>,
    /// Optional explicit allowlist of HTTP `Origin` values. When empty on a loopback listener,
    /// present `Origin` headers must be loopback (`localhost`, `127.0.0.1`, `[::1]`).
    pub allowed_origins: Vec<String>,
    /// Reject upgrades that omit the HTTP `Origin` header (default `false` for non-browser CLI
    /// clients; browsers always send `Origin`).
    pub require_origin: bool,
    /// Maximum buffered outbound frames per client before closing the slow consumer (`1008`).
    pub max_send_queue: usize,
    /// Maximum buffered outbound payload bytes per client before closing (`1008`).
    pub max_send_queue_bytes: usize,
    /// Sustained inbound client message rate limit (messages per second).
    pub rate_limit_per_sec: u32,
    /// Token-bucket burst allowance for inbound client messages.
    pub rate_limit_burst: u32,
    /// Maximum retained ordered events served for `Sync { since_seq }` reconnect catch-up.
    pub max_event_history: usize,
}

impl Default for CollabConfig {
    fn default() -> Self {
        Self {
            max_clients: DEFAULT_MAX_CLIENTS,
            max_payload: MAX_WS_PAYLOAD,
            read_timeout: Duration::from_secs(30),
            write_timeout: Duration::from_secs(10),
            max_history_bytes: DEFAULT_MAX_HISTORY_BYTES,
            project: None,
            allow_non_loopback: false,
            sandbox: SandboxMode::Standard,
            bearer_token: None,
            allowed_origins: Vec::new(),
            require_origin: false,
            max_send_queue: DEFAULT_MAX_SEND_QUEUE,
            max_send_queue_bytes: DEFAULT_MAX_SEND_QUEUE_BYTES,
            rate_limit_per_sec: DEFAULT_RATE_LIMIT_PER_SEC,
            rate_limit_burst: DEFAULT_RATE_LIMIT_BURST,
            max_event_history: DEFAULT_MAX_EVENT_HISTORY,
        }
    }
}

/// Optional cursor and selection location shared by a connected analyst.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CursorInfo {
    /// Active function address (e.g. `"0x401000"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub func_addr: Option<String>,
    /// Active instruction or data address.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub addr: Option<String>,
    /// Active 1-based line number in a decompiled/IR view.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    /// Optional selection end address.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection_end: Option<String>,
}

/// Connected peer descriptor included in `Welcome` and `Presence` broadcasts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerInfo {
    /// Server-assigned unique client identifier for the active connection.
    pub client_id: u64,
    /// Human-readable client label supplied in `Hello`.
    pub client: String,
    /// Most recent cursor/selection reported by this peer, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor: Option<CursorInfo>,
}

/// A single committed revision stored and broadcast by [`crate::ws_relay::CollabRelay`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitRecord {
    /// Monotonic revision sequence number (`>= 1`).
    pub rev: u64,
    /// Monotonic relay event sequence number assigned at commit time.
    #[serde(default)]
    pub seq: u64,
    /// Client identifier that authored this commit.
    pub client: String,
    /// Hex-encoded serialized WAL operation batch.
    pub ops_hex: String,
    /// Revision digest (client-supplied or deterministic BLAKE3 hex if omitted).
    pub digest: String,
    /// Optional tracked shard path (`targets/<target>/shards/<kind>/<file>.toml`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_path: Option<String>,
    /// Optional TOML shard body (including any auto-merged shard content in `--project` mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_toml: Option<String>,
}

/// Ordered event retained in the relay log for `Sync { since_seq }` reconnect catch-up.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CollabEvent {
    /// A committed revision.
    Commit {
        /// Monotonic event sequence number.
        seq: u64,
        /// Revision sequence number.
        rev: u64,
        /// Author client identifier.
        client: String,
        /// Hex-encoded serialized operation bytes.
        ops_hex: String,
        /// Revision digest.
        digest: String,
        /// Optional tracked shard path.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shard_path: Option<String>,
        /// Optional TOML shard body.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shard_toml: Option<String>,
    },
    /// A peer joined or left the relay.
    Presence {
        /// Monotonic event sequence number.
        seq: u64,
        /// `"join"` or `"leave"`.
        action: String,
        /// Peer that changed state.
        peer: PeerInfo,
        /// Active peer roster after the transition.
        peers: Vec<PeerInfo>,
    },
    /// A peer updated its cursor or selection.
    Cursor {
        /// Monotonic event sequence number.
        seq: u64,
        /// Peer connection ID.
        client_id: u64,
        /// Peer label.
        client: String,
        /// Updated cursor state.
        cursor: CursorInfo,
    },
    /// Live notification broadcast when a push hits a conflict (or parks a `jj` branch).
    ConflictNotice {
        /// Monotonic event sequence number.
        seq: u64,
        /// Author client label whose push conflicted.
        client: String,
        /// Current head revision expected by the relay.
        expected_rev: u64,
        /// Stale/future `base_rev` supplied by the author.
        got_base: u64,
        /// Sibling `jj` bookmark where the conflicting edit was parked (if `--project` mode).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parked_branch: Option<String>,
        /// Hex `jj` commit ID of the parked edit (if `--project` mode).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parked_commit: Option<String>,
        /// Number of conflicting semantic keys detected.
        conflict_count: usize,
        /// Human-readable description.
        message: String,
    },
}

impl CollabEvent {
    /// Return the monotonic sequence number of this event.
    #[must_use]
    pub const fn seq(&self) -> u64 {
        match self {
            Self::Commit { seq, .. }
            | Self::Presence { seq, .. }
            | Self::Cursor { seq, .. }
            | Self::ConflictNotice { seq, .. } => *seq,
        }
    }
}

/// Client-to-server JSON protocol messages.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientMessage {
    /// Introduce a client name and request the current revision head and peer roster.
    Hello {
        /// Human-readable client label.
        client: String,
        /// Opt in to live unsolicited `presence`, `cursor`, and `conflict_notice` broadcasts.
        /// Defaults to `false` to preserve strict wire compatibility with v1 commit-only clients.
        #[serde(default)]
        subscribe_events: bool,
    },
    /// Propose a new revision built directly on `base_rev`.
    Push {
        /// Expected current revision sequence number.
        base_rev: u64,
        /// Hex-encoded serialized operation bytes.
        ops_hex: String,
        /// Optional digest string associated with the commit.
        #[serde(default)]
        digest: String,
        /// Optional tracked shard path (`targets/<target>/shards/<kind>/<file>.toml`) used when
        /// the relay runs with `--project <dir>`.
        #[serde(default)]
        shard_path: Option<String>,
        /// Optional TOML shard body paired with `shard_path`.
        #[serde(default)]
        shard_toml: Option<String>,
    },
    /// Request commits with `rev > since_rev` and optionally retained events with `seq > since_seq`.
    Sync {
        /// Last revision already known to the client (defaults to `0` when omitted).
        #[serde(default)]
        since_rev: u64,
        /// Optional last monotonic event sequence number for reconnect catch-up.
        #[serde(default)]
        since_seq: Option<u64>,
    },
    /// Update this client's cursor/selection and broadcast it to subscribed peers.
    Cursor {
        /// Active function address (optional).
        #[serde(default)]
        func_addr: Option<String>,
        /// Active address (optional).
        #[serde(default)]
        addr: Option<String>,
        /// Active 1-based line number (optional).
        #[serde(default)]
        line: Option<u32>,
        /// Selection end address (optional).
        #[serde(default)]
        selection_end: Option<String>,
    },
    /// Keep-alive application-level heartbeat returning `ServerMessage::HeartbeatAck`.
    Heartbeat,
}

/// Server-to-client JSON protocol messages.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerMessage {
    /// Reply to [`ClientMessage::Hello`] with the current relay head and peer roster.
    Welcome {
        /// Current revision number.
        rev: u64,
        /// Current monotonic event sequence number.
        seq: u64,
        /// Current revision digest.
        digest: String,
        /// Server-assigned connection ID for this client.
        client_id: u64,
        /// Currently connected peers (including this client).
        peers: Vec<PeerInfo>,
    },
    /// Confirmation sent to the author of an accepted [`ClientMessage::Push`].
    Ack {
        /// Newly committed revision number.
        rev: u64,
        /// Monotonic event sequence number.
        seq: u64,
        /// Digest of the newly committed revision.
        digest: String,
    },
    /// Broadcast sent to all other connected peers when a push is committed.
    Commit {
        /// Newly committed revision number.
        rev: u64,
        /// Monotonic event sequence number.
        seq: u64,
        /// Author client identifier.
        client: String,
        /// Hex-encoded serialized operation bytes.
        ops_hex: String,
        /// Digest of the committed revision.
        digest: String,
        /// Optional tracked shard path.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shard_path: Option<String>,
        /// Optional TOML shard body.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shard_toml: Option<String>,
    },
    /// Broadcast to subscribed peers when a peer joins or leaves.
    Presence {
        /// Monotonic event sequence number.
        seq: u64,
        /// `"join"` or `"leave"`.
        action: String,
        /// Peer that changed state.
        peer: PeerInfo,
        /// Active peer roster after the transition.
        peers: Vec<PeerInfo>,
    },
    /// Broadcast to subscribed peers when a peer updates its cursor/selection.
    Cursor {
        /// Monotonic event sequence number.
        seq: u64,
        /// Peer connection ID.
        client_id: u64,
        /// Peer label.
        client: String,
        /// Updated cursor state.
        cursor: CursorInfo,
    },
    /// Live conflict notification broadcast to subscribed peers (including `--project` parked
    /// `jj` bookmarks).
    ConflictNotice {
        /// Monotonic event sequence number.
        seq: u64,
        /// Author client label whose push conflicted.
        client: String,
        /// Current head revision expected by the relay.
        expected_rev: u64,
        /// Stale/future `base_rev` supplied by the author.
        got_base: u64,
        /// Sibling `jj` bookmark where the conflicting edit was parked (if `--project` mode).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parked_branch: Option<String>,
        /// Hex `jj` commit ID of the parked edit (if `--project` mode).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parked_commit: Option<String>,
        /// Number of conflicting semantic keys detected.
        conflict_count: usize,
        /// Human-readable description.
        message: String,
    },
    /// Rejection sent when `push.base_rev != current_rev`.
    Conflict {
        /// Expected current revision number.
        expected_rev: u64,
        /// Stale or future `base_rev` supplied by the client.
        got_base: u64,
    },
    /// Sent in `--project` mode when a stale push collides on the same semantic key with a true
    /// conflict. The live analyst edit is preserved on `parked_branch` instead of discarded.
    MergeRequired {
        /// Expected current revision number.
        expected_rev: u64,
        /// Stale `base_rev` supplied by the client.
        got_base: u64,
        /// Sibling `jj` bookmark where the incoming edit was parked.
        parked_branch: String,
        /// Hex `jj` commit ID of the parked edit.
        parked_commit: String,
        /// Number of unresolved semantic conflicts detected.
        conflict_count: usize,
        /// Human-readable explanation.
        message: String,
    },
    /// Reply to [`ClientMessage::Heartbeat`].
    HeartbeatAck {
        /// Current monotonic event sequence number.
        seq: u64,
        /// Current revision number.
        rev: u64,
        /// Number of active peers.
        peer_count: usize,
    },
    /// Ordered list of commits (and optional catch-up events) returned for [`ClientMessage::Sync`].
    Snapshot {
        /// Commits with `rev > since_rev` in ascending revision order.
        commits: Vec<CommitRecord>,
        /// Retained events with `seq > since_seq` in ascending sequence order (when requested).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        events: Vec<CollabEvent>,
        /// Current relay head sequence number.
        head_seq: u64,
    },
    /// Recoverable JSON-level protocol error.
    Error {
        /// Optional machine-readable error code (e.g. `"rate_limited"`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        code: Option<String>,
        /// Diagnostic description.
        message: String,
    },
}
