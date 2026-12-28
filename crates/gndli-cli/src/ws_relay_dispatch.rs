// SPDX-License-Identifier: MIT OR Apache-2.0
//! Message dispatch, push/conflict handling, and JSON broadcast helpers for [`crate::ws_relay`].

use std::sync::Arc;

use crate::ws_frame::OP_TEXT;
use crate::ws_relay::{ConnectedClient, RelayState, SharedRelay};
use crate::ws_relay_proto::{
    CLOSE_INVALID_PAYLOAD, CLOSE_UNSUPPORTED_DATA, ClientMessage, CollabEvent, CommitRecord,
    CursorInfo, PeerInfo, ServerMessage,
};
use crate::ws_relay_tx::ClientTx;

const MAX_CURSOR_FIELD_LEN: usize = 64;

pub(crate) fn send_rate_limited(tx: &Arc<ClientTx>) -> bool {
    enqueue_json(
        tx,
        &ServerMessage::Error {
            code: Some("rate_limited".to_string()),
            message: "client message rate limit exceeded".to_string(),
        },
    )
}

pub(crate) fn dispatch_payload(
    shared: &SharedRelay,
    client_id: u64,
    client_name: &mut String,
    tx: &Arc<ClientTx>,
    opcode: u8,
    payload: Vec<u8>,
) -> bool {
    if opcode != OP_TEXT {
        tx.close_with(
            CLOSE_UNSUPPORTED_DATA,
            "binary frames are not supported on the JSON relay",
        );
        return false;
    }
    let Ok(text) = String::from_utf8(payload) else {
        tx.close_with(CLOSE_INVALID_PAYLOAD, "invalid UTF-8 in text frame");
        return false;
    };
    dispatch_text(shared, client_id, client_name, tx, &text)
}

fn dispatch_text(
    shared: &SharedRelay,
    client_id: u64,
    client_name: &mut String,
    tx: &Arc<ClientTx>,
    text: &str,
) -> bool {
    let msg: ClientMessage = match serde_json::from_str(text) {
        Ok(m) => m,
        Err(err) => {
            return enqueue_json(
                tx,
                &ServerMessage::Error {
                    code: Some("invalid_json".to_string()),
                    message: format!("invalid JSON message: {err}"),
                },
            );
        }
    };

    match msg {
        ClientMessage::Hello {
            client,
            subscribe_events,
        } => handle_hello(
            shared,
            client_id,
            client_name,
            tx,
            &client,
            subscribe_events,
        ),
        ClientMessage::Push {
            base_rev,
            ops_hex,
            digest,
            shard_path,
            shard_toml,
        } => handle_push(
            shared,
            tx,
            PushInput {
                client_id,
                client_name,
                base_rev,
                ops_hex,
                digest,
                shard_path,
                shard_toml,
            },
        ),
        ClientMessage::Sync {
            since_rev,
            since_seq,
        } => {
            let (commits, events, head_seq) = {
                let st = match shared.state.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                let commits = st
                    .commits
                    .iter()
                    .filter(|c| c.rev > since_rev)
                    .cloned()
                    .collect();
                let events = match since_seq {
                    Some(seq_floor) => st
                        .events
                        .iter()
                        .filter(|e| e.seq() > seq_floor)
                        .cloned()
                        .collect(),
                    None => Vec::new(),
                };
                (commits, events, st.current_seq)
            };
            enqueue_json(
                tx,
                &ServerMessage::Snapshot {
                    commits,
                    events,
                    head_seq,
                },
            )
        }
        ClientMessage::Cursor {
            func_addr,
            addr,
            line,
            selection_end,
        } => handle_cursor(
            shared,
            client_id,
            client_name,
            CursorInfo {
                func_addr: sanitize_opt_cursor(func_addr),
                addr: sanitize_opt_cursor(addr),
                line,
                selection_end: sanitize_opt_cursor(selection_end),
            },
        ),
        ClientMessage::Heartbeat => {
            let (seq, rev, peer_count) = {
                let st = match shared.state.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                let count = st.clients.values().filter(|c| c.announced).count();
                (st.current_seq, st.current_rev, count)
            };
            enqueue_json(
                tx,
                &ServerMessage::HeartbeatAck {
                    seq,
                    rev,
                    peer_count,
                },
            )
        }
    }
}

fn sanitize_opt_cursor(raw: Option<String>) -> Option<String> {
    raw.and_then(|s| {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.chars().take(MAX_CURSOR_FIELD_LEN).collect())
        }
    })
}

fn handle_hello(
    shared: &SharedRelay,
    client_id: u64,
    client_name: &mut String,
    tx: &Arc<ClientTx>,
    raw_name: &str,
    subscribe_events: bool,
) -> bool {
    let trimmed = raw_name.trim();
    if trimmed.is_empty() {
        return enqueue_json(
            tx,
            &ServerMessage::Error {
                code: Some("invalid_client".to_string()),
                message: "client name must not be empty".to_string(),
            },
        );
    }
    let capped: String = trimmed.chars().take(128).collect();
    client_name.clone_from(&capped);

    let broadcast_guard = match shared.broadcast_lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let (welcome, join_broadcast) = {
        let mut st = match shared.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let was_announced = st.clients.get(&client_id).is_some_and(|c| c.announced);
        if let Some(entry) = st.clients.get_mut(&client_id) {
            entry.name.clone_from(&capped);
            entry.announced = true;
            if subscribe_events {
                entry.subscribe_events = true;
            }
        }
        let peers = st.peer_roster();
        let peer = st.clients.get(&client_id).map_or_else(
            || PeerInfo {
                client_id,
                client: capped.clone(),
                cursor: None,
            },
            ConnectedClient::peer_info,
        );
        let join = if !was_announced {
            let seq = st.next_seq();
            st.push_event(
                CollabEvent::Presence {
                    seq,
                    action: "join".to_string(),
                    peer: peer.clone(),
                    peers: peers.clone(),
                },
                shared.config.max_event_history,
            );
            let subs = st.subscribers_except(client_id);
            Some((
                ServerMessage::Presence {
                    seq,
                    action: "join".to_string(),
                    peer,
                    peers: peers.clone(),
                },
                subs,
            ))
        } else {
            None
        };
        let welcome = ServerMessage::Welcome {
            rev: st.current_rev,
            seq: st.current_seq,
            digest: st.current_digest.clone(),
            client_id,
            peers,
        };
        (welcome, join)
    };
    let ok = enqueue_json(tx, &welcome);
    if let Some((msg, subs)) = join_broadcast {
        enqueue_json_many(&subs, &msg);
    }
    drop(broadcast_guard);
    ok
}

fn handle_cursor(
    shared: &SharedRelay,
    client_id: u64,
    client_name: &str,
    cursor: CursorInfo,
) -> bool {
    let broadcast_guard = match shared.broadcast_lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let (msg, subs) = {
        let mut st = match shared.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(entry) = st.clients.get_mut(&client_id) {
            entry.cursor = Some(cursor.clone());
        }
        let seq = st.next_seq();
        st.push_event(
            CollabEvent::Cursor {
                seq,
                client_id,
                client: client_name.to_owned(),
                cursor: cursor.clone(),
            },
            shared.config.max_event_history,
        );
        let subs = st.subscribers_except(client_id);
        (
            ServerMessage::Cursor {
                seq,
                client_id,
                client: client_name.to_owned(),
                cursor,
            },
            subs,
        )
    };
    enqueue_json_many(&subs, &msg);
    drop(broadcast_guard);
    true
}

struct PushInput<'a> {
    client_id: u64,
    client_name: &'a str,
    base_rev: u64,
    ops_hex: String,
    digest: String,
    shard_path: Option<String>,
    shard_toml: Option<String>,
}

enum PushOutcome {
    Committed {
        record: CommitRecord,
        peers: Vec<Arc<ClientTx>>,
    },
    Conflict {
        expected_rev: u64,
        notice: ServerMessage,
        subs: Vec<Arc<ClientTx>>,
    },
    #[cfg(not(target_arch = "wasm32"))]
    MergeRequired {
        expected_rev: u64,
        parked_branch: String,
        parked_commit: String,
        conflict_count: usize,
        message: String,
        notice: ServerMessage,
        subs: Vec<Arc<ClientTx>>,
    },
    Rejected(String),
}

fn handle_push(shared: &SharedRelay, tx: &Arc<ClientTx>, inp: PushInput<'_>) -> bool {
    if !is_valid_hex(&inp.ops_hex) {
        return enqueue_json(
            tx,
            &ServerMessage::Error {
                code: Some("invalid_hex".to_string()),
                message: "ops_hex must be even-length ASCII hexadecimal".to_string(),
            },
        );
    }
    let base_rev = inp.base_rev;
    let broadcast_guard = match shared.broadcast_lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let outcome = apply_push(shared, inp);
    let ok = match outcome {
        PushOutcome::Conflict {
            expected_rev,
            notice,
            subs,
        } => {
            let sent = enqueue_json(
                tx,
                &ServerMessage::Conflict {
                    expected_rev,
                    got_base: base_rev,
                },
            );
            enqueue_json_many(&subs, &notice);
            sent
        }
        #[cfg(not(target_arch = "wasm32"))]
        PushOutcome::MergeRequired {
            expected_rev,
            parked_branch,
            parked_commit,
            conflict_count,
            message,
            notice,
            subs,
        } => {
            let sent = enqueue_json(
                tx,
                &ServerMessage::MergeRequired {
                    expected_rev,
                    got_base: base_rev,
                    parked_branch,
                    parked_commit,
                    conflict_count,
                    message,
                },
            );
            enqueue_json_many(&subs, &notice);
            sent
        }
        PushOutcome::Rejected(message) => enqueue_json(
            tx,
            &ServerMessage::Error {
                code: Some("push_rejected".to_string()),
                message,
            },
        ),
        PushOutcome::Committed { record, peers } => {
            let ack_ok = enqueue_json(
                tx,
                &ServerMessage::Ack {
                    rev: record.rev,
                    seq: record.seq,
                    digest: record.digest.clone(),
                },
            );
            let broadcast = ServerMessage::Commit {
                rev: record.rev,
                seq: record.seq,
                client: record.client,
                ops_hex: record.ops_hex,
                digest: record.digest,
                shard_path: record.shard_path,
                shard_toml: record.shard_toml,
            };
            enqueue_json_many(&peers, &broadcast);
            ack_ok
        }
    };
    drop(broadcast_guard);
    ok
}

struct ConflictNoticeInput<'a> {
    client_id: u64,
    client_name: &'a str,
    expected_rev: u64,
    got_base: u64,
    parked_branch: Option<String>,
    parked_commit: Option<String>,
    conflict_count: usize,
    message: String,
}

fn record_conflict_notice(
    st: &mut RelayState,
    cap: usize,
    info: ConflictNoticeInput<'_>,
) -> (ServerMessage, Vec<Arc<ClientTx>>) {
    let seq = st.next_seq();
    st.push_event(
        CollabEvent::ConflictNotice {
            seq,
            client: info.client_name.to_owned(),
            expected_rev: info.expected_rev,
            got_base: info.got_base,
            parked_branch: info.parked_branch.clone(),
            parked_commit: info.parked_commit.clone(),
            conflict_count: info.conflict_count,
            message: info.message.clone(),
        },
        cap,
    );
    let subs = st.subscribers_except(info.client_id);
    (
        ServerMessage::ConflictNotice {
            seq,
            client: info.client_name.to_owned(),
            expected_rev: info.expected_rev,
            got_base: info.got_base,
            parked_branch: info.parked_branch,
            parked_commit: info.parked_commit,
            conflict_count: info.conflict_count,
            message: info.message,
        },
        subs,
    )
}

fn apply_push(shared: &SharedRelay, inp: PushInput<'_>) -> PushOutcome {
    let mut st = match shared.state.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let Some(new_rev) = st.current_rev.checked_add(1) else {
        return PushOutcome::Rejected("revision sequence overflow".to_string());
    };
    let cur_rev = st.current_rev;
    if inp.base_rev > cur_rev {
        let (notice, subs) = record_conflict_notice(
            &mut st,
            shared.config.max_event_history,
            ConflictNoticeInput {
                client_id: inp.client_id,
                client_name: inp.client_name,
                expected_rev: cur_rev,
                got_base: inp.base_rev,
                parked_branch: None,
                parked_commit: None,
                conflict_count: 1,
                message: format!("push base_rev {} ahead of head {}", inp.base_rev, cur_rev),
            },
        );
        return PushOutcome::Conflict {
            expected_rev: cur_rev,
            notice,
            subs,
        };
    }

    #[cfg(not(target_arch = "wasm32"))]
    let has_bridge = st.bridge.is_some();
    #[cfg(target_arch = "wasm32")]
    let has_bridge = false;

    if !has_bridge && inp.base_rev != cur_rev {
        let (notice, subs) = record_conflict_notice(
            &mut st,
            shared.config.max_event_history,
            ConflictNoticeInput {
                client_id: inp.client_id,
                client_name: inp.client_name,
                expected_rev: cur_rev,
                got_base: inp.base_rev,
                parked_branch: None,
                parked_commit: None,
                conflict_count: 1,
                message: format!("stale push base_rev {} (head {})", inp.base_rev, cur_rev),
            },
        );
        return PushOutcome::Conflict {
            expected_rev: cur_rev,
            notice,
            subs,
        };
    }

    let mut final_digest = if inp.digest.is_empty() {
        compute_commit_digest(new_rev, inp.client_name, &inp.ops_hex)
    } else {
        inp.digest
    };

    let projected_digest_len = if has_bridge { 64 } else { final_digest.len() };
    let projected_bytes = inp
        .client_name
        .len()
        .saturating_add(inp.ops_hex.len())
        .saturating_add(projected_digest_len)
        .saturating_add(inp.shard_path.as_ref().map_or(0, String::len))
        .saturating_add(inp.shard_toml.as_ref().map_or(0, String::len))
        .saturating_add(std::mem::size_of::<CommitRecord>());
    if projected_bytes > shared.config.max_history_bytes {
        return PushOutcome::Rejected("relay commit exceeds max_history_bytes".to_string());
    }

    let next_seq = st.current_seq.saturating_add(1);
    let mut out_shard_path = inp.shard_path;
    let mut out_shard_toml = inp.shard_toml;

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(ref mut bridge) = st.bridge {
        let req = crate::ws_relay_jj::BridgePush {
            base_rev: inp.base_rev,
            new_rev,
            seq: next_seq,
            client: inp.client_name,
            ops_hex: &inp.ops_hex,
            shard_path: out_shard_path.as_deref(),
            shard_toml: out_shard_toml.as_deref(),
        };
        if inp.base_rev == cur_rev {
            match bridge.apply_fresh_push(&req) {
                Ok(cid) => final_digest = cid,
                Err(err) => return PushOutcome::Rejected(err.to_string()),
            }
        } else {
            match bridge.apply_stale_push(&req) {
                Ok(crate::ws_relay_jj::BridgeOutcome::Committed {
                    commit_id,
                    shard_path,
                    shard_toml,
                }) => {
                    final_digest = commit_id;
                    out_shard_path = shard_path;
                    out_shard_toml = shard_toml;
                }
                Ok(crate::ws_relay_jj::BridgeOutcome::Parked {
                    branch,
                    commit_id,
                    conflict_count,
                    message,
                }) => {
                    let (notice, subs) = record_conflict_notice(
                        &mut st,
                        shared.config.max_event_history,
                        ConflictNoticeInput {
                            client_id: inp.client_id,
                            client_name: inp.client_name,
                            expected_rev: cur_rev,
                            got_base: inp.base_rev,
                            parked_branch: Some(branch.clone()),
                            parked_commit: Some(commit_id.clone()),
                            conflict_count,
                            message: message.clone(),
                        },
                    );
                    return PushOutcome::MergeRequired {
                        expected_rev: cur_rev,
                        parked_branch: branch,
                        parked_commit: commit_id,
                        conflict_count,
                        message,
                        notice,
                        subs,
                    };
                }
                Err(err) => return PushOutcome::Rejected(err.to_string()),
            }
        }
    }

    let seq = st.next_seq();
    let record = CommitRecord {
        rev: new_rev,
        seq,
        client: inp.client_name.to_owned(),
        ops_hex: inp.ops_hex,
        digest: final_digest,
        shard_path: out_shard_path,
        shard_toml: out_shard_toml,
    };
    let entry_bytes = record_byte_size(&record);
    while !st.commits.is_empty()
        && st.history_bytes.saturating_add(entry_bytes) > shared.config.max_history_bytes
    {
        if let Some(evicted) = st.commits.pop_front() {
            st.history_bytes = st.history_bytes.saturating_sub(record_byte_size(&evicted));
        }
    }
    st.current_rev = new_rev;
    st.current_digest.clone_from(&record.digest);
    st.history_bytes = st.history_bytes.saturating_add(entry_bytes);
    st.commits.push_back(record.clone());
    st.push_event(
        CollabEvent::Commit {
            seq,
            rev: record.rev,
            client: record.client.clone(),
            ops_hex: record.ops_hex.clone(),
            digest: record.digest.clone(),
            shard_path: record.shard_path.clone(),
            shard_toml: record.shard_toml.clone(),
        },
        shared.config.max_event_history,
    );
    let peers = st.all_peers_except(inp.client_id);
    PushOutcome::Committed { record, peers }
}

fn record_byte_size(rec: &CommitRecord) -> usize {
    rec.client
        .len()
        .saturating_add(rec.ops_hex.len())
        .saturating_add(rec.digest.len())
        .saturating_add(rec.shard_path.as_ref().map_or(0, String::len))
        .saturating_add(rec.shard_toml.as_ref().map_or(0, String::len))
        .saturating_add(std::mem::size_of::<CommitRecord>())
}

fn compute_commit_digest(rev: u64, client: &str, ops_hex: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&rev.to_le_bytes());
    hasher.update(b":");
    hasher.update(client.as_bytes());
    hasher.update(b":");
    hasher.update(ops_hex.as_bytes());
    hasher.finalize().to_hex().to_string()
}

fn is_valid_hex(s: &str) -> bool {
    s.len().is_multiple_of(2) && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn enqueue_json(tx: &Arc<ClientTx>, msg: &ServerMessage) -> bool {
    match serde_json::to_vec(msg) {
        Ok(bytes) => tx.enqueue(OP_TEXT, Arc::from(bytes)),
        Err(err) => {
            tracing::error!("gndli collab serialize error: {err}");
            false
        }
    }
}

pub(crate) fn enqueue_json_many(targets: &[Arc<ClientTx>], msg: &ServerMessage) {
    if targets.is_empty() {
        return;
    }
    match serde_json::to_vec(msg) {
        Ok(bytes) => {
            let shared: Arc<[u8]> = Arc::from(bytes);
            for tx in targets {
                let _enq = tx.enqueue(OP_TEXT, Arc::clone(&shared));
            }
        }
        Err(err) => {
            tracing::error!("gndli collab serialize error: {err}");
        }
    }
}
