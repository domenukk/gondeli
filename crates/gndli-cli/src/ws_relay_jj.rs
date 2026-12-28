//! Embedded `jj-lib` persistence and conflict-to-branch bridge for [`crate::ws_relay`]
//! (`gndli collab --project <dir>`).
//!
//! When a stale `Push` arrives (`base_rev < current_rev`), this bridge runs a semantic 3-way
//! merge (`merge_shard_trees`) against the `jj` commit for `base_rev`:
//! - **Disjoint keys** (or provenance-resolved entries): auto-merged cleanly into a 2-parent `jj`
//!   merge commit and broadcast as `Ack` + `Commit` (carrying any merged `shard_toml`).
//! - **True conflicts:** the incoming edit is parked on a new sibling `jj` bookmark
//!   `conflict/<client>-r<base_rev>-<seq>` parented on `base_rev` so live analyst edits are never
//!   silently discarded, returning [`BridgeOutcome::Parked`] -> `ServerMessage::MergeRequired`.
//!
//! Durable relay state (`current_rev`, `current_seq`, `conflict_seq`, `rev_commits`, and retained
//! commits) is stored in `.gndli/relay/ws.wal` as BLAKE3-authenticated length-prefixed JSON
//! frames appended in `O(1)` time, truncated cleanly on torn EOF tails, and compacted atomically.

#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use gndli_agent::vcs::{
    JjProjectRepo, ShardTree, VcsIdentity, merge_shard_trees, shard_bucket_hex, validate_shard_toml,
};
use gndli_core::{ArchId, Endianness, ProgramDb, TargetId};
use serde::{Deserialize, Serialize};

use crate::error::CliError;
use crate::fs_safe::{
    ensure_dir_no_symlink, open_append_nofollow, open_regular_nofollow, reject_symlink_if_exists,
    truncate_regular_nofollow, write_file_atomic_no_symlink_with,
};
use crate::ws_relay_proto::CommitRecord;

const RELAY_TARGET: &str = "relay";
const RELAY_SHARD_KIND: &str = "relay_ops";
const RELAY_WAL_MAGIC: &[u8; 8] = b"GNDLRW01";
const MAX_WAL_RECORD_BYTES: usize = 8 * 1024 * 1024;
const MAX_REV_COMMITS: usize = 4_096;
const WAL_COMPACT_THRESHOLD: usize = 2_048;
const MAX_OP_KEY_LEN: usize = 256;
const MAX_OP_ADDR_KEY_LEN: usize = 250;

pub(crate) enum BridgeOutcome {
    Committed {
        commit_id: String,
        shard_path: Option<String>,
        shard_toml: Option<String>,
    },
    Parked {
        branch: String,
        commit_id: String,
        conflict_count: usize,
        message: String,
    },
}

/// Snapshot of durable relay state recovered from `.gndli/relay/ws.wal` on startup.
pub(crate) struct RestoredRelayState {
    pub(crate) current_rev: u64,
    pub(crate) current_seq: u64,
    pub(crate) head_digest: String,
    pub(crate) commits: VecDeque<CommitRecord>,
}

#[derive(Serialize, Deserialize)]
struct RevCommitEntry {
    rev: u64,
    commit_id: String,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum RelayWalRecord {
    Pending {
        base_rev: u64,
        new_rev: u64,
        client: String,
        ops_hex: String,
        shard_path: Option<String>,
        shard_toml: Option<String>,
    },
    Committed {
        rev: u64,
        seq: u64,
        client: String,
        ops_hex: String,
        commit_id: String,
        shard_path: Option<String>,
        shard_toml: Option<String>,
    },
    Parked {
        conflict_seq: u64,
        branch: String,
        commit_id: String,
    },
    Snapshot {
        current_rev: u64,
        current_seq: u64,
        conflict_seq: u64,
        rev_commits: Vec<RevCommitEntry>,
        commits: Vec<CommitRecord>,
    },
}

struct PendingPush {
    base_rev: u64,
    new_rev: u64,
    client: String,
    ops_hex: String,
    shard_path: Option<String>,
    shard_toml: Option<String>,
}

/// Borrowed parameters for persisting a single push into [`RelayProjectBridge`].
pub(crate) struct BridgePush<'a> {
    pub(crate) base_rev: u64,
    pub(crate) new_rev: u64,
    pub(crate) seq: u64,
    pub(crate) client: &'a str,
    pub(crate) ops_hex: &'a str,
    pub(crate) shard_path: Option<&'a str>,
    pub(crate) shard_toml: Option<&'a str>,
}

pub(crate) struct RelayProjectBridge {
    project_dir: PathBuf,
    wal_path: PathBuf,
    wal_file: Option<File>,
    wal_redundant_records: usize,
    max_history_bytes: usize,
    head_hex: String,
    current_rev: u64,
    current_seq: u64,
    rev_commits: BTreeMap<u64, String>,
    commits: VecDeque<CommitRecord>,
    commits_bytes: usize,
    conflict_seq: u64,
}

fn relay_identity() -> VcsIdentity {
    VcsIdentity {
        name: "Gondeli Relay".to_owned(),
        email: "relay@gondeli.invalid".to_owned(),
    }
}

pub(crate) fn commit_record_bytes(rec: &CommitRecord) -> usize {
    rec.client
        .len()
        .saturating_add(rec.ops_hex.len())
        .saturating_add(rec.digest.len())
        .saturating_add(rec.shard_path.as_ref().map_or(0, String::len))
        .saturating_add(rec.shard_toml.as_ref().map_or(0, String::len))
        .saturating_add(std::mem::size_of::<CommitRecord>())
}

fn encode_wal_frame(rec: &RelayWalRecord) -> Result<Vec<u8>, CliError> {
    let payload = serde_json::to_vec(rec)?;
    if payload.len() > MAX_WAL_RECORD_BYTES {
        return Err(CliError::runtime(format!(
            "relay WAL record payload {} bytes exceeds cap {MAX_WAL_RECORD_BYTES}",
            payload.len()
        )));
    }
    let len = u32::try_from(payload.len())
        .map_err(|_ov| CliError::runtime("relay WAL record exceeds u32 length"))?;
    let digest = blake3::hash(&payload);
    let mut frame = Vec::with_capacity(4 + 32 + payload.len());
    frame.extend_from_slice(&len.to_le_bytes());
    frame.extend_from_slice(digest.as_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

fn check_committed_frame_fits(
    rev: u64,
    seq: u64,
    client: &str,
    ops_hex: &str,
    shard_path: Option<&str>,
    shard_toml: Option<&str>,
) -> Result<(), CliError> {
    let probe = RelayWalRecord::Committed {
        rev,
        seq,
        client: client.to_owned(),
        ops_hex: ops_hex.to_owned(),
        commit_id: "0".repeat(64),
        shard_path: shard_path.map(str::to_owned),
        shard_toml: shard_toml.map(str::to_owned),
    };
    let _checked = encode_wal_frame(&probe)?;
    Ok(())
}

fn push_bounded_commit(
    commits: &mut VecDeque<CommitRecord>,
    commits_bytes: &mut usize,
    max_bytes: usize,
    rec: CommitRecord,
) -> usize {
    let rec_bytes = commit_record_bytes(&rec);
    let mut evicted = 0usize;
    while !commits.is_empty() && commits_bytes.saturating_add(rec_bytes) > max_bytes {
        if let Some(old) = commits.pop_front() {
            *commits_bytes = commits_bytes.saturating_sub(commit_record_bytes(&old));
            evicted = evicted.saturating_add(1);
        }
    }
    if rec_bytes <= max_bytes {
        *commits_bytes = commits_bytes.saturating_add(rec_bytes);
        commits.push_back(rec);
    } else {
        evicted = evicted.saturating_add(1);
    }
    evicted
}

fn prune_rev_commits(rev_commits: &mut BTreeMap<u64, String>) {
    while rev_commits.len() > MAX_REV_COMMITS {
        let Some(&oldest) = rev_commits.keys().next() else {
            break;
        };
        let _removed = rev_commits.remove(&oldest);
    }
}

struct ParsedWal {
    current_rev: u64,
    current_seq: u64,
    conflict_seq: u64,
    rev_commits: BTreeMap<u64, String>,
    commits: VecDeque<CommitRecord>,
    commits_bytes: usize,
    pending: Option<PendingPush>,
    redundant_records: usize,
    valid_len: u64,
    needs_rewrite: bool,
}

fn read_relay_wal(wal_path: &Path, max_history_bytes: usize) -> Result<ParsedWal, CliError> {
    let mut parsed = ParsedWal {
        current_rev: 0,
        current_seq: 0,
        conflict_seq: 0,
        rev_commits: BTreeMap::new(),
        commits: VecDeque::new(),
        commits_bytes: 0,
        pending: None,
        redundant_records: 0,
        valid_len: RELAY_WAL_MAGIC.len() as u64,
        needs_rewrite: true,
    };
    if let Err(err) = fs::symlink_metadata(wal_path)
        && err.kind() == io::ErrorKind::NotFound
    {
        return Ok(parsed);
    }
    reject_symlink_if_exists(wal_path)?;
    let mut file = open_regular_nofollow(wal_path)?;
    let file_len = file.metadata()?.len();
    if file_len < RELAY_WAL_MAGIC.len() as u64 {
        return Ok(parsed);
    }
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic)?;
    if &magic != RELAY_WAL_MAGIC {
        return Ok(parsed);
    }
    parsed.needs_rewrite = false;
    let mut offset = RELAY_WAL_MAGIC.len() as u64;
    let mut record_count = 0usize;
    let mut hdr = [0u8; 36];
    while offset < file_len {
        if let Err(_eof) = file.read_exact(&mut hdr) {
            break;
        }
        let len = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
        if len == 0 || len > MAX_WAL_RECORD_BYTES {
            break;
        }
        let Some(frame_total) = 36u64.checked_add(len as u64) else {
            break;
        };
        if file_len.saturating_sub(offset) < frame_total {
            break;
        }
        let expected_hash = &hdr[4..36];
        let mut payload = vec![0u8; len];
        if let Err(_eof) = file.read_exact(&mut payload) {
            break;
        }
        if blake3::hash(&payload).as_bytes() != expected_hash {
            break;
        }
        let rec = match serde_json::from_slice::<RelayWalRecord>(&payload) {
            Ok(r) => r,
            Err(err) => {
                tracing::warn!("gndli collab WAL record decode failed at offset {offset}: {err}");
                break;
            }
        };
        offset = offset.saturating_add(frame_total);
        record_count = record_count.saturating_add(1);
        match rec {
            RelayWalRecord::Pending {
                base_rev,
                new_rev,
                client,
                ops_hex,
                shard_path,
                shard_toml,
            } => {
                parsed.pending = Some(PendingPush {
                    base_rev,
                    new_rev,
                    client,
                    ops_hex,
                    shard_path,
                    shard_toml,
                });
            }
            RelayWalRecord::Committed {
                rev,
                seq,
                client,
                ops_hex,
                commit_id,
                shard_path,
                shard_toml,
            } => {
                parsed.pending = None;
                parsed.current_rev = parsed.current_rev.max(rev);
                parsed.current_seq = parsed.current_seq.max(seq);
                let _p = parsed.rev_commits.insert(rev, commit_id.clone());
                prune_rev_commits(&mut parsed.rev_commits);
                let _ev = push_bounded_commit(
                    &mut parsed.commits,
                    &mut parsed.commits_bytes,
                    max_history_bytes,
                    CommitRecord {
                        rev,
                        seq,
                        client,
                        ops_hex,
                        digest: commit_id,
                        shard_path,
                        shard_toml,
                    },
                );
            }
            RelayWalRecord::Parked { conflict_seq, .. } => {
                parsed.pending = None;
                parsed.conflict_seq = parsed.conflict_seq.max(conflict_seq);
            }
            RelayWalRecord::Snapshot {
                current_rev,
                current_seq,
                conflict_seq,
                rev_commits,
                commits,
            } => {
                parsed.pending = None;
                parsed.current_rev = current_rev;
                parsed.current_seq = current_seq;
                parsed.conflict_seq = conflict_seq;
                parsed.rev_commits = rev_commits
                    .into_iter()
                    .map(|e| (e.rev, e.commit_id))
                    .collect();
                prune_rev_commits(&mut parsed.rev_commits);
                parsed.commits.clear();
                parsed.commits_bytes = 0;
                for c in commits {
                    let _ev = push_bounded_commit(
                        &mut parsed.commits,
                        &mut parsed.commits_bytes,
                        max_history_bytes,
                        c,
                    );
                }
            }
        }
    }
    parsed.redundant_records =
        record_count.saturating_sub(1usize.saturating_add(parsed.commits.len()));
    parsed.valid_len = offset;
    drop(file);
    if offset < file_len {
        truncate_regular_nofollow(wal_path, offset)?;
    }
    Ok(parsed)
}

impl RelayProjectBridge {
    /// Open an existing Gondeli `jj-lib` project at `dir` (running `jj` and relay WAL recovery)
    /// or initialize a new one if `.gndli/jj` does not yet exist.
    pub(crate) fn open_or_init(dir: &Path, max_history_bytes: usize) -> Result<Self, CliError> {
        let id = relay_identity();
        let mut repo = if dir.join(".gndli/jj").is_dir() {
            let mut r = JjProjectRepo::open(dir, id)?;
            let _rec = r.recover_from_wal()?;
            r
        } else {
            JjProjectRepo::init(dir, "collab-project", id)?
        };
        let ready = repo
            .root()
            .join(format!("targets/{RELAY_TARGET}/manifest.toml"))
            .is_file();
        if !ready {
            let tid = TargetId::new(RELAY_TARGET)?;
            let db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
            let _info = repo.commit_target(&tid, &db, None, "init: relay target")?;
        }
        let project_dir = repo.root().to_path_buf();
        let wal_dir = project_dir.join(".gndli/relay");
        ensure_dir_no_symlink(&wal_dir)?;
        let wal_path = wal_dir.join("ws.wal");
        let parsed = read_relay_wal(&wal_path, max_history_bytes)?;

        let head_hex = repo.head_commit_hex();
        let mut rev_commits = parsed.rev_commits;
        if rev_commits.is_empty() {
            let _p = rev_commits.insert(0, head_hex.clone());
        }
        let current_rev = parsed.current_rev;
        let _p = rev_commits
            .entry(current_rev)
            .or_insert_with(|| head_hex.clone());
        let mut bridge = Self {
            project_dir,
            wal_path,
            wal_file: None,
            wal_redundant_records: parsed.redundant_records,
            max_history_bytes,
            head_hex: head_hex.clone(),
            current_rev,
            current_seq: parsed.current_seq,
            rev_commits,
            commits: parsed.commits,
            commits_bytes: parsed.commits_bytes,
            conflict_seq: parsed.conflict_seq,
        };
        if parsed.needs_rewrite || parsed.redundant_records >= WAL_COMPACT_THRESHOLD {
            bridge.compact_wal()?;
        }
        if let Some(pend) = parsed.pending
            && pend.new_rev == bridge.current_rev.saturating_add(1)
            && bridge.rev_commits.contains_key(&pend.base_rev)
        {
            let next_seq = bridge.current_seq.saturating_add(1);
            let req = BridgePush {
                base_rev: pend.base_rev,
                new_rev: pend.new_rev,
                seq: next_seq,
                client: &pend.client,
                ops_hex: &pend.ops_hex,
                shard_path: pend.shard_path.as_deref(),
                shard_toml: pend.shard_toml.as_deref(),
            };
            let replay_res = if pend.base_rev == bridge.current_rev {
                bridge.commit_fresh_inner(&req, false).map(|_| ())
            } else {
                bridge.commit_stale_inner(&req, false).map(|_| ())
            };
            if let Err(err) = replay_res {
                tracing::warn!("gndli collab pending WAL replay skipped: {err}");
            }
        }
        Ok(bridge)
    }

    pub(crate) fn restored_state(&self) -> RestoredRelayState {
        RestoredRelayState {
            current_rev: self.current_rev,
            current_seq: self.current_seq,
            head_digest: self.head_hex.clone(),
            commits: self.commits.clone(),
        }
    }

    fn open_repo(&self) -> Result<JjProjectRepo, CliError> {
        Ok(JjProjectRepo::open(&self.project_dir, relay_identity())?)
    }

    fn append_wal(&mut self, rec: &RelayWalRecord) -> Result<(), CliError> {
        let frame = encode_wal_frame(rec)?;
        self.append_encoded_frame(&frame)?;
        if matches!(
            rec,
            RelayWalRecord::Pending { .. } | RelayWalRecord::Parked { .. }
        ) {
            self.wal_redundant_records = self.wal_redundant_records.saturating_add(1);
        }
        Ok(())
    }

    fn append_encoded_frame(&mut self, frame: &[u8]) -> Result<(), CliError> {
        if self.wal_file.is_none() {
            let file = open_append_nofollow(&self.wal_path)?;
            if file.metadata()?.len() == 0 {
                let mut f = file;
                f.write_all(RELAY_WAL_MAGIC)?;
                self.wal_file = Some(f);
            } else {
                self.wal_file = Some(file);
            }
        }
        if let Some(ref mut file) = self.wal_file {
            file.write_all(frame)?;
            file.sync_all()?;
        }
        Ok(())
    }

    fn compact_wal(&mut self) -> Result<(), CliError> {
        self.wal_file = None;
        let snap = RelayWalRecord::Snapshot {
            current_rev: self.current_rev,
            current_seq: self.current_seq,
            conflict_seq: self.conflict_seq,
            rev_commits: self
                .rev_commits
                .iter()
                .map(|(&rev, commit_id)| RevCommitEntry {
                    rev,
                    commit_id: commit_id.clone(),
                })
                .collect(),
            // Keep metadata Snapshot compact (bounded by MAX_REV_COMMITS); retained commits are
            // streamed as individual Committed frames so total history > MAX_WAL_RECORD_BYTES
            // never produces an unreadable oversized frame.
            commits: Vec::new(),
        };
        let snap_frame = encode_wal_frame(&snap)?;
        let commits = &self.commits;
        write_file_atomic_no_symlink_with(&self.wal_path, |writer| {
            writer.write_all(RELAY_WAL_MAGIC)?;
            writer.write_all(&snap_frame)?;
            for c in commits {
                let frame = encode_wal_frame(&RelayWalRecord::Committed {
                    rev: c.rev,
                    seq: c.seq,
                    client: c.client.clone(),
                    ops_hex: c.ops_hex.clone(),
                    commit_id: c.digest.clone(),
                    shard_path: c.shard_path.clone(),
                    shard_toml: c.shard_toml.clone(),
                })?;
                writer.write_all(&frame)?;
            }
            Ok(())
        })?;
        self.wal_redundant_records = 0;
        Ok(())
    }

    fn maybe_compact(&mut self) {
        if self.wal_redundant_records >= WAL_COMPACT_THRESHOLD
            && let Err(err) = self.compact_wal()
        {
            tracing::warn!("gndli collab WAL compaction failed: {err}");
        }
    }

    fn record_commit_in_wal(&mut self, rec: &CommitRecord) -> Result<(), CliError> {
        self.append_wal(&RelayWalRecord::Committed {
            rev: rec.rev,
            seq: rec.seq,
            client: rec.client.clone(),
            ops_hex: rec.ops_hex.clone(),
            commit_id: rec.digest.clone(),
            shard_path: rec.shard_path.clone(),
            shard_toml: rec.shard_toml.clone(),
        })?;
        self.current_rev = rec.rev;
        self.current_seq = self.current_seq.max(rec.seq);
        let evicted = push_bounded_commit(
            &mut self.commits,
            &mut self.commits_bytes,
            self.max_history_bytes,
            rec.clone(),
        );
        self.wal_redundant_records = self.wal_redundant_records.saturating_add(evicted);
        self.maybe_compact();
        Ok(())
    }

    /// Persist a push arriving cleanly at `base_rev == current_rev`.
    pub(crate) fn apply_fresh_push(&mut self, req: &BridgePush<'_>) -> Result<String, CliError> {
        self.commit_fresh_inner(req, true)
    }

    fn commit_fresh_inner(
        &mut self,
        req: &BridgePush<'_>,
        write_pending: bool,
    ) -> Result<String, CliError> {
        let mut repo = self.open_repo()?;
        let head = repo.head_commit_hex();
        let mut tree = repo.read_tree_files(&head)?;
        apply_update_to_tree(
            &mut tree,
            req.client,
            req.ops_hex,
            req.shard_path,
            req.shard_toml,
        )?;
        // Validate both Pending and projected Committed WAL frame sizes BEFORE touching jj or WAL.
        check_committed_frame_fits(
            req.new_rev,
            req.seq,
            req.client,
            req.ops_hex,
            req.shard_path,
            req.shard_toml,
        )?;
        let pending_frame = if write_pending {
            Some(encode_wal_frame(&RelayWalRecord::Pending {
                base_rev: req.new_rev.saturating_sub(1),
                new_rev: req.new_rev,
                client: req.client.to_owned(),
                ops_hex: req.ops_hex.to_owned(),
                shard_path: req.shard_path.map(str::to_owned),
                shard_toml: req.shard_toml.map(str::to_owned),
            })?)
        } else {
            None
        };
        if let Some(ref frame) = pending_frame {
            self.append_encoded_frame(frame)?;
            self.wal_redundant_records = self.wal_redundant_records.saturating_add(1);
        }
        let info = repo.commit_shard_tree(
            &[&head],
            &tree,
            &format!("relay r{} ({})", req.new_rev, req.client),
        )?;
        self.head_hex.clone_from(&info.commit_id);
        let _p = self.rev_commits.insert(req.new_rev, info.commit_id.clone());
        prune_rev_commits(&mut self.rev_commits);
        let rec = CommitRecord {
            rev: req.new_rev,
            seq: req.seq,
            client: req.client.to_owned(),
            ops_hex: req.ops_hex.to_owned(),
            digest: info.commit_id.clone(),
            shard_path: req.shard_path.map(str::to_owned),
            shard_toml: req.shard_toml.map(str::to_owned),
        };
        self.record_commit_in_wal(&rec)?;
        Ok(info.commit_id)
    }

    /// Handle a stale push (`base_rev < current_rev`): auto-merge disjoint keys via 3-way
    /// `merge_shard_trees`, or park true conflicts on a sibling `jj` bookmark.
    pub(crate) fn apply_stale_push(
        &mut self,
        req: &BridgePush<'_>,
    ) -> Result<BridgeOutcome, CliError> {
        self.commit_stale_inner(req, true)
    }

    fn commit_stale_inner(
        &mut self,
        req: &BridgePush<'_>,
        write_pending: bool,
    ) -> Result<BridgeOutcome, CliError> {
        let base_commit = self
            .rev_commits
            .get(&req.base_rev)
            .cloned()
            .ok_or_else(|| {
                CliError::runtime(format!("unknown base_rev {} in jj map", req.base_rev))
            })?;
        let mut repo = self.open_repo()?;
        let head_commit = repo.head_commit_hex();
        let base_tree = repo.read_tree_files(&base_commit)?;
        let head_tree = repo.read_tree_files(&head_commit)?;
        let mut incoming_tree = base_tree.clone();
        apply_update_to_tree(
            &mut incoming_tree,
            req.client,
            req.ops_hex,
            req.shard_path,
            req.shard_toml,
        )?;

        let outcome = merge_shard_trees(&base_tree, &head_tree, &incoming_tree)?;
        if outcome.conflicts.is_empty() {
            let out_shard_path = req.shard_path.map(str::to_owned);
            let out_shard_toml = match req.shard_path {
                Some(sp) => match outcome.merged.get(sp) {
                    Some(b) => match std::str::from_utf8(b) {
                        Ok(s) => Some(s.to_owned()),
                        Err(_utf8) => req.shard_toml.map(str::to_owned),
                    },
                    None => req.shard_toml.map(str::to_owned),
                },
                None => None,
            };
            // Validate both Pending and projected auto-merged Committed WAL frames BEFORE touching
            // jj or WAL so an oversized merged shard cannot leave jj ahead of the WAL.
            check_committed_frame_fits(
                req.new_rev,
                req.seq,
                req.client,
                req.ops_hex,
                out_shard_path.as_deref(),
                out_shard_toml.as_deref(),
            )?;
            let pending_frame = if write_pending {
                Some(encode_wal_frame(&RelayWalRecord::Pending {
                    base_rev: req.base_rev,
                    new_rev: req.new_rev,
                    client: req.client.to_owned(),
                    ops_hex: req.ops_hex.to_owned(),
                    shard_path: req.shard_path.map(str::to_owned),
                    shard_toml: req.shard_toml.map(str::to_owned),
                })?)
            } else {
                None
            };
            if let Some(ref frame) = pending_frame {
                self.append_encoded_frame(frame)?;
                self.wal_redundant_records = self.wal_redundant_records.saturating_add(1);
            }
            let side = repo.create_commit_from_tree(
                &base_commit,
                &incoming_tree,
                &format!("relay side r{} ({})", req.base_rev, req.client),
                None,
            )?;
            let merged = repo.commit_shard_tree(
                &[&head_commit, &side.commit_id],
                &outcome.merged,
                &format!("relay auto-merge r{} ({})", req.new_rev, req.client),
            )?;
            self.head_hex.clone_from(&merged.commit_id);
            let _p = self
                .rev_commits
                .insert(req.new_rev, merged.commit_id.clone());
            prune_rev_commits(&mut self.rev_commits);
            let rec = CommitRecord {
                rev: req.new_rev,
                seq: req.seq,
                client: req.client.to_owned(),
                ops_hex: req.ops_hex.to_owned(),
                digest: merged.commit_id.clone(),
                shard_path: out_shard_path.clone(),
                shard_toml: out_shard_toml.clone(),
            };
            self.record_commit_in_wal(&rec)?;
            Ok(BridgeOutcome::Committed {
                commit_id: merged.commit_id,
                shard_path: out_shard_path,
                shard_toml: out_shard_toml,
            })
        } else {
            let next_conflict = self.conflict_seq.saturating_add(1);
            let safe_client = sanitize_branch_label(req.client);
            let branch = format!("conflict/{safe_client}-r{}-{next_conflict}", req.base_rev);
            let parked = repo.create_commit_from_tree(
                &base_commit,
                &incoming_tree,
                &format!(
                    "conflict({}): stale push from base_rev={}",
                    req.client, req.base_rev
                ),
                Some(&branch),
            )?;
            self.conflict_seq = next_conflict;
            self.append_wal(&RelayWalRecord::Parked {
                conflict_seq: next_conflict,
                branch: branch.clone(),
                commit_id: parked.commit_id.clone(),
            })?;
            self.maybe_compact();
            let n = outcome.conflicts.len();
            Ok(BridgeOutcome::Parked {
                message: format!(
                    "{n} semantic conflict(s); edit preserved on jj bookmark `{branch}`"
                ),
                branch,
                commit_id: parked.commit_id,
                conflict_count: n,
            })
        }
    }
}

fn validate_shard_path(path: &str) -> Result<(), CliError> {
    if path.is_empty()
        || path.starts_with('/')
        || path.contains('\\')
        || path.contains('\0')
        || path.contains("..")
    {
        return Err(CliError::usage(format!("unsafe shard_path `{path}`")));
    }
    let parts: Vec<&str> = path.split('/').collect();
    if parts.len() != 5 || parts[0] != "targets" || parts[2] != "shards" || !path.ends_with(".toml")
    {
        return Err(CliError::usage(format!(
            "shard_path `{path}` must match targets/<target>/shards/<kind>/<file>.toml"
        )));
    }
    let _tid = TargetId::new(parts[1])?;
    if !parts
        .iter()
        .all(|s| !s.is_empty() && *s != "." && *s != "..")
        || parts[4].len() <= 5
    {
        return Err(CliError::usage(format!("invalid shard_path `{path}`")));
    }
    Ok(())
}

fn apply_update_to_tree(
    tree: &mut ShardTree,
    client: &str,
    ops_hex: &str,
    shard_path: Option<&str>,
    shard_toml: Option<&str>,
) -> Result<(), CliError> {
    if let (Some(sp), Some(body)) = (shard_path, shard_toml) {
        validate_shard_path(sp)?;
        validate_shard_toml(body.as_bytes(), sp)?;
        let _p = tree.insert(sp.to_owned(), body.as_bytes().to_vec());
        return Ok(());
    }
    if shard_path.is_some() != shard_toml.is_some() {
        return Err(CliError::usage(
            "shard_path and shard_toml must be provided together",
        ));
    }
    let op_key = extract_op_key(ops_hex);
    let bucket = shard_bucket_hex(&op_key.key);
    let rel = format!("targets/{RELAY_TARGET}/shards/{RELAY_SHARD_KIND}/{bucket}.toml");
    let existing = match tree.get(&rel) {
        Some(bytes) => String::from_utf8(bytes.clone())
            .map_err(|err| CliError::runtime(format!("non-UTF-8 relay shard: {err}")))?,
        None => String::new(),
    };
    let q_key = serde_json::to_string(&op_key.key)?;
    let q_client = serde_json::to_string(client)?;
    let q_val = serde_json::to_string(&op_key.payload)?;
    let block = format!(
        "[{q_key}]\nclient = {q_client}\nvalue = {q_val}\n\n\
         [{q_key}.provenance]\nkind = \"User\"\nconfidence_bps = 8000\ntimestamp_ms = 0\n"
    );
    let updated = upsert_toml_entry(&existing, &q_key, &block);
    let _p = tree.insert(rel, updated.into_bytes());
    Ok(())
}

struct OpKeyPayload {
    key: String,
    payload: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MaybeJsonStr {
    Str(String),
    Other(serde::de::IgnoredAny),
}

impl MaybeJsonStr {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            Self::Other(_) => None,
        }
    }
}

#[derive(Deserialize)]
struct RelayOpMeta {
    #[serde(default)]
    key: Option<MaybeJsonStr>,
    #[serde(default)]
    op: Option<MaybeJsonStr>,
    #[serde(default)]
    addr: Option<MaybeJsonStr>,
}

fn extract_op_key(ops_hex: &str) -> OpKeyPayload {
    if let Ok(bytes) = gndli_agent::decode_hex(ops_hex)
        && let Ok(text) = String::from_utf8(bytes)
        && let Ok(meta) = serde_json::from_str::<RelayOpMeta>(&text)
    {
        if let Some(k) = meta.key.as_ref().and_then(MaybeJsonStr::as_str)
            && !k.is_empty()
            && k.len() <= MAX_OP_KEY_LEN
        {
            return OpKeyPayload {
                key: k.to_owned(),
                payload: text,
            };
        }
        if let (Some(op), Some(addr)) = (
            meta.op.as_ref().and_then(MaybeJsonStr::as_str),
            meta.addr.as_ref().and_then(MaybeJsonStr::as_str),
        ) && !op.is_empty()
            && !addr.is_empty()
            && op.len() + addr.len() < MAX_OP_ADDR_KEY_LEN
        {
            return OpKeyPayload {
                key: format!("{op}:{addr}"),
                payload: text,
            };
        }
    }
    OpKeyPayload {
        key: "op".to_owned(),
        payload: ops_hex.to_owned(),
    }
}

fn upsert_toml_entry(existing: &str, quoted_key: &str, new_block: &str) -> String {
    let hdr_main = format!("[{quoted_key}]");
    let hdr_sub_prefix = format!("[{quoted_key}.");
    let mut kept = Vec::new();
    let mut skipping = false;
    for line in existing.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            skipping = trimmed == hdr_main || trimmed.starts_with(&hdr_sub_prefix);
        }
        if !skipping {
            kept.push(line);
        }
    }
    let mut out = kept.join("\n").trim().to_owned();
    if !out.is_empty() {
        out.push_str("\n\n");
    }
    out.push_str(new_block);
    out
}

fn sanitize_branch_label(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars().take(40) {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "client".to_owned()
    } else {
        trimmed.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_proj(label: &str) -> PathBuf {
        let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "gndli_relay_wal_{label}_{}_{n}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn wal_compaction_over_max_record_bytes_survives_restart_and_bounds_single_frame() {
        let dir = temp_proj("compact_big");
        let mut bridge = RelayProjectBridge::open_or_init(&dir, 64 * 1024 * 1024).unwrap();
        let init_head = bridge.head_hex.clone();

        // Populate 10 retained commits of ~1 MiB each (> 8 MiB MAX_WAL_RECORD_BYTES total).
        let big_ops = "ab".repeat(512 * 1024);
        for i in 1..=10u64 {
            let cid = format!("{i:040x}");
            let rec = CommitRecord {
                rev: i,
                seq: i + 100,
                client: "alice".to_owned(),
                ops_hex: big_ops.clone(),
                digest: cid.clone(),
                shard_path: None,
                shard_toml: None,
            };
            let _p = bridge.rev_commits.insert(i, cid);
            bridge.record_commit_in_wal(&rec).unwrap();
        }
        bridge.conflict_seq = 7;
        bridge.compact_wal().unwrap();
        assert_eq!(bridge.wal_redundant_records, 0);

        let wal_len = fs::metadata(&bridge.wal_path).unwrap().len() as usize;
        assert!(
            wal_len > MAX_WAL_RECORD_BYTES,
            "compacted WAL should exceed single-frame cap (got {wal_len})"
        );
        drop(bridge);

        // Restart must recover all 10 commits + metadata without truncating back to offset 8.
        let reopened = RelayProjectBridge::open_or_init(&dir, 64 * 1024 * 1024).unwrap();
        assert_eq!(reopened.current_rev, 10);
        assert_eq!(reopened.current_seq, 110);
        assert_eq!(reopened.conflict_seq, 7);
        assert_eq!(reopened.commits.len(), 10);
        assert_eq!(reopened.rev_commits.len(), 11);
        assert_eq!(reopened.wal_redundant_records, 0);
        drop(reopened);

        // Single oversized record (> MAX_WAL_RECORD_BYTES) is rejected BEFORE advancing jj HEAD.
        let mut bridge2 = RelayProjectBridge::open_or_init(&dir, 64 * 1024 * 1024).unwrap();
        let huge_ops = "cd".repeat((MAX_WAL_RECORD_BYTES / 2) + 1024);
        let req = BridgePush {
            base_rev: 10,
            new_rev: 11,
            seq: 111,
            client: "bob",
            ops_hex: &huge_ops,
            shard_path: None,
            shard_toml: None,
        };
        let err = bridge2.apply_fresh_push(&req).unwrap_err();
        assert!(
            err.to_string().contains("exceeds cap"),
            "unexpected err: {err}"
        );
        assert_eq!(bridge2.open_repo().unwrap().head_commit_hex(), init_head);
        drop(bridge2);

        // Corrupt tail claiming 8 MiB on a short file is trimmed without panic/wipe.
        let wal_path = dir.join(".gndli/relay/ws.wal");
        let valid_before = fs::metadata(&wal_path).unwrap().len();
        let mut wf = open_append_nofollow(&wal_path).unwrap();
        let fake_len = (MAX_WAL_RECORD_BYTES as u32).to_le_bytes();
        wf.write_all(&fake_len).unwrap();
        wf.write_all(&[0u8; 32]).unwrap();
        wf.sync_all().unwrap();
        drop(wf);
        let parsed = read_relay_wal(&wal_path, 64 * 1024 * 1024).unwrap();
        assert_eq!(parsed.commits.len(), 10);
        assert_eq!(fs::metadata(&wal_path).unwrap().len(), valid_before);

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn wal_compaction_does_not_retrigger_when_retained_commits_exceed_threshold() {
        let dir = temp_proj("compact_many");
        let mut bridge = RelayProjectBridge::open_or_init(&dir, 64 * 1024 * 1024).unwrap();
        let count = (WAL_COMPACT_THRESHOLD + 50) as u64;
        for i in 1..=count {
            let cid = format!("{i:040x}");
            let _p = bridge.rev_commits.insert(i, cid.clone());
            let _ev = push_bounded_commit(
                &mut bridge.commits,
                &mut bridge.commits_bytes,
                64 * 1024 * 1024,
                CommitRecord {
                    rev: i,
                    seq: i,
                    client: "a".to_owned(),
                    ops_hex: "00".to_owned(),
                    digest: cid,
                    shard_path: None,
                    shard_toml: None,
                },
            );
        }
        bridge.current_rev = count;
        bridge.current_seq = count;
        bridge.compact_wal().unwrap();
        let parsed = read_relay_wal(&bridge.wal_path, 64 * 1024 * 1024).unwrap();
        assert_eq!(parsed.commits.len(), count as usize);
        assert_eq!(parsed.redundant_records, 0);
        fs::remove_dir_all(&dir).unwrap();
    }
}
