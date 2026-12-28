//! Public data types and internal WAL cursor records for [`crate::vcs::JjProjectRepo`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_core::{ArchId, Endianness};
use serde::{Deserialize, Serialize};

use crate::vcs::merge::{AutoResolvedEntry, SemanticConflict};

/// Author/committer identity recorded in `jj-lib` commits and operations.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VcsIdentity {
    /// Display name (e.g., `"Alice"`).
    pub name: String,
    /// Email identifier (e.g., `"alice@example.org"`).
    pub email: String,
}

impl Default for VcsIdentity {
    fn default() -> Self {
        Self {
            name: "Gondeli Analyst".to_owned(),
            email: "analyst@gondeli.invalid".to_owned(),
        }
    }
}

/// Summary of a single `jj-lib` commit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VcsCommitInfo {
    /// Hex-encoded Git/jj commit ID.
    pub commit_id: String,
    /// Reverse-hex `jj` change ID.
    pub change_id: String,
    /// Parent commit IDs (empty for root, 2 for merge).
    pub parents: Vec<String>,
    /// Commit description message.
    pub description: String,
    /// Author name.
    pub author: String,
    /// Local bookmarks pointing at this commit.
    pub bookmarks: Vec<String>,
    /// `true` when this commit is the current working-copy commit (`@`).
    pub is_working_copy: bool,
}

/// Bookmark entry returned by [`crate::vcs::JjProjectRepo::list_bookmarks`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BookmarkInfo {
    /// Bookmark name (e.g., `"main"`).
    pub name: String,
    /// Optional remote name (`None` for local bookmarks).
    pub remote: Option<String>,
    /// Target commit ID hex (empty if conflicted/deleted).
    pub commit_id: String,
    /// `true` when the bookmark target is conflicted in `jj`.
    pub conflicted: bool,
    /// Sorted hex commit IDs of the conflicting bookmark sides when `conflicted` is `true`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conflict_sides: Vec<String>,
}

/// High-level status of a [`crate::vcs::JjProjectRepo`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VcsStatus {
    /// Project root directory.
    pub root: String,
    /// Current working-copy commit ID (`@`).
    pub head_commit: String,
    /// Current working-copy change ID.
    pub head_change: String,
    /// Active operation ID in `jj` op-log.
    pub op_id: String,
    /// Number of tracked TOML files on disk differing from `@`.
    pub dirty_files: usize,
    /// Number of unresolved [`SemanticConflict`] entries in `.gndli/conflicts.toml`.
    pub unresolved_conflicts: usize,
    /// Target IDs present in `targets/`.
    pub targets: Vec<String>,
}

/// Result returned by [`crate::vcs::JjProjectRepo::recover_from_wal`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryReport {
    /// Targets whose uncommitted WAL revisions were replayed into TOML + `jj`.
    pub recovered_targets: Vec<String>,
    /// Targets whose WAL contained a truncated trailing frame that was safely trimmed.
    #[serde(default)]
    pub truncated_wal_targets: Vec<String>,
    /// Count of duplicate/non-canonical `type_uids.toml` entries repaired during recovery.
    #[serde(default)]
    pub duplicate_type_ids_repaired: usize,
    /// New (or already-matching head) `jj` commit ID if recovery ran.
    pub commit_id: Option<String>,
}

/// Result returned by [`crate::vcs::JjProjectRepo::merge_revs`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeResult {
    /// Common ancestor commit ID used as merge base (if any).
    pub base_commit: Option<String>,
    /// Newly created 2-parent merge commit.
    pub merge_commit: VcsCommitInfo,
    /// Count of disjoint paths/keys merged cleanly.
    pub disjoint_merged: usize,
    /// Same-key changes auto-resolved by provenance precedence.
    pub auto_resolved: Vec<AutoResolvedEntry>,
    /// Remaining unresolved ties saved to `.gndli/conflicts.toml`.
    pub conflicts: Vec<SemanticConflict>,
}

/// Severity of an integrity finding from [`crate::vcs::JjProjectRepo::check_project`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckSeverity {
    /// Corrupt or inconsistent state that must be repaired.
    Error,
    /// Non-fatal anomaly (e.g., unreferenced CAS blob or unresolved conflict).
    Warning,
}

/// Single integrity issue reported by [`crate::vcs::JjProjectRepo::check_project`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckIssue {
    /// Severity.
    pub severity: CheckSeverity,
    /// Relative path or entity identifier.
    pub subject: String,
    /// Explanation.
    pub message: String,
}

/// Report returned by [`crate::vcs::JjProjectRepo::check_project`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectCheckReport {
    /// `true` iff zero [`CheckSeverity::Error`] issues were found.
    pub ok: bool,
    /// Number of CAS blobs verified against BLAKE3.
    pub blobs_verified: usize,
    /// Number of targets validated.
    pub targets_checked: usize,
    /// Number of shard files parsed cleanly.
    pub shards_checked: usize,
    /// Recorded errors and warnings.
    pub issues: Vec<CheckIssue>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct WalTargetCursor {
    pub(crate) arch: Option<ArchId>,
    pub(crate) endian: Option<Endianness>,
    pub(crate) last_wal_seq: u64,
    pub(crate) last_jj_commit: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct WalStateFile {
    #[serde(default)]
    pub(crate) targets: BTreeMap<String, WalTargetCursor>,
}
