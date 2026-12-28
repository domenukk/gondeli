//! Embedded `jj-lib` multi-user reversing repository, semantic 3-way merge, 4-layer revision
//! diffing, `WAL -> TOML -> jj` atomic commits, and disposable `redb` MVCC cache.
//!
//! Strictly `#![forbid(unsafe_code)]`, deterministic (`BTreeMap`/`BTreeSet` for all serialized
//! shards and public outputs), and gated behind `#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]`.

#![forbid(unsafe_code)]

mod check;
pub mod diff;
pub mod index;
pub mod layout;
mod layout_extra;
mod layout_schema;
pub mod merge;
mod remote;
pub mod repo;
mod repo_merge;
mod repo_rewrite;
mod repo_types;
mod type_uid;
mod wal;

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::future::Future;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::AgentError;

pub use diff::{
    Layer1ShardDelta, Layer2SemanticDelta, Layer3IrDelta, Layer4DecompDelta, RevisionDiff,
    RevisionDiffOptions, RevisionSide, ShardKeyDelta, diff_revisions, diff_session_function_layers,
    diff_shard_trees, unified_line_diff,
};
pub use index::{IndexStats, ProjectIndexCache};
pub use layout::{
    MAX_SHARD_BUCKETS, SHARD_KINDS, ShardTree, TargetManifest, TypeUidMap, export_program_to_dir,
    import_dir_to_program, shard_bucket_hex, store_blob_cas, verify_blob_cas,
};
pub use merge::{
    AutoResolvedEntry, ConflictChoice, ConflictKind, MergeOutcome, SemanticConflict,
    merge_driver_files, merge_shard_trees, resolve_conflict_in_tree,
};
pub use repo::JjProjectRepo;
pub use repo_types::{
    BookmarkInfo, CheckIssue, CheckSeverity, MergeResult, ProjectCheckReport, RecoveryReport,
    VcsCommitInfo, VcsIdentity, VcsStatus,
};

/// Maximum size of a single TOML shard or metadata file read from disk (`64 MiB`).
pub const MAX_SHARD_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum size of a single raw binary blob stored in `blobs/` (`512 MiB`).
pub const MAX_BLOB_BYTES: u64 = 512 * 1024 * 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Validate that `bytes` parses as a UTF-8 TOML shard table (without exposing `toml` types).
pub fn validate_shard_toml(bytes: &[u8], path: &str) -> Result<(), AgentError> {
    let _table = layout::parse_shard_toml(bytes, path)?;
    Ok(())
}

/// Map any VCS failure into [`AgentError::InvalidArgument`] with a `vcs:` prefix.
pub(crate) fn vcs_err(msg: impl fmt::Display) -> AgentError {
    AgentError::InvalidArgument(format!("vcs: {msg}"))
}

/// Safe, dependency-free single-threaded `Future` executor for `jj-lib` async calls.
///
/// Uses `std::task::Wake` + `thread::park` with zero `unsafe` code.
pub(crate) fn block_on<F: Future>(fut: F) -> F::Output {
    struct ThreadWaker(Thread);
    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut pinned = pin!(fut);
    loop {
        match pinned.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => thread::park(),
        }
    }
}

/// Current Unix timestamp in milliseconds (or `0` if the system clock precedes the epoch).
pub(crate) fn now_unix_ms() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => u64::try_from(d.as_millis()).unwrap_or(u64::MAX),
        Err(_err) => 0,
    }
}

/// RAII cleanup guard removing a temporary file or directory if not disarmed.
pub(crate) struct TempPathGuard {
    path: Option<PathBuf>,
    is_dir: bool,
}

impl TempPathGuard {
    pub(crate) fn file(path: PathBuf) -> Self {
        Self {
            path: Some(path),
            is_dir: false,
        }
    }

    pub(crate) fn dir(path: PathBuf) -> Self {
        Self {
            path: Some(path),
            is_dir: true,
        }
    }

    pub(crate) fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempPathGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            if self.is_dir {
                let _rm = fs::remove_dir_all(p);
            } else {
                let _rm = fs::remove_file(p);
            }
        }
    }
}

/// Exclusively create a new private (`0o700` on Unix) temporary directory under `parent` using
/// `create_dir` retries (never following an existing symlink or reusing an existing directory).
pub(crate) fn create_dir_exclusive(parent: &Path, prefix: &str) -> Result<PathBuf, AgentError> {
    if !parent.is_dir() {
        return Err(vcs_err(format!(
            "temp directory parent `{}` does not exist",
            parent.display()
        )));
    }
    let lmeta = fs::symlink_metadata(parent)?;
    if lmeta.file_type().is_symlink() {
        return Err(vcs_err(format!(
            "refusing to create temp directory inside symlink `{}`",
            parent.display()
        )));
    }
    let pid = std::process::id();
    for attempt in 0..4_096u32 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = parent.join(format!("{prefix}-{pid}-{seq}-{attempt}"));
        let mut db = fs::DirBuilder::new();
        db.recursive(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            let _m = db.mode(0o700);
        }
        match db.create(&cand) {
            Ok(()) => return Ok(cand),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(AgentError::Io(err)),
        }
    }
    Err(vcs_err(format!(
        "exhausted exclusive temp directory names in `{}`",
        parent.display()
    )))
}

/// Return an error when `path` exists as a symbolic link.
pub(crate) fn reject_symlink(path: &Path, context: &str) -> Result<(), AgentError> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(vcs_err(format!(
            "refusing to {context} symlink `{}`",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(err) => Err(AgentError::Io(err)),
    }
}

/// Exclusive cross-process advisory file lock guard bound to `<root>/.gndli/repo.lock`.
///
/// Acquired once at each public mutating [`JjProjectRepo`] entry point and threaded into internal
/// `*_locked` helpers so single-thread re-entrant deadlocks cannot occur.
pub(crate) struct RepoLockGuard {
    file: File,
}

impl RepoLockGuard {
    /// Acquire the exclusive advisory lock on `<project_root>/.gndli/repo.lock`, refusing
    /// symlinks at either `.gndli` or `repo.lock`.
    pub(crate) fn acquire(project_root: &Path) -> Result<Self, AgentError> {
        let gndli_dir = project_root.join(".gndli");
        reject_symlink(&gndli_dir, "lock inside")?;
        let resolved_dir = crate::sandbox::ensure_dir_no_symlink(&gndli_dir, "vcs lock")?;
        let lock_path = resolved_dir.join("repo.lock");
        reject_symlink(&lock_path, "open lock file")?;
        let mut oo = OpenOptions::new();
        oo.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            oo.mode(0o600);
        }
        let file = oo.open(&lock_path)?;
        if !file.metadata()?.is_file() {
            return Err(vcs_err(format!(
                "repo lock `{}` is not a regular file",
                lock_path.display()
            )));
        }
        file.lock()?;
        Ok(Self { file })
    }
}

impl Drop for RepoLockGuard {
    fn drop(&mut self) {
        if let Err(err) = self.file.unlock() {
            tracing::warn!("failed to unlock .gndli/repo.lock: {err}");
        }
    }
}

/// Exclusively created (`create_new(true)`) sibling temporary file and its path.
pub(crate) struct ExclusiveTempFile {
    pub(crate) file: File,
    pub(crate) path: PathBuf,
}

/// Exclusively create a new private (`0o600` on Unix) temporary file inside `parent`, refusing a
/// symlinked `parent` directory.
pub(crate) fn create_temp_file_exclusive(
    parent: &Path,
    stem: &str,
) -> Result<ExclusiveTempFile, AgentError> {
    reject_symlink(parent, "create temp file inside")?;
    let resolved_parent = crate::sandbox::ensure_dir_no_symlink(parent, "vcs temp")?;
    let pid = std::process::id();
    for attempt in 0..4_096u32 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = resolved_parent.join(format!(".{stem}.gndli-tmp-{pid}-{seq}-{attempt}"));
        let mut oo = OpenOptions::new();
        oo.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            oo.mode(0o600);
        }
        match oo.open(&cand) {
            Ok(file) => return Ok(ExclusiveTempFile { file, path: cand }),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(AgentError::Io(err)),
        }
    }
    Err(vcs_err(format!(
        "exhausted temp file names in `{}`",
        parent.display()
    )))
}

/// Create parent directories if needed and atomically write `bytes` to `path` via an exclusive
/// (`create_new(true)`) sibling temp file, `sync_data()`, and `rename()` without fsyncing the
/// parent directory (callers writing many files in one directory should invoke
/// [`sync_dir_best_effort`] once per unique parent afterward).
///
/// Refuses to overwrite an existing symlink at `path`.
pub(crate) fn atomic_write_file_no_dir_sync(
    path: &Path,
    bytes: &[u8],
) -> Result<PathBuf, AgentError> {
    reject_symlink(path, "overwrite")?;
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let stem = path.file_name().and_then(|s| s.to_str()).unwrap_or("gndli");
    let mut tmp = create_temp_file_exclusive(&parent, stem)?;
    let mut guard = TempPathGuard::file(tmp.path.clone());
    tmp.file.write_all(bytes)?;
    tmp.file.sync_data()?;
    drop(tmp.file);
    fs::rename(&tmp.path, path)?;
    guard.disarm();
    Ok(parent)
}

/// Create parent directories if needed and atomically write `bytes` to `path` via an exclusive
/// (`create_new(true)`) sibling temp file, `sync_data()`, `rename()`, and parent dir `sync_all()`.
///
/// Refuses to overwrite an existing symlink at `path`.
pub(crate) fn atomic_write_file(path: &Path, bytes: &[u8]) -> Result<(), AgentError> {
    let parent = atomic_write_file_no_dir_sync(path, bytes)?;
    sync_dir_best_effort(&parent)
}

/// Call `sync_all()` on `dir`, ignoring only `InvalidInput`/`Unsupported` (e.g., some tmpfs).
pub(crate) fn sync_dir_best_effort(dir: &Path) -> Result<(), AgentError> {
    let f = File::open(dir)?;
    match f.sync_all() {
        Ok(()) => Ok(()),
        Err(err) if matches!(err.kind(), ErrorKind::InvalidInput | ErrorKind::Unsupported) => {
            Ok(())
        }
        Err(err) => Err(AgentError::Io(err)),
    }
}

/// Read a regular, non-symlink file bounded by `max_bytes`.
pub(crate) fn read_file_bounded(path: &Path, max_bytes: u64) -> Result<Vec<u8>, AgentError> {
    let lmeta = fs::symlink_metadata(path)?;
    if lmeta.file_type().is_symlink() || !lmeta.is_file() {
        return Err(vcs_err(format!(
            "`{}` must be a regular non-symlink file",
            path.display()
        )));
    }
    let file = File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(vcs_err(format!(
            "`{}` is not a regular file",
            path.display()
        )));
    }
    if meta.len() > max_bytes {
        return Err(vcs_err(format!(
            "`{}` ({} B) exceeds cap of {max_bytes} B",
            path.display(),
            meta.len()
        )));
    }
    let mut buf = Vec::with_capacity((meta.len() as usize).min(64 * 1024));
    let mut limited = file.take(max_bytes.saturating_add(1));
    let _n = limited.read_to_end(&mut buf)?;
    if (buf.len() as u64) > max_bytes {
        return Err(vcs_err(format!(
            "`{}` grew past cap of {max_bytes} B during read",
            path.display()
        )));
    }
    Ok(buf)
}

/// Validate a relative slash-separated tracked path (rejects absolute paths, `..`, backslashes, NUL).
pub(crate) fn is_safe_rel_path(rel: &str) -> bool {
    if rel.is_empty()
        || rel.starts_with('/')
        || rel.contains('\\')
        || rel.contains('\0')
        || rel.ends_with('/')
    {
        return false;
    }
    rel.split('/')
        .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

/// Lowercase hex encoding of a 32-byte digest.
pub(crate) fn hex32(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Parse a 64-character hex string into `[u8; 32]`.
pub(crate) fn parse_hex32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
