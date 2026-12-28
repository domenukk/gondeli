//! Deterministic per-target port isolation (`18100..=18899`), atomic on-disk session
//! registry (`SessionRegistry`), and RAII mid-flight active-program guard (`ActiveProgramGuard`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::AgentError;

/// Inclusive lower bound of the deterministic per-target loopback port range.
pub const TARGET_PORT_START: u16 = 18_100;

/// Inclusive upper bound of the deterministic per-target loopback port range.
pub const TARGET_PORT_END: u16 = 18_899;

/// Total number of ports in [`TARGET_PORT_START`]..=[`TARGET_PORT_END`] (`800`).
pub const TARGET_PORT_SPAN: u16 = TARGET_PORT_END - TARGET_PORT_START + 1;

/// Maximum serialized size accepted when reading a [`SessionRegistry`] JSON file (`16 MiB`).
pub const MAX_REGISTRY_BYTES: usize = 16 * 1024 * 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(not(target_arch = "wasm32"))]
static INPROC_REGISTRY_LOCK: Mutex<()> = Mutex::new(());

#[cfg(not(target_arch = "wasm32"))]
struct RegistryLockGuard<'a> {
    _file: fs::File,
    _inproc: std::sync::MutexGuard<'a, ()>,
}

#[cfg(target_arch = "wasm32")]
struct RegistryLockGuard;

/// Map `target_id` deterministically into `18100..=18899` using BLAKE3.
#[must_use]
pub fn deterministic_target_port(target_id: &str) -> u16 {
    let mut h = blake3::Hasher::new();
    let _u1 = h.update(b"gndli::target_port::v1\0");
    let _u2 = h.update(target_id.as_bytes());
    let bytes = h.finalize();
    let raw = u16::from_le_bytes([bytes.as_bytes()[0], bytes.as_bytes()[1]]);
    TARGET_PORT_START + (raw % TARGET_PORT_SPAN)
}

/// Allocate a deterministic port in `18100..=18899` not present in `used` via linear probing.
pub fn allocate_unique_port(target_id: &str, used: &BTreeSet<u16>) -> Result<u16, AgentError> {
    let start = deterministic_target_port(target_id) - TARGET_PORT_START;
    for offset in 0..TARGET_PORT_SPAN {
        let cand = TARGET_PORT_START + ((start + offset) % TARGET_PORT_SPAN);
        if !used.contains(&cand) {
            return Ok(cand);
        }
    }
    Err(AgentError::InvalidArgument(format!(
        "no free target port in {TARGET_PORT_START}..={TARGET_PORT_END}"
    )))
}

/// Single persisted target-daemon record inside [`SessionRegistry`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRegistryEntry {
    /// Target identifier (unique key).
    pub target_id: String,
    /// Assigned loopback port inside `18100..=18899` (or explicit override).
    pub port: u16,
    /// Owning OS process ID.
    pub pid: u32,
    /// Optional binary path associated with this daemon.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_path: Option<String>,
    /// Optional current `ProgramDb` revision sequence number.
    #[serde(default)]
    pub revision: u64,
    /// Unix timestamp (seconds) when the entry was registered.
    pub started_unix_secs: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct RegistryFile {
    version: u32,
    entries: BTreeMap<String, SessionRegistryEntry>,
}

/// Atomic, symlink-safe on-disk JSON registry of active per-target sessions/daemons.
#[derive(Clone, Debug)]
pub struct SessionRegistry {
    path: PathBuf,
}

impl SessionRegistry {
    /// Create a registry handle backed by `path` (does not touch disk until `load`/`register`).
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Borrow the backing file path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load all entries (returns empty map when `self.path` does not exist; rejects symlinks).
    pub fn list(&self) -> Result<BTreeMap<String, SessionRegistryEntry>, AgentError> {
        Ok(self.read_file()?.entries)
    }

    /// Look up one entry by `target_id`.
    pub fn get(&self, target_id: &str) -> Result<Option<SessionRegistryEntry>, AgentError> {
        Ok(self.read_file()?.entries.remove(target_id))
    }

    /// Atomically register or replace `entry` via sibling-temp write + `fs::rename`.
    pub fn register(
        &self,
        entry: SessionRegistryEntry,
    ) -> Result<SessionRegistryEntry, AgentError> {
        if entry.target_id.trim().is_empty() {
            return Err(AgentError::InvalidArgument(
                "session registry `target_id` must not be empty".to_string(),
            ));
        }
        let _lock = self.lock_registry(true)?;
        let mut file = self.read_file()?;
        let _prev = file.entries.insert(entry.target_id.clone(), entry.clone());
        self.write_file_atomic(&file)?;
        Ok(entry)
    }

    /// Atomically allocate a free port in `18100..=18899` and register `target_id`.
    pub fn register_auto_port(
        &self,
        target_id: &str,
        pid: u32,
        binary_path: Option<String>,
        revision: u64,
    ) -> Result<SessionRegistryEntry, AgentError> {
        if target_id.trim().is_empty() {
            return Err(AgentError::InvalidArgument(
                "session registry `target_id` must not be empty".to_string(),
            ));
        }
        let _lock = self.lock_registry(true)?;
        let mut file = self.read_file()?;
        let used: BTreeSet<u16> = file
            .entries
            .iter()
            .filter(|(k, _)| k.as_str() != target_id)
            .map(|(_, v)| v.port)
            .collect();
        let port = allocate_unique_port(target_id, &used)?;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let entry = SessionRegistryEntry {
            target_id: target_id.to_string(),
            port,
            pid,
            binary_path,
            revision,
            started_unix_secs: now,
        };
        let _prev = file.entries.insert(target_id.to_string(), entry.clone());
        self.write_file_atomic(&file)?;
        Ok(entry)
    }

    /// Atomically remove `target_id` from the registry, returning `true` if present.
    pub fn unregister(&self, target_id: &str) -> Result<bool, AgentError> {
        let _lock = self.lock_registry(true)?;
        let mut file = self.read_file()?;
        let removed = file.entries.remove(target_id).is_some();
        if removed {
            self.write_file_atomic(&file)?;
        }
        Ok(removed)
    }

    /// Remove entries whose `started_unix_secs < min_unix_secs`, returning the removed count.
    pub fn prune_older_than(&self, min_unix_secs: u64) -> Result<usize, AgentError> {
        let _lock = self.lock_registry(true)?;
        let mut file = self.read_file()?;
        let before = file.entries.len();
        file.entries
            .retain(|_, v| v.started_unix_secs >= min_unix_secs);
        let removed = before.saturating_sub(file.entries.len());
        if removed > 0 {
            self.write_file_atomic(&file)?;
        }
        Ok(removed)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn lock_registry(&self, exclusive: bool) -> Result<RegistryLockGuard<'_>, AgentError> {
        let inproc = INPROC_REGISTRY_LOCK
            .lock()
            .map_err(|err| AgentError::LockPoisoned(err.to_string()))?;
        let _validated = crate::sandbox::validate_no_symlink_path(&self.path, false).map_err(
            |err| match err {
                crate::sandbox::NoSymlinkPathError::Symlink(p) => {
                    AgentError::InvalidArgument(format!(
                        "refusing to lock symlink session registry `{}`",
                        p.display()
                    ))
                }
                crate::sandbox::NoSymlinkPathError::ParentAfterMissing(p) => {
                    AgentError::InvalidArgument(format!(
                        "refusing `..` after missing component in session registry `{}`",
                        p.display()
                    ))
                }
                crate::sandbox::NoSymlinkPathError::NotADirectory(p) => {
                    AgentError::InvalidArgument(format!(
                        "non-directory ancestor `{}` in session registry `{}`",
                        p.display(),
                        self.path.display()
                    ))
                }
                crate::sandbox::NoSymlinkPathError::Io(io_err) => AgentError::Io(io_err),
            },
        )?;
        let parent = self
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let resolved_parent =
            crate::sandbox::ensure_dir_no_symlink(parent, "session registry lock")?;
        let file_name = self.path.file_name().ok_or_else(|| {
            AgentError::InvalidArgument(format!(
                "session registry `{}` has no file name",
                self.path.display()
            ))
        })?;
        let mut lock_os = file_name.to_os_string();
        lock_os.push(".lock");
        let lock_path = resolved_parent.join(lock_os);
        if let Ok(meta) = fs::symlink_metadata(&lock_path)
            && meta.file_type().is_symlink()
        {
            return Err(AgentError::InvalidArgument(format!(
                "refusing to lock symlink session registry lockfile `{}`",
                lock_path.display()
            )));
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)?;
        if !file.metadata()?.is_file() {
            return Err(AgentError::InvalidArgument(format!(
                "session registry lockfile `{}` is not a regular file",
                lock_path.display()
            )));
        }
        if exclusive {
            file.lock()?;
        } else {
            file.lock_shared()?;
        }
        Ok(RegistryLockGuard {
            _file: file,
            _inproc: inproc,
        })
    }

    #[cfg(target_arch = "wasm32")]
    fn lock_registry(&self, _exclusive: bool) -> Result<RegistryLockGuard, AgentError> {
        Ok(RegistryLockGuard)
    }

    fn read_file(&self) -> Result<RegistryFile, AgentError> {
        match fs::symlink_metadata(&self.path) {
            Ok(meta) => {
                if !meta.file_type().is_file() {
                    return Err(AgentError::InvalidArgument(format!(
                        "session registry `{}` is not a regular file",
                        self.path.display()
                    )));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(RegistryFile {
                    version: 1,
                    entries: BTreeMap::new(),
                });
            }
            Err(err) => return Err(AgentError::Io(err)),
        }
        let raw = crate::session::read_regular_file_bounded_checked(
            &self.path,
            MAX_REGISTRY_BYTES,
            crate::sandbox::SandboxMode::Secure,
        )?;
        let parsed: RegistryFile = serde_json::from_slice(&raw)?;
        if parsed.version != 1 {
            return Err(AgentError::InvalidArgument(format!(
                "unsupported session registry version {}",
                parsed.version
            )));
        }
        Ok(parsed)
    }

    fn write_file_atomic(&self, file: &RegistryFile) -> Result<(), AgentError> {
        let _validated = crate::sandbox::validate_no_symlink_path(&self.path, false).map_err(
            |err| match err {
                crate::sandbox::NoSymlinkPathError::Symlink(p) => {
                    AgentError::InvalidArgument(format!(
                        "refusing to write symlink session registry `{}`",
                        p.display()
                    ))
                }
                crate::sandbox::NoSymlinkPathError::ParentAfterMissing(p) => {
                    AgentError::InvalidArgument(format!(
                        "refusing `..` after missing component in session registry `{}`",
                        p.display()
                    ))
                }
                crate::sandbox::NoSymlinkPathError::NotADirectory(p) => {
                    AgentError::InvalidArgument(format!(
                        "non-directory ancestor `{}` in session registry `{}`",
                        p.display(),
                        self.path.display()
                    ))
                }
                crate::sandbox::NoSymlinkPathError::Io(io_err) => AgentError::Io(io_err),
            },
        )?;
        let clean_path: PathBuf = self.path.components().collect();
        if let Ok(meta) = fs::symlink_metadata(&clean_path)
            && meta.file_type().is_symlink()
        {
            return Err(AgentError::InvalidArgument(format!(
                "refusing to write symlink session registry `{}`",
                self.path.display()
            )));
        }
        let parent = self
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let resolved_parent = crate::sandbox::ensure_dir_no_symlink(parent, "session registry")?;
        let file_name = self.path.file_name().ok_or_else(|| {
            AgentError::InvalidArgument(format!(
                "session registry `{}` has no file name",
                self.path.display()
            ))
        })?;
        let resolved_target = resolved_parent.join(file_name);
        let bytes = serde_json::to_vec_pretty(file)?;
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        let mut tmp_opt: Option<(PathBuf, fs::File)> = None;
        for _attempt in 0..64 {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let cand = resolved_parent.join(format!(
                ".gndli-reg-{}-{seq}-{nanos}.tmp",
                std::process::id()
            ));
            match OpenOptions::new().write(true).create_new(true).open(&cand) {
                Ok(f) => {
                    tmp_opt = Some((cand, f));
                    break;
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(AgentError::Io(err)),
            }
        }
        let (tmp, tmp_file) = tmp_opt.ok_or_else(|| {
            AgentError::InvalidArgument(
                "failed to create exclusive temporary session registry file".to_string(),
            )
        })?;
        let write_res = {
            let mut writer = tmp_file;
            writer.write_all(&bytes).and_then(|()| writer.flush())
        };
        if let Err(err) = write_res {
            let _rm = fs::remove_file(&tmp);
            return Err(AgentError::Io(err));
        }
        if let Ok(meta) = fs::symlink_metadata(&resolved_target)
            && meta.file_type().is_symlink()
        {
            let _rm = fs::remove_file(&tmp);
            return Err(AgentError::InvalidArgument(format!(
                "refusing to write symlink session registry `{}`",
                self.path.display()
            )));
        }
        if let Err(err) = fs::rename(&tmp, &resolved_target) {
            let _rm = fs::remove_file(&tmp);
            return Err(AgentError::Io(err));
        }
        Ok(())
    }
}

/// Shared counter tracking active in-flight operations on a [`crate::ProjectSession`].
#[derive(Clone, Debug, Default)]
pub struct InFlightCounter {
    count: Arc<AtomicUsize>,
}

impl InFlightCounter {
    /// Create a zero-initialized counter.
    #[must_use]
    pub fn new() -> Self {
        Self {
            count: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Increment the counter and return an RAII [`ActiveProgramGuard`].
    #[must_use]
    pub fn acquire(&self) -> ActiveProgramGuard {
        let _prev = self.count.fetch_add(1, Ordering::AcqRel);
        ActiveProgramGuard {
            count: Arc::clone(&self.count),
        }
    }

    /// Return the current number of active guards.
    #[must_use]
    pub fn active(&self) -> usize {
        self.count.load(Ordering::Acquire)
    }

    /// Return `Err` if any [`ActiveProgramGuard`] is currently held.
    pub fn ensure_idle(&self, action: &str) -> Result<(), AgentError> {
        let n = self.active();
        if n > 0 {
            return Err(AgentError::InvalidArgument(format!(
                "cannot {action} while {n} active-program operation(s) are in flight"
            )));
        }
        Ok(())
    }
}

/// RAII guard preventing active-program switching, removal, or reload while an operation runs.
#[derive(Debug)]
pub struct ActiveProgramGuard {
    count: Arc<AtomicUsize>,
}

impl Drop for ActiveProgramGuard {
    fn drop(&mut self) {
        let _prev = self.count.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_port_and_registry_and_guard() {
        let p1 = deterministic_target_port("ap-bl31");
        let p2 = deterministic_target_port("ap-bl31");
        assert_eq!(p1, p2);
        assert!((TARGET_PORT_START..=TARGET_PORT_END).contains(&p1));

        let mut used = BTreeSet::new();
        let _i = used.insert(p1);
        let p_alt = allocate_unique_port("ap-bl31", &used).unwrap();
        assert_ne!(p_alt, p1);
        assert!((TARGET_PORT_START..=TARGET_PORT_END).contains(&p_alt));

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("gndli_reg_{}_{nanos}", std::process::id()));
        let reg = SessionRegistry::new(dir.join("sessions.json"));
        assert!(reg.list().unwrap().is_empty());
        let e1 = reg
            .register_auto_port("t1", 100, Some("/a".into()), 1)
            .unwrap();
        let e2 = reg.register_auto_port("t2", 101, None, 2).unwrap();
        assert_eq!(reg.list().unwrap().len(), 2);
        assert_ne!(e1.port, e2.port);
        assert!(reg.unregister("t1").unwrap());
        assert_eq!(reg.list().unwrap().len(), 1);
        fs::remove_dir_all(&dir).unwrap();

        let ctr = InFlightCounter::new();
        assert!(ctr.ensure_idle("reload").is_ok());
        {
            let _g = ctr.acquire();
            assert_eq!(ctr.active(), 1);
            assert!(ctr.ensure_idle("reload").is_err());
        }
        assert!(ctr.ensure_idle("reload").is_ok());
    }
}
