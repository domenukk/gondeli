// SPDX-License-Identifier: MIT OR Apache-2.0
//! Crash-safe, `O_NOFOLLOW`-guarded host filesystem helpers for `MEMUSNP1` v4 snapshots.

#![forbid(unsafe_code)]

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::SysError;

static SNAP_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Maximum sibling temp-file creation attempts when resolving `AlreadyExists` collisions.
const MAX_TMP_ATTEMPTS: u32 = 64;

/// Restrictive Unix file mode for newly written snapshot files (may contain guest RAM).
#[cfg(unix)]
const SNAPSHOT_FILE_MODE: u32 = 0o600;

struct SiblingTemp {
    path: PathBuf,
    file: File,
}

#[cfg(unix)]
const fn unix_o_nofollow() -> i32 {
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
        )
    ))]
    {
        0x8000
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        not(any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
        ))
    ))]
    {
        0x2_0000
    }
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
    ))]
    {
        0x0100
    }
    #[cfg(any(target_os = "solaris", target_os = "illumos"))]
    {
        0x2_0000
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "solaris",
        target_os = "illumos",
    )))]
    {
        0
    }
}

#[cfg(unix)]
const fn unix_o_nonblock() -> i32 {
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "mips", target_arch = "mips64")
    ))]
    {
        0x0080
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        not(any(
            target_arch = "mips",
            target_arch = "mips64",
            target_arch = "sparc",
            target_arch = "sparc64",
        ))
    ))]
    {
        0x0800
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "sparc", target_arch = "sparc64")
    ))]
    {
        0x4000
    }
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
    ))]
    {
        0x0004
    }
    #[cfg(any(target_os = "solaris", target_os = "illumos"))]
    {
        0x0080
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "solaris",
        target_os = "illumos",
    )))]
    {
        0
    }
}

fn reject_non_regular_if_exists(path: &Path) -> Result<(), SysError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err(SysError::Snapshot(
                    "MEMUSNP1 output path must be a regular non-symlink file".to_string(),
                ));
            }
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err.into()),
    }
}

fn create_sibling_temp(parent: &Path) -> Result<SiblingTemp, SysError> {
    let pid = std::process::id();
    for _ in 0..MAX_TMP_ATTEMPTS {
        let seq = SNAP_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".gndli-snap-{pid}-{seq}.tmp"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            let flag = unix_o_nofollow();
            if flag != 0 {
                opts.custom_flags(flag);
            }
            opts.mode(SNAPSHOT_FILE_MODE);
        }
        match opts.open(&candidate) {
            Ok(file) => {
                return Ok(SiblingTemp {
                    path: candidate,
                    file,
                });
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err.into()),
        }
    }
    Err(SysError::Snapshot(
        "failed to allocate unique MEMUSNP1 sibling temp file".to_string(),
    ))
}

/// Atomically write `bytes` to `path` via a unique sibling temp file (`create_new(true)` +
/// `O_NOFOLLOW` + `sync_data` + `rename`), rejecting symlinks and non-regular destinations and
/// cleaning up the temp file on any error.
pub(crate) fn write_snapshot_atomic(path: &Path, bytes: &[u8]) -> Result<(), SysError> {
    write_snapshot_stream_atomic(path, |file| {
        file.write_all(bytes)?;
        Ok(())
    })
}

/// Atomically write a streamed snapshot to `path` via a unique sibling temp file
/// (`create_new(true)` + `O_NOFOLLOW` + `sync_data` + `rename`), rejecting symlinks and
/// non-regular destinations and removing the temp file on any error.
pub(crate) fn write_snapshot_stream_atomic<F>(path: &Path, write_fn: F) -> Result<(), SysError>
where
    F: FnOnce(&mut File) -> Result<(), SysError>,
{
    if path.file_name().is_none() {
        return Err(SysError::Snapshot(
            "MEMUSNP1 output path must name a regular file".to_string(),
        ));
    }
    reject_non_regular_if_exists(path)?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut tmp = create_sibling_temp(parent)?;
    let write_res = (|| -> Result<(), SysError> {
        write_fn(&mut tmp.file)?;
        tmp.file.sync_data()?;
        Ok(())
    })();
    drop(tmp.file);
    if let Err(err) = write_res {
        let _rm = fs::remove_file(&tmp.path);
        return Err(err);
    }
    if let Err(err) = reject_non_regular_if_exists(path) {
        let _rm = fs::remove_file(&tmp.path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp.path, path) {
        let _rm = fs::remove_file(&tmp.path);
        return Err(err.into());
    }
    Ok(())
}

/// Open `path` read-only with `O_NOFOLLOW | O_NONBLOCK` on Unix (preventing symlink traversal and
/// blocking on a swapped-in FIFO) after verifying it is a regular non-symlink file.
pub(crate) fn open_snapshot_readonly(path: &Path) -> Result<File, SysError> {
    let sym = fs::symlink_metadata(path)?;
    if sym.file_type().is_symlink() || !sym.file_type().is_file() {
        return Err(SysError::Snapshot(
            "MEMUSNP1 path must be a regular non-symlink file".to_string(),
        ));
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let flags = unix_o_nofollow() | unix_o_nonblock();
        if flags != 0 {
            opts.custom_flags(flags);
        }
    }
    let file = opts.open(path)?;
    if !file.metadata()?.file_type().is_file() {
        return Err(SysError::Snapshot(
            "MEMUSNP1 path is not a regular file".to_string(),
        ));
    }
    Ok(file)
}
