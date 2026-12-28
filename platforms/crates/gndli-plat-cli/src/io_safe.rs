// SPDX-License-Identifier: MIT OR Apache-2.0
//! Symlink-rejecting, size-bounded filesystem helpers for ROM reads and PPM writes.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::CliError;

/// Maximum ROM file size accepted from disk (128 MiB).
pub const MAX_ROM_FILE_BYTES: u64 = 128 * 1024 * 1024;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

fn ensure_parent_not_symlink(path: &Path) -> Result<PathBuf, CliError> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let meta = fs::symlink_metadata(&parent).map_err(|err| {
        CliError::new(format!(
            "cannot inspect parent directory `{}`: {err}",
            parent.display()
        ))
    })?;
    if meta.file_type().is_symlink() {
        return Err(CliError::new(format!(
            "refusing symlink parent directory `{}`",
            parent.display()
        )));
    }
    if !meta.file_type().is_dir() {
        return Err(CliError::new(format!(
            "parent path `{}` is not a directory",
            parent.display()
        )));
    }
    Ok(parent)
}

/// Reads a ROM file after rejecting symlinks, non-regular files, empty files, and files
/// exceeding [`MAX_ROM_FILE_BYTES`].
pub fn read_rom_safe(path: &Path) -> Result<Vec<u8>, CliError> {
    let _parent = ensure_parent_not_symlink(path)?;
    let meta = fs::symlink_metadata(path)
        .map_err(|err| CliError::new(format!("cannot inspect ROM `{}`: {err}", path.display())))?;
    if meta.file_type().is_symlink() {
        return Err(CliError::new(format!(
            "refusing symlink ROM path `{}`",
            path.display()
        )));
    }
    if !meta.file_type().is_file() {
        return Err(CliError::new(format!(
            "ROM path `{}` is not a regular file",
            path.display()
        )));
    }
    if meta.len() == 0 {
        return Err(CliError::new(format!(
            "ROM file `{}` is empty",
            path.display()
        )));
    }
    if meta.len() > MAX_ROM_FILE_BYTES {
        return Err(CliError::new(format!(
            "ROM file `{}` exceeds {MAX_ROM_FILE_BYTES}-byte cap ({} bytes)",
            path.display(),
            meta.len()
        )));
    }

    let file = File::open(path)
        .map_err(|err| CliError::new(format!("cannot open ROM `{}`: {err}", path.display())))?;
    let opened_meta = file.metadata().map_err(|err| {
        CliError::new(format!(
            "cannot stat opened ROM `{}`: {err}",
            path.display()
        ))
    })?;
    if !opened_meta.file_type().is_file() {
        return Err(CliError::new(format!(
            "ROM path `{}` is not a regular file",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if opened_meta.dev() != meta.dev() || opened_meta.ino() != meta.ino() {
            return Err(CliError::new(format!(
                "ROM path `{}` changed while opening",
                path.display()
            )));
        }
    }

    let cap = (opened_meta.len().min(MAX_ROM_FILE_BYTES)) as usize;
    let mut buf = Vec::with_capacity(cap);
    let mut bounded = file.take(MAX_ROM_FILE_BYTES + 1);
    bounded
        .read_to_end(&mut buf)
        .map_err(|err| CliError::new(format!("failed reading ROM `{}`: {err}", path.display())))?;
    if buf.is_empty() {
        return Err(CliError::new(format!(
            "ROM file `{}` is empty",
            path.display()
        )));
    }
    if (buf.len() as u64) > MAX_ROM_FILE_BYTES {
        return Err(CliError::new(format!(
            "ROM file `{}` exceeds {MAX_ROM_FILE_BYTES}-byte cap",
            path.display()
        )));
    }
    Ok(buf)
}

fn check_dest_not_symlink(path: &Path) -> Result<(), CliError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(CliError::new(format!(
                    "refusing symlink output path `{}`",
                    path.display()
                )));
            }
            if !meta.file_type().is_file() {
                return Err(CliError::new(format!(
                    "output path `{}` exists and is not a regular file",
                    path.display()
                )));
            }
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(CliError::new(format!(
            "cannot inspect output path `{}`: {err}",
            path.display()
        ))),
    }
}

/// Atomically writes `bytes` to `path` via a `create_new` sibling temporary file,
/// rejecting symlinks at `path` or its parent directory.
pub(crate) fn write_bytes_atomic_no_symlink(path: &Path, bytes: &[u8]) -> Result<(), CliError> {
    if path.as_os_str().is_empty() {
        return Err(CliError::new("output path must not be empty"));
    }
    let parent = ensure_parent_not_symlink(path)?;
    check_dest_not_symlink(path)?;

    let pid = std::process::id();
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".gndli-plat-cli-{pid}-{seq}.tmp"));

    let mut tmp = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .map_err(|err| {
            CliError::new(format!(
                "cannot create temporary output `{}`: {err}",
                tmp_path.display()
            ))
        })?;

    if let Err(err) = tmp.write_all(bytes).and_then(|()| tmp.flush()) {
        drop(tmp);
        let _removed = fs::remove_file(&tmp_path);
        return Err(CliError::new(format!(
            "failed writing `{}`: {err}",
            tmp_path.display()
        )));
    }
    drop(tmp);

    if let Err(err) = check_dest_not_symlink(path) {
        let _removed = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        let _removed = fs::remove_file(&tmp_path);
        return Err(CliError::new(format!(
            "failed moving `{}` into `{}`: {err}",
            tmp_path.display(),
            path.display()
        )));
    }
    Ok(())
}
