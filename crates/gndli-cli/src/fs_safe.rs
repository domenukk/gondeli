// SPDX-License-Identifier: MIT OR Apache-2.0
//! Safe, `O_NOFOLLOW`-guarded, atomic filesystem helpers (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_agent::sandbox::{NoSymlinkPathError, NoSymlinkPolicy, validate_no_symlink_path_with};

use crate::error::CliError;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
const fn o_nofollow_flag() -> i32 {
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
        0x20000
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
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
    )))]
    {
        0
    }
}

#[cfg(unix)]
const fn o_directory_flag() -> i32 {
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
        const O_DIRECTORY_LINUX_ARM_PPC: i32 = 0x4000;
        O_DIRECTORY_LINUX_ARM_PPC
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
        const O_DIRECTORY_LINUX_GENERIC: i32 = 0x10000;
        O_DIRECTORY_LINUX_GENERIC
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        const O_DIRECTORY_DARWIN: i32 = 0x0010_0000;
        O_DIRECTORY_DARWIN
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
    )))]
    {
        0
    }
}

#[cfg(unix)]
fn apply_nofollow(opts: &mut OpenOptions) -> &mut OpenOptions {
    use std::os::unix::fs::OpenOptionsExt;
    let flag = o_nofollow_flag();
    if flag != 0 {
        opts.custom_flags(flag);
    }
    opts
}

#[cfg(not(unix))]
fn apply_nofollow(opts: &mut OpenOptions) -> &mut OpenOptions {
    opts
}

/// Strip trailing path separators (and redundant `.` segments) so `fs::symlink_metadata` inspects
/// the symlink itself rather than dereferencing `link/` on Linux.
pub(crate) fn strip_trailing_seps(path: &Path) -> PathBuf {
    path.components().collect()
}

/// Return an error if `path` exists as a symbolic link (including dangling symlinks and paths
/// carrying a trailing `/`).
pub(crate) fn reject_symlink_if_exists(path: &Path) -> Result<(), CliError> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    let clean = strip_trailing_seps(path);
    match fs::symlink_metadata(&clean) {
        Ok(m) if m.file_type().is_symlink() => Err(CliError::runtime(format!(
            "sandbox violation: refusing to follow symlink `{}`",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(CliError::Io(err)),
    }
}

fn map_no_symlink_err(err: NoSymlinkPathError) -> CliError {
    match err {
        NoSymlinkPathError::Symlink(p) => CliError::runtime(format!(
            "sandbox violation: refusing to traverse symlink `{}`",
            p.display()
        )),
        NoSymlinkPathError::ParentAfterMissing(p) => CliError::runtime(format!(
            "sandbox violation: refusing `..` after missing component in `{}`",
            p.display()
        )),
        NoSymlinkPathError::NotADirectory(p) => CliError::runtime(format!(
            "sandbox violation: `{}` is not a regular directory",
            p.display()
        )),
        NoSymlinkPathError::Io(io_err) => CliError::Io(io_err),
    }
}

fn reject_symlink_ancestors_with(
    path: &Path,
    base_cwd: Option<&Path>,
    policy: NoSymlinkPolicy<'_>,
) -> Result<(), CliError> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    let _validated =
        validate_no_symlink_path_with(path, base_cwd, policy).map_err(map_no_symlink_err)?;
    Ok(())
}

/// Return an error if `path` or any existing ancestor component of `path` is an untrusted
/// symbolic link, if a non-directory appears before the final component, or if `..` follows a
/// non-existent component (preventing `<missing>/../<symlink>/...` escapes).
///
/// Platform policy (shared with `gndli_agent::sandbox::NoSymlinkPolicy::os_default`):
/// - **macOS:** tolerates strictly `/tmp`, `/var`, and `/etc` as **ancestor** components when
///   `read_link` matches `private/<name>` or `/private/<name>` and both `/private` and
///   `/private/<name>` are real non-symlink directories (never as a leaf in this check, and never
///   as a writable leaf file).
/// - **Linux and other OSes:** no root symlinks are exempted; relative paths are anchored via
///   `std::env::current_dir()` (the kernel-resolved physical path), and `TMPDIR` / user-created
///   symlinked ancestors remain strictly rejected.
pub(crate) fn reject_symlink_ancestors(path: &Path) -> Result<(), CliError> {
    reject_symlink_ancestors_with(path, None, NoSymlinkPolicy::os_default(false))
}

/// Return an error if `path` already exists and is a symlink, directory, or non-regular file
/// (e.g. FIFO/socket/device).
pub(crate) fn reject_non_regular_dest_if_exists(path: &Path) -> Result<(), CliError> {
    let clean = strip_trailing_seps(path);
    match fs::symlink_metadata(&clean) {
        Ok(m) if m.file_type().is_symlink() => Err(CliError::runtime(format!(
            "sandbox violation: refusing to follow symlink `{}`",
            path.display()
        ))),
        Ok(m) if m.is_dir() => Err(CliError::runtime(format!(
            "refusing to overwrite directory `{}` with file output",
            path.display()
        ))),
        Ok(m) if !m.is_file() => Err(CliError::runtime(format!(
            "refusing to overwrite non-regular file `{}`",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(CliError::Io(err)),
    }
}

/// Open an existing regular file read-only without following a final symlink (`O_NOFOLLOW`).
pub(crate) fn open_regular_nofollow(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    let file = apply_nofollow(&mut opts).open(path)?;
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("`{}` is not a regular file", path.display()),
        ));
    }
    Ok(file)
}

/// Open or create a regular file for appending without following a final symlink.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn open_append_nofollow(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    let file = apply_nofollow(&mut opts).open(path)?;
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("`{}` is not a regular file", path.display()),
        ));
    }
    Ok(file)
}

/// Truncate an existing regular file to `len` bytes without following a final symlink.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn truncate_regular_nofollow(path: &Path, len: u64) -> io::Result<()> {
    let mut opts = OpenOptions::new();
    opts.write(true);
    let file = apply_nofollow(&mut opts).open(path)?;
    if !file.metadata()?.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("`{}` is not a regular file", path.display()),
        ));
    }
    file.set_len(len)?;
    file.sync_all()
}

fn verify_real_dir_nofollow(dir: &Path, display_path: &Path) -> Result<(), CliError> {
    let meta = fs::symlink_metadata(dir)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(CliError::runtime(format!(
            "sandbox violation: `{}` is not a regular directory",
            display_path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut opts = OpenOptions::new();
        opts.read(true);
        let flags = o_nofollow_flag() | o_directory_flag();
        if flags != 0 {
            opts.custom_flags(flags);
        }
        let handle = opts.open(dir).map_err(|err| {
            let is_sym = fs::symlink_metadata(dir).is_ok_and(|m| m.file_type().is_symlink());
            if is_sym || err.kind() == io::ErrorKind::NotADirectory {
                CliError::runtime(format!(
                    "sandbox violation: `{}` is not a regular directory",
                    display_path.display()
                ))
            } else {
                CliError::Io(err)
            }
        })?;
        if !handle.metadata()?.file_type().is_dir() {
            return Err(CliError::runtime(format!(
                "sandbox violation: `{}` is not a regular directory",
                display_path.display()
            )));
        }
    }
    Ok(())
}

fn ensure_dir_no_symlink_with(
    path: &Path,
    base_cwd: Option<&Path>,
    policy: NoSymlinkPolicy<'_>,
) -> Result<(), CliError> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    let clean = strip_trailing_seps(path);
    if clean.as_os_str().is_empty() {
        return Ok(());
    }
    let validated =
        validate_no_symlink_path_with(&clean, base_cwd, policy).map_err(map_no_symlink_err)?;
    let mut step = validated.existing;
    if step.as_os_str().is_empty() {
        return Ok(());
    }
    verify_real_dir_nofollow(&step, path)?;
    for seg in &validated.missing {
        step.push(seg);
        match fs::create_dir(&step) {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(CliError::Io(err)),
        }
        verify_real_dir_nofollow(&step, path)?;
    }
    let post_policy = NoSymlinkPolicy {
        allow_trusted_leaf: false,
        ..policy
    };
    let _post =
        validate_no_symlink_path_with(&step, None, post_policy).map_err(map_no_symlink_err)?;
    Ok(())
}

/// Create directory `path` (and missing ancestors) step-by-step after verifying neither `path` nor
/// any existing ancestor component is an untrusted symlink and no `..` follows a missing component
/// (so zero directories are created on `<missing>/../<symlink>/<target>`).
///
/// Permits a verified macOS OS root symlink (`/tmp`, `/var`, `/etc` -> `/private/<name>`) as the
/// directory itself (e.g. parent of `/tmp/out.bin`) and verifies the resolved real directory with
/// `O_NOFOLLOW | O_DIRECTORY` on Unix.
pub(crate) fn ensure_dir_no_symlink(path: &Path) -> Result<(), CliError> {
    ensure_dir_no_symlink_with(path, None, NoSymlinkPolicy::os_default(true))
}

/// Create a fresh owner-only directory (`0o700` on Unix) at `path`.
pub(crate) fn create_dir_private(path: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)
}

fn create_unique_sibling_tmp(
    parent: &Path,
    prefix: &str,
    create_mode: u32,
) -> Result<(PathBuf, File), CliError> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let pid = std::process::id();
    for attempt in 0u32..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = parent.join(format!(".{prefix}-{pid}-{nanos}-{seq}-{attempt}"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(create_mode & 0o0777);
        }
        #[cfg(not(unix))]
        let _unused_mode = create_mode;
        match apply_nofollow(&mut opts).open(&cand) {
            Ok(file) => return Ok((cand, file)),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(CliError::Io(err)),
        }
    }
    Err(CliError::runtime(
        "failed to allocate unique sibling temp file for atomic write",
    ))
}

fn apply_sanitized_mode(file: &File, mode: u32) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(fs::Permissions::from_mode(mode & 0o0777))?;
    }
    #[cfg(not(unix))]
    {
        let _unused = (file, mode);
    }
    Ok(())
}

/// Atomically write `bytes` to `path` via a unique sibling temp file (`create_new` + `O_NOFOLLOW`),
/// refusing to follow or overwrite a symlink target and preserving `mode & 0o0777` when provided.
pub(crate) fn write_file_atomic_no_symlink_with_mode(
    path: &Path,
    bytes: &[u8],
    mode: Option<u32>,
) -> Result<(), CliError> {
    reject_non_regular_dest_if_exists(path)?;
    reject_symlink_ancestors(path)?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    ensure_dir_no_symlink(parent)?;
    let create_mode = if mode.is_some() { 0o600 } else { 0o666 };
    let (tmp_path, mut file) = create_unique_sibling_tmp(parent, "gndli-tmp", create_mode)?;
    let write_res = (|| -> io::Result<()> {
        file.write_all(bytes)?;
        if let Some(explicit_mode) = mode {
            apply_sanitized_mode(&file, explicit_mode)?;
        }
        file.sync_all()?;
        Ok(())
    })();
    drop(file);
    if let Err(err) = write_res {
        let _rm = fs::remove_file(&tmp_path);
        return Err(CliError::Io(err));
    }
    if let Err(err) = reject_symlink_if_exists(path) {
        let _rm = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _rm = fs::remove_file(&tmp_path);
        return Err(CliError::Io(err));
    }
    Ok(())
}

/// Atomically write `bytes` to `path` (default creation mode `0o666` masked by the process
/// `umask` on Unix), rejecting symlink targets.
pub(crate) fn write_file_atomic_no_symlink(path: &Path, bytes: &[u8]) -> Result<(), CliError> {
    write_file_atomic_no_symlink_with_mode(path, bytes, None)
}

/// Atomically create `path` by streaming bytes through `writer_fn` into a unique sibling temp file
/// (`create_new` + `O_NOFOLLOW`), syncing, verifying `path` is not a symlink, and renaming.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn write_file_atomic_no_symlink_with<F>(
    path: &Path,
    writer_fn: F,
) -> Result<(), CliError>
where
    F: FnOnce(&mut io::BufWriter<&mut File>) -> Result<(), CliError>,
{
    reject_non_regular_dest_if_exists(path)?;
    reject_symlink_ancestors(path)?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    ensure_dir_no_symlink(parent)?;
    let (tmp_path, mut file) = create_unique_sibling_tmp(parent, "gndli-tmp", 0o666)?;
    let write_res = (|| -> Result<(), CliError> {
        {
            let mut buf = io::BufWriter::new(&mut file);
            writer_fn(&mut buf)?;
            buf.flush()?;
        }
        file.sync_all()?;
        Ok(())
    })();
    drop(file);
    if let Err(err) = write_res {
        let _rm = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = reject_symlink_if_exists(path) {
        let _rm = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _rm = fs::remove_file(&tmp_path);
        return Err(CliError::Io(err));
    }
    Ok(())
}

/// Copy a regular non-symlink file `src` to `dst` atomically via a unique sibling temp file,
/// eliminating `symlink_metadata` -> `fs::copy` TOCTOU races and rejecting symlink, directory, or
/// non-regular destinations.
pub(crate) fn copy_regular_atomic_no_symlink(src: &Path, dst: &Path) -> Result<(), CliError> {
    copy_regular_atomic_inner(src, dst, None)
}

/// Expected byte length and BLAKE3 digest verified on the staged temp file before atomic rename.
pub(crate) struct ExpectedFileDigest<'a> {
    pub(crate) len: u64,
    pub(crate) blake3: &'a [u8; 32],
}

/// Copy a regular non-symlink file `src` to `dst` atomically, verifying `expected` length and
/// BLAKE3 digest on the streamed bytes **before** renaming the sibling temp file into `dst` (so a
/// mismatched/concurrently-modified source never leaves an unverified file at `dst`).
pub(crate) fn copy_regular_atomic_no_symlink_verified(
    src: &Path,
    dst: &Path,
    expected: ExpectedFileDigest<'_>,
) -> Result<(), CliError> {
    copy_regular_atomic_inner(src, dst, Some(expected))
}

fn copy_regular_atomic_inner(
    src: &Path,
    dst: &Path,
    expected: Option<ExpectedFileDigest<'_>>,
) -> Result<(), CliError> {
    reject_non_regular_dest_if_exists(dst)?;
    reject_symlink_ancestors(dst)?;
    let mut reader = open_regular_nofollow(src)?;
    let src_mode = {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            reader.metadata()?.permissions().mode() & 0o0777
        }
        #[cfg(not(unix))]
        {
            0o644u32
        }
    };
    let parent = dst
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    ensure_dir_no_symlink(parent)?;
    let (tmp_path, mut writer) = create_unique_sibling_tmp(parent, "gndli-copy", 0o600)?;
    let copy_res = (|| -> Result<(), CliError> {
        let mut buf = [0u8; 32 * 1024];
        let mut hasher = expected.as_ref().map(|_| blake3::Hasher::new());
        let mut copied = 0u64;
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    copied = copied.saturating_add(n as u64);
                    if let Some(ref exp) = expected
                        && copied > exp.len
                    {
                        return Err(CliError::runtime(format!(
                            "staged copy verification failed for `{}` (source grew past {} bytes)",
                            src.display(),
                            exp.len
                        )));
                    }
                    if let Some(ref mut h) = hasher {
                        let _u = h.update(&buf[..n]);
                    }
                    writer.write_all(&buf[..n])?;
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(CliError::Io(err)),
            }
        }
        if let (Some(exp), Some(h)) = (&expected, hasher)
            && (copied != exp.len || h.finalize() != blake3::Hash::from_bytes(*exp.blake3))
        {
            return Err(CliError::runtime(format!(
                "staged copy verification failed for `{}` (source changed during copy)",
                src.display()
            )));
        }
        apply_sanitized_mode(&writer, if src_mode == 0 { 0o644 } else { src_mode })?;
        writer.sync_all()?;
        Ok(())
    })();
    drop(writer);
    if let Err(err) = copy_res {
        let _rm = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = reject_non_regular_dest_if_exists(dst) {
        let _rm = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, dst) {
        let _rm = fs::remove_file(&tmp_path);
        return Err(CliError::Io(err));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "gndli_fs_safe_{label}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[cfg(unix)]
    #[test]
    fn nofollow_and_atomic_write_reject_symlinks() {
        let dir = tmp_dir("sym");
        let target = dir.join("real.txt");
        fs::write(&target, b"orig").unwrap();
        let link = dir.join("link.txt");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        assert!(open_regular_nofollow(&link).is_err());
        assert!(write_file_atomic_no_symlink(&link, b"pwn").is_err());
        assert_eq!(fs::read(&target).unwrap(), b"orig");

        let dangling = dir.join("dangling.txt");
        std::os::unix::fs::symlink(dir.join("missing.txt"), &dangling).unwrap();
        assert!(write_file_atomic_no_symlink(&dangling, b"pwn").is_err());
        assert!(!dir.join("missing.txt").exists());

        let copied = dir.join("copied.txt");
        copy_regular_atomic_no_symlink(&target, &copied).unwrap();
        assert_eq!(fs::read(&copied).unwrap(), b"orig");
        assert!(copy_regular_atomic_no_symlink(&link, &dir.join("out2.txt")).is_err());
        assert!(copy_regular_atomic_no_symlink(&target, &link).is_err());

        // When `mode` is `None`, creation respects process `umask` (matching `File::create`).
        use std::os::unix::fs::PermissionsExt;
        let plain = dir.join("plain.txt");
        File::create(&plain).unwrap();
        let expected_mode = fs::metadata(&plain).unwrap().permissions().mode() & 0o0777;
        let atomic_default = dir.join("atomic_default.txt");
        write_file_atomic_no_symlink(&atomic_default, b"abc").unwrap();
        let got_default = fs::metadata(&atomic_default).unwrap().permissions().mode() & 0o0777;
        assert_eq!(got_default, expected_mode);

        let atomic_explicit = dir.join("atomic_explicit.txt");
        write_file_atomic_no_symlink_with_mode(&atomic_explicit, b"abc", Some(0o600)).unwrap();
        let got_explicit = fs::metadata(&atomic_explicit).unwrap().permissions().mode() & 0o0777;
        assert_eq!(got_explicit, 0o600);

        // Trailing-slash directory symlink and symlinked ancestor are rejected (M10).
        let real_dir = dir.join("real_dir");
        fs::create_dir_all(&real_dir).unwrap();
        let dir_link = dir.join("dir_link");
        std::os::unix::fs::symlink(&real_dir, &dir_link).unwrap();
        let dir_link_slash = PathBuf::from(format!("{}/", dir_link.display()));
        assert!(reject_symlink_if_exists(&dir_link_slash).is_err());
        assert!(ensure_dir_no_symlink(&dir_link.join("nested")).is_err());
        assert!(!real_dir.join("nested").exists());

        // Verified copy checks BLAKE3/len before renaming, leaving no file at `dst` on mismatch (M2).
        let ver_dst = dir.join("ver_dst.txt");
        let wrong = [0u8; 32];
        assert!(
            copy_regular_atomic_no_symlink_verified(
                &target,
                &ver_dst,
                ExpectedFileDigest {
                    len: 4,
                    blake3: &wrong,
                },
            )
            .is_err()
        );
        assert!(!ver_dst.exists());
        let right = *blake3::hash(b"orig").as_bytes();
        copy_regular_atomic_no_symlink_verified(
            &target,
            &ver_dst,
            ExpectedFileDigest {
                len: 4,
                blake3: &right,
            },
        )
        .unwrap();
        assert_eq!(fs::read(&ver_dst).unwrap(), b"orig");

        // Directory destination is rejected upfront.
        assert!(copy_regular_atomic_no_symlink(&target, &real_dir).is_err());

        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn ensure_dir_and_ancestors_reject_dotdot_symlink_escapes() {
        use std::os::unix::fs::symlink;
        use std::path::Component;

        let base = tmp_dir("dotdot");
        let work = base.join("work");
        let outside = base.join("outside");
        let real_dir = work.join("real_dir");
        let real_file = work.join("real_file");
        fs::create_dir_all(&real_dir).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(&real_file, b"file").unwrap();
        let link_dir = work.join("link_dir");
        symlink(&outside, &link_dir).unwrap();
        let dangling = work.join("dangling_dir");
        symlink(outside.join("nope"), &dangling).unwrap();

        // 1. `<missing>/../<symlink_dir>/<target>` must fail with zero directories created.
        assert!(ensure_dir_no_symlink(&work.join("missing/../link_dir/escaped_dir")).is_err());
        assert!(!work.join("missing").exists());
        assert!(!outside.join("escaped_dir").exists());

        // 2. `<missing>/../<real_dir>/sub` is rejected without creating `missing` or `sub`.
        assert!(ensure_dir_no_symlink(&work.join("missing/../real_dir/sub")).is_err());
        assert!(!work.join("missing").exists());
        assert!(!real_dir.join("sub").exists());

        // 3. `<link_dir>/../<real_dir>/sub` and dangling `link/..` fail on the symlink itself.
        assert!(ensure_dir_no_symlink(&work.join("link_dir/../real_dir/sub")).is_err());
        assert!(!real_dir.join("sub").exists());
        assert!(ensure_dir_no_symlink(&work.join("dangling_dir/../real_dir/sub")).is_err());
        assert!(!real_dir.join("sub").exists());

        // 4. `<real_dir>/../<link_dir>/<target>` fails on `link_dir` without creating `target`.
        assert!(ensure_dir_no_symlink(&work.join("real_dir/../link_dir/escaped_dir")).is_err());
        assert!(!outside.join("escaped_dir").exists());

        // 5. `<real_file>/../ok` and `<real_file>` are rejected as non-directories.
        assert!(ensure_dir_no_symlink(&work.join("real_file/../bad")).is_err());
        assert!(!work.join("bad").exists());
        assert!(ensure_dir_no_symlink(&real_file).is_err());

        // 6. `<real_dir>/../ok/sub` succeeds cleanly.
        ensure_dir_no_symlink(&work.join("real_dir/../ok/sub")).unwrap();
        assert!(work.join("ok/sub").is_dir());

        // 7. Direct `reject_symlink_ancestors` and atomic write reject `missing/..` and trailing `..`.
        assert!(reject_symlink_ancestors(&work.join("missing/../link_dir/out.bin")).is_err());
        assert!(write_file_atomic_no_symlink(&work.join("missing/.."), b"x").is_err());
        assert!(!work.join("missing").exists());
        assert!(
            write_file_atomic_no_symlink(&work.join("missing/../link_dir/out.bin"), b"x").is_err()
        );
        assert!(!work.join("missing").exists());
        assert!(!outside.join("out.bin").exists());

        // 8. Root clamping `/..` does not panic or pop past `/`.
        assert!(reject_symlink_ancestors(Path::new("/..")).is_ok());
        assert!(ensure_dir_no_symlink(Path::new("/../..")).is_ok());

        // 9. Relative paths with `..` (via explicit `base_cwd` and via real `current_dir()`).
        let strict_dir = NoSymlinkPolicy::os_default(true);
        assert!(
            ensure_dir_no_symlink_with(
                Path::new("missing/../link_dir/escaped_rel"),
                Some(&work),
                strict_dir,
            )
            .is_err()
        );
        assert!(!work.join("missing").exists());
        assert!(!outside.join("escaped_rel").exists());
        assert!(
            ensure_dir_no_symlink_with(
                Path::new("../link_dir/escaped_rel2"),
                Some(&real_dir),
                strict_dir,
            )
            .is_err()
        );
        assert!(!outside.join("escaped_rel2").exists());
        ensure_dir_no_symlink_with(Path::new("../rel_ok/nested"), Some(&real_dir), strict_dir)
            .unwrap();
        assert!(work.join("rel_ok/nested").is_dir());

        // Build a thread-safe relative path from the real process cwd to `work` (no `set_current_dir`).
        let cwd = std::env::current_dir().unwrap();
        let mut rel_to_work = PathBuf::new();
        for comp in cwd.components() {
            if matches!(comp, Component::Normal(_)) {
                rel_to_work.push("..");
            }
        }
        for comp in work.components() {
            if let Component::Normal(seg) = comp {
                rel_to_work.push(seg);
            }
        }
        assert!(
            ensure_dir_no_symlink(&rel_to_work.join("missing/../link_dir/escaped_cwd")).is_err()
        );
        assert!(!work.join("missing").exists());
        assert!(!outside.join("escaped_cwd").exists());
        ensure_dir_no_symlink(&rel_to_work.join("real_dir/../cwd_ok/sub")).unwrap();
        assert!(work.join("cwd_ok/sub").is_dir());

        fs::remove_dir_all(&base).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn trusted_os_root_symlink_policy_matches_macos_contract() {
        use gndli_agent::sandbox::{
            MACOS_TRUSTED_ROOT_SYMLINKS, resolve_trusted_os_root_symlink_with,
        };
        use std::os::unix::fs::symlink;

        // Canonicalize the synthetic root so on macOS `/var/folders/...` does not sit above our
        // overridden `trusted_root` as an un-allowlisted `/var` symlink.
        let root = fs::canonicalize(tmp_dir("macos_root")).unwrap();
        let priv_tmp = root.join("private/tmp");
        let priv_var = root.join("private/var");
        let evil = root.join("evil");
        fs::create_dir_all(&priv_tmp).unwrap();
        fs::create_dir_all(&priv_var).unwrap();
        fs::create_dir_all(&evil).unwrap();

        symlink("private/tmp", root.join("tmp")).unwrap();
        symlink(&priv_var, root.join("var")).unwrap();
        symlink(&evil, root.join("etc")).unwrap();
        symlink(&evil, priv_tmp.join("user_link")).unwrap();

        let dir_policy = NoSymlinkPolicy {
            trusted_root: &root,
            trusted: MACOS_TRUSTED_ROOT_SYMLINKS,
            allow_trusted_leaf: true,
        };
        let anc_policy = NoSymlinkPolicy {
            allow_trusted_leaf: false,
            ..dir_policy
        };

        // Valid `<root>/tmp -> private/tmp` and `<root>/var -> <root>/private/var`.
        assert_eq!(
            resolve_trusted_os_root_symlink_with(
                &root.join("tmp"),
                &root,
                MACOS_TRUSTED_ROOT_SYMLINKS,
            ),
            Some(priv_tmp.clone())
        );
        ensure_dir_no_symlink_with(&root.join("tmp"), None, dir_policy).unwrap();
        ensure_dir_no_symlink_with(&root.join("tmp/created/sub"), None, dir_policy).unwrap();
        assert!(priv_tmp.join("created/sub").is_dir());
        ensure_dir_no_symlink_with(&root.join("var/folders/sub"), None, dir_policy).unwrap();
        assert!(priv_var.join("folders/sub").is_dir());
        assert!(reject_symlink_ancestors_with(&root.join("tmp/out.bin"), None, anc_policy).is_ok());

        // `<root>/tmp` itself is never accepted as a writable leaf file or leaf in ancestor check.
        assert!(reject_symlink_ancestors_with(&root.join("tmp"), None, anc_policy).is_err());
        assert!(reject_non_regular_dest_if_exists(&root.join("tmp")).is_err());
        assert!(write_file_atomic_no_symlink(&root.join("tmp"), b"pwn").is_err());

        // Wrong target (`etc -> evil`) and nested user symlink are rejected.
        assert!(ensure_dir_no_symlink_with(&root.join("etc/sub"), None, dir_policy).is_err());
        assert!(!evil.join("sub").exists());
        assert!(
            reject_symlink_ancestors_with(&root.join("tmp/user_link/out.bin"), None, anc_policy)
                .is_err()
        );
        assert!(
            ensure_dir_no_symlink_with(&root.join("tmp/user_link/sub"), None, dir_policy).is_err()
        );
        assert!(!evil.join("sub").exists());

        // `<root>/tmp -> private/tmp` is rejected when `<root>/private` is a symlink.
        let bad_root = root.join("bad_root");
        let backing = root.join("backing");
        fs::create_dir_all(backing.join("tmp")).unwrap();
        fs::create_dir_all(&bad_root).unwrap();
        symlink(&backing, bad_root.join("private")).unwrap();
        symlink("private/tmp", bad_root.join("tmp")).unwrap();
        let bad_policy = NoSymlinkPolicy {
            trusted_root: &bad_root,
            trusted: MACOS_TRUSTED_ROOT_SYMLINKS,
            allow_trusted_leaf: true,
        };
        assert!(ensure_dir_no_symlink_with(&bad_root.join("tmp/sub"), None, bad_policy).is_err());
        assert!(!backing.join("tmp/sub").exists());

        // `<root>/tmp -> private/tmp` is rejected when `<root>/private/tmp` is itself a symlink.
        let bad_leaf_root = root.join("bad_leaf_root");
        fs::create_dir_all(bad_leaf_root.join("private")).unwrap();
        symlink(&evil, bad_leaf_root.join("private/tmp")).unwrap();
        symlink("private/tmp", bad_leaf_root.join("tmp")).unwrap();
        let bad_leaf_policy = NoSymlinkPolicy {
            trusted_root: &bad_leaf_root,
            trusted: MACOS_TRUSTED_ROOT_SYMLINKS,
            allow_trusted_leaf: true,
        };
        assert!(
            ensure_dir_no_symlink_with(&bad_leaf_root.join("tmp/sub"), None, bad_leaf_policy)
                .is_err()
        );
        assert!(!evil.join("sub").exists());

        fs::remove_dir_all(&root).unwrap();
    }
}
