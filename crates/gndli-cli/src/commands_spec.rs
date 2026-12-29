// SPDX-License-Identifier: MIT OR Apache-2.0
//! Handlers for `gndli spec install` (BLAKE3-verified spec store copy) and
//! `gndli spec install-bins` (BusyBox-style `gndli-*` multi-call link/copy installer).

#![forbid(unsafe_code)]

use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_agent::gndli_sleigh::{
    RemoteFetchError, RemoteFetchOptions, fetch_all_remote_families_with_options,
    fetch_remote_family_with_options, is_spec_fetch_offline, list_remote_families,
};
use gndli_agent::{default_xdg_specs_dir, encode_hex, parse_blake3_hex};

use crate::commands_w2::SpecArgs;
use crate::dto::{InstalledBinEntryDto, SpecInstallBinsOutput, SpecInstallOutput};
use crate::error::CliError;
use crate::fs_safe::{
    ExpectedFileDigest, copy_regular_atomic_no_symlink, copy_regular_atomic_no_symlink_verified,
    ensure_dir_no_symlink, open_regular_nofollow, reject_symlink_ancestors, strip_trailing_seps,
};
use crate::multicall::MULTICALL_APPLETS;

/// Maximum directory recursion depth allowed for `gndli spec install`.
const MAX_SPEC_INSTALL_DEPTH: usize = 16;

/// Maximum number of regular files copied by a single `gndli spec install`.
const MAX_SPEC_INSTALL_FILES: usize = 16_384;

/// Maximum number of subdirectories traversed by a single `gndli spec install`.
const MAX_SPEC_INSTALL_DIRS: usize = 4_096;

/// Maximum size of a single file copied by `gndli spec install` (`128 MiB`).
const MAX_SPEC_INSTALL_FILE_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum cumulative byte size copied by `gndli spec install` (`1 GiB`).
const MAX_SPEC_INSTALL_TOTAL_BYTES: u64 = 1024 * 1024 * 1024;

/// Streaming buffer size (`64 KiB`) for `gndli spec install` hashing.
const SPEC_HASH_BUF_BYTES: usize = 64 * 1024;

/// Domain-separation prefix for deterministic `gndli spec install` tree BLAKE3 digests.
const SPEC_TREE_HASH_DOMAIN: &[u8] = b"gndli::spec_tree::v1\0";

static LINK_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Installation mechanism for `gndli spec install-bins`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InstallBinsMode {
    /// Symbolic links pointing to the `gndli` executable (default).
    #[default]
    Symlink,
    /// Hard links sharing the `gndli` inode.
    Hardlink,
    /// Full atomic file copies of the `gndli` executable.
    Copy,
}

impl InstallBinsMode {
    /// Parse `--mode symlink|hardlink|copy`.
    pub fn parse(raw: &str) -> Result<Self, CliError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "symlink" => Ok(Self::Symlink),
            "hardlink" => Ok(Self::Hardlink),
            "copy" => Ok(Self::Copy),
            other => Err(CliError::usage(format!(
                "invalid spec install-bins --mode `{other}` (expected symlink, hardlink, or copy)"
            ))),
        }
    }

    /// Return canonical lowercase mode name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Symlink => "symlink",
            Self::Hardlink => "hardlink",
            Self::Copy => "copy",
        }
    }
}

struct SpecFileEntry {
    rel_posix: String,
    src_path: PathBuf,
    len: u64,
    blake3: [u8; 32],
}

fn hash_regular_file_bounded(path: &Path, max_bytes: u64) -> Result<(u64, [u8; 32]), CliError> {
    let mut file = open_regular_nofollow(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; SPEC_HASH_BUF_BYTES];
    let mut total = 0u64;
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                total = total.saturating_add(n as u64);
                if total > max_bytes {
                    return Err(CliError::runtime(format!(
                        "spec file `{}` exceeds maximum size of {max_bytes} bytes",
                        path.display()
                    )));
                }
                let _h = hasher.update(&buf[..n]);
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(CliError::Io(err)),
        }
    }
    Ok((total, *hasher.finalize().as_bytes()))
}

fn collect_spec_files(
    dir: &Path,
    rel_prefix: &str,
    depth: usize,
    dir_count: &mut usize,
    total_bytes: &mut u64,
    out: &mut Vec<SpecFileEntry>,
) -> Result<(), CliError> {
    if depth > MAX_SPEC_INSTALL_DEPTH {
        return Err(CliError::runtime(format!(
            "spec source directory exceeds maximum nesting depth {MAX_SPEC_INSTALL_DEPTH}"
        )));
    }
    let mut entries = Vec::new();
    for item in fs::read_dir(dir)? {
        entries.push(item?);
    }
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            return Err(CliError::runtime(format!(
                "spec entry `{}` is not valid UTF-8",
                entry.path().display()
            )));
        };
        if name.is_empty()
            || name == "."
            || name == ".."
            || name.contains('/')
            || name.contains('\0')
        {
            return Err(CliError::runtime(format!(
                "refusing unsafe spec entry name `{name}`"
            )));
        }
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            return Err(CliError::runtime(format!(
                "sandbox violation: refusing symlink `{}` in spec source directory",
                path.display()
            )));
        }
        let rel_posix = if rel_prefix.is_empty() {
            name.to_string()
        } else {
            format!("{rel_prefix}/{name}")
        };
        if meta.is_dir() {
            *dir_count = dir_count.saturating_add(1);
            if *dir_count > MAX_SPEC_INSTALL_DIRS {
                return Err(CliError::runtime(format!(
                    "spec source directory exceeds maximum of {MAX_SPEC_INSTALL_DIRS} subdirectories"
                )));
            }
            collect_spec_files(&path, &rel_posix, depth + 1, dir_count, total_bytes, out)?;
        } else if meta.is_file() {
            if out.len() >= MAX_SPEC_INSTALL_FILES {
                return Err(CliError::runtime(format!(
                    "spec source directory exceeds maximum of {MAX_SPEC_INSTALL_FILES} files"
                )));
            }
            let (len, digest) = hash_regular_file_bounded(&path, MAX_SPEC_INSTALL_FILE_BYTES)?;
            *total_bytes = total_bytes.saturating_add(len);
            if *total_bytes > MAX_SPEC_INSTALL_TOTAL_BYTES {
                return Err(CliError::runtime(format!(
                    "spec source directory exceeds maximum total size of {MAX_SPEC_INSTALL_TOTAL_BYTES} bytes"
                )));
            }
            out.push(SpecFileEntry {
                rel_posix,
                src_path: path,
                len,
                blake3: digest,
            });
        } else {
            return Err(CliError::runtime(format!(
                "refusing non-regular file `{}` in spec source directory",
                path.display()
            )));
        }
    }
    Ok(())
}

fn compute_spec_tree_blake3(files: &[SpecFileEntry]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    let _d = hasher.update(SPEC_TREE_HASH_DOMAIN);
    for f in files {
        let _pl = hasher.update(&(f.rel_posix.len() as u64).to_le_bytes());
        let _pb = hasher.update(f.rel_posix.as_bytes());
        let _fl = hasher.update(&f.len.to_le_bytes());
        let _fh = hasher.update(&f.blake3);
    }
    *hasher.finalize().as_bytes()
}

fn canonicalize_nearest(path: &Path) -> Result<PathBuf, CliError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut tail = Vec::new();
    let mut cur = abs.as_path();
    loop {
        match fs::canonicalize(cur) {
            Ok(mut canon) => {
                for comp in tail.into_iter().rev() {
                    canon.push(comp);
                }
                return Ok(canon);
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {
                let Some(name) = cur.file_name() else {
                    return Err(CliError::Io(err));
                };
                tail.push(name.to_os_string());
                let Some(parent) = cur.parent() else {
                    return Err(CliError::Io(err));
                };
                cur = parent;
            }
            Err(err) => return Err(CliError::Io(err)),
        }
    }
}

/// Execute `gndli spec install <src-dir> [--dest <dir>] [--expected-blake3 <hex>]`.
pub(crate) fn cmd_spec_install<W: Write>(args: &SpecArgs, out: &mut W) -> Result<(), CliError> {
    args.sandbox.check_host_write("spec install")?;
    let src = strip_trailing_seps(&args.model);
    reject_symlink_ancestors(&src)?;
    let src_meta = fs::symlink_metadata(&src)?;
    if !src_meta.is_dir() {
        return Err(CliError::runtime(format!(
            "spec source `{}` is not a directory",
            args.model.display()
        )));
    }
    let raw_dest = match &args.dest {
        Some(d) => d.clone(),
        None => default_xdg_specs_dir().ok_or_else(|| {
            CliError::runtime(
                "cannot determine default spec destination (set --dest, XDG_DATA_HOME, or HOME)",
            )
        })?,
    };
    let dest = strip_trailing_seps(&raw_dest);
    reject_symlink_ancestors(&dest)?;
    let src_canon = fs::canonicalize(&src)?;
    let dest_canon = canonicalize_nearest(&dest)?;
    if dest_canon == src_canon
        || dest_canon.starts_with(&src_canon)
        || src_canon.starts_with(&dest_canon)
    {
        return Err(CliError::runtime(format!(
            "refusing to install specs across overlapping source and destination directories (`{}` -> `{}`)",
            src.display(),
            dest.display()
        )));
    }

    let mut files = Vec::new();
    let mut dir_count = 0usize;
    let mut total_bytes = 0u64;
    collect_spec_files(&src, "", 0, &mut dir_count, &mut total_bytes, &mut files)?;
    files.sort_by(|a, b| a.rel_posix.cmp(&b.rel_posix));
    if files.is_empty() {
        return Err(CliError::runtime(format!(
            "spec source directory `{}` contains no regular files",
            src.display()
        )));
    }

    let tree_digest = compute_spec_tree_blake3(&files);
    let tree_hex = encode_hex(&tree_digest);
    let verified = if let Some(ref expected_raw) = args.expected_blake3 {
        let expected = parse_blake3_hex(expected_raw)?;
        if blake3::Hash::from_bytes(tree_digest) != blake3::Hash::from_bytes(expected) {
            return Err(CliError::runtime(format!(
                "spec tree BLAKE3 mismatch: expected {}, got {tree_hex}",
                encode_hex(&expected)
            )));
        }
        true
    } else {
        false
    };

    ensure_dir_no_symlink(&dest)?;
    for f in &files {
        let mut dst_path = dest.clone();
        let mut parts = f.rel_posix.split('/').peekable();
        while let Some(part) = parts.next() {
            dst_path.push(part);
            if parts.peek().is_some() {
                ensure_dir_no_symlink(&dst_path)?;
            }
        }
        copy_regular_atomic_no_symlink_verified(
            &f.src_path,
            &dst_path,
            ExpectedFileDigest {
                len: f.len,
                blake3: &f.blake3,
            },
        )?;
    }

    if args.json {
        let payload = SpecInstallOutput {
            src: src.display().to_string(),
            dest: dest.display().to_string(),
            files_installed: files.len(),
            bytes_installed: total_bytes,
            blake3: tree_hex,
            verified,
        };
        serde_json::to_writer_pretty(&mut *out, &payload)?;
        writeln!(out)?;
    } else {
        writeln!(
            out,
            "installed {} spec file(s) ({total_bytes} bytes) -> {} (blake3={tree_hex}, verified={verified})",
            files.len(),
            dest.display()
        )?;
    }
    out.flush()?;
    Ok(())
}

fn unique_sibling_link_path(dest: &Path, name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let seq = LINK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    dest.join(format!(
        ".{name}.gndli-tmp-{}-{seq}-{nanos}",
        std::process::id()
    ))
}

fn atomic_install_symlink(
    exe: &Path,
    dest_dir: &Path,
    target: &Path,
    name: &str,
) -> Result<(), CliError> {
    #[cfg(unix)]
    {
        let tmp = unique_sibling_link_path(dest_dir, name);
        std::os::unix::fs::symlink(exe, &tmp)?;
        if let Err(err) = fs::rename(&tmp, target) {
            let _rm = fs::remove_file(&tmp);
            return Err(CliError::Io(err));
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _unused = (exe, dest_dir, target, name);
        Err(CliError::runtime(
            "spec install-bins --mode symlink requires a Unix platform (use --mode hardlink or --mode copy)",
        ))
    }
}

fn atomic_install_hardlink(
    exe: &Path,
    dest_dir: &Path,
    target: &Path,
    name: &str,
) -> Result<(), CliError> {
    let tmp = unique_sibling_link_path(dest_dir, name);
    fs::hard_link(exe, &tmp)?;
    if let Err(err) = fs::rename(&tmp, target) {
        let _rm = fs::remove_file(&tmp);
        return Err(CliError::Io(err));
    }
    Ok(())
}

fn bin_filename(applet_name: &str) -> String {
    if cfg!(windows) {
        format!("{applet_name}.exe")
    } else {
        applet_name.to_string()
    }
}

/// Execute `gndli spec fetch --remote <family|all> [--dest DIR] [--json]`.
pub(crate) fn cmd_spec_fetch_remote<W: Write>(
    args: &SpecArgs,
    out: &mut W,
) -> Result<(), CliError> {
    args.sandbox.check_host_write("spec fetch")?;
    args.sandbox.check_subprocess("spec fetch --remote")?;
    let query = args
        .remote
        .as_deref()
        .ok_or_else(|| CliError::usage("spec fetch --remote requires <family|all>"))?;
    let raw_dest = match &args.dest {
        Some(d) => d.clone(),
        None => default_xdg_specs_dir().ok_or_else(|| {
            CliError::runtime(
                "cannot determine default spec destination (set --dest, XDG_DATA_HOME, or HOME)",
            )
        })?,
    };
    let dest = strip_trailing_seps(&raw_dest);
    if dest.as_os_str().is_empty() {
        return Err(CliError::usage("--dest must not be empty"));
    }
    reject_symlink_ancestors(&dest)?;
    let options = RemoteFetchOptions {
        base_url: None,
        sandbox_secure: args.sandbox.is_secure(),
        is_auto_fetch: false,
        offline: is_spec_fetch_offline(),
    };
    if query.eq_ignore_ascii_case("all") {
        let report = fetch_all_remote_families_with_options(&dest, &options)
            .map_err(map_remote_fetch_error)?;
        if args.json {
            serde_json::to_writer_pretty(&mut *out, &report)?;
            writeln!(out)?;
        } else {
            writeln!(
                out,
                "fetched {} spec famil(ies): {} downloaded ({} bytes), {} already verified ({} bytes total) -> {}",
                report.families.len(),
                report.files_downloaded,
                report.bytes_downloaded,
                report.files_skipped,
                report.total_bytes,
                report.dest_dir
            )?;
        }
    } else {
        let report = fetch_remote_family_with_options(query, &dest, &options)
            .map_err(map_remote_fetch_error)?;
        if args.json {
            serde_json::to_writer_pretty(&mut *out, &report)?;
            writeln!(out)?;
        } else {
            writeln!(
                out,
                "fetched spec family `{}`: {} downloaded ({} bytes), {} already verified ({} bytes total) -> {}",
                report.family,
                report.files_downloaded,
                report.bytes_downloaded,
                report.files_skipped,
                report.total_bytes,
                report.dest_dir
            )?;
        }
    }
    out.flush()?;
    Ok(())
}

fn map_remote_fetch_error(err: RemoteFetchError) -> CliError {
    match err {
        RemoteFetchError::UnknownFamily(query) => {
            let names: Vec<&str> = list_remote_families().iter().map(|f| f.family).collect();
            CliError::usage(format!(
                "unknown remote processor family `{query}` (use `all` or one of {} families: {})",
                names.len(),
                names.join(", ")
            ))
        }
        other => CliError::runtime(other.to_string()),
    }
}

/// Execute `gndli spec install-bins [--dest DIR] [--mode symlink|hardlink|copy] [--force] [--dry-run] [--json]`.
pub(crate) fn cmd_spec_install_bins<W: Write>(
    args: &SpecArgs,
    out: &mut W,
) -> Result<(), CliError> {
    args.sandbox.check_host_write("spec install-bins")?;
    let exe_raw = std::env::current_exe().map_err(|err| {
        CliError::runtime(format!(
            "failed to locate current `gndli` executable: {err}"
        ))
    })?;
    let exe = fs::canonicalize(&exe_raw)?;
    let exe_meta = fs::symlink_metadata(&exe)?;
    if !exe_meta.file_type().is_file() {
        return Err(CliError::runtime(format!(
            "current executable `{}` is not a regular file",
            exe.display()
        )));
    }

    let raw_dest = match &args.dest {
        Some(d) => d.clone(),
        None => exe
            .parent()
            .map(Path::to_path_buf)
            .ok_or_else(|| CliError::runtime("cannot determine parent directory of `gndli`"))?,
    };
    let dest = strip_trailing_seps(&raw_dest);
    if dest.as_os_str().is_empty() {
        return Err(CliError::usage("--dest must not be empty"));
    }
    reject_symlink_ancestors(&dest)?;
    if !args.dry_run {
        ensure_dir_no_symlink(&dest)?;
    }

    let mut installed = 0usize;
    let mut unchanged = 0usize;
    let mut skipped = 0usize;
    let mut applets = Vec::with_capacity(MULTICALL_APPLETS.len());

    for applet in MULTICALL_APPLETS {
        let file_name = bin_filename(applet.name);
        let target = dest.join(&file_name);
        let existing_meta = match fs::symlink_metadata(&target) {
            Ok(m) => Some(m),
            Err(err) if err.kind() == ErrorKind::NotFound => None,
            Err(err) => return Err(CliError::Io(err)),
        };

        if let Some(ref meta) = existing_meta
            && meta.is_dir()
        {
            return Err(CliError::runtime(format!(
                "refusing to overwrite directory `{}`",
                target.display()
            )));
        }

        let already_matching_symlink = args.install_mode == InstallBinsMode::Symlink
            && existing_meta
                .as_ref()
                .is_some_and(|m| m.file_type().is_symlink())
            && fs::read_link(&target).is_ok_and(|link_dst| link_dst == exe);

        let status = if already_matching_symlink {
            unchanged += 1;
            "unchanged"
        } else if existing_meta.is_some() && !args.force {
            skipped += 1;
            if args.dry_run {
                "would_skip"
            } else {
                "skipped"
            }
        } else if args.dry_run {
            installed += 1;
            if existing_meta.is_some() {
                "would_replace"
            } else {
                "would_create"
            }
        } else {
            match args.install_mode {
                InstallBinsMode::Symlink => {
                    atomic_install_symlink(&exe, &dest, &target, applet.name)?;
                }
                InstallBinsMode::Hardlink => {
                    atomic_install_hardlink(&exe, &dest, &target, applet.name)?;
                }
                InstallBinsMode::Copy => {
                    if existing_meta
                        .as_ref()
                        .is_some_and(|m| m.file_type().is_symlink())
                    {
                        fs::remove_file(&target)?;
                    }
                    copy_regular_atomic_no_symlink(&exe, &target)?;
                }
            }
            installed += 1;
            if existing_meta.is_some() {
                "replaced"
            } else {
                "created"
            }
        };

        applets.push(InstalledBinEntryDto {
            name: applet.name,
            subcommand: applet.subcommand.join(" "),
            path: target.display().to_string(),
            status,
        });
    }

    if args.json {
        let payload = SpecInstallBinsOutput {
            dest: dest.display().to_string(),
            target_exe: exe.display().to_string(),
            mode: args.install_mode.as_str(),
            dry_run: args.dry_run,
            force: args.force,
            total: applets.len(),
            installed,
            unchanged,
            skipped,
            applets,
        };
        serde_json::to_writer_pretty(&mut *out, &payload)?;
        writeln!(out)?;
    } else {
        let verb = if args.dry_run {
            "dry-run install-bins"
        } else {
            "installed"
        };
        writeln!(
            out,
            "{verb} {} applet(s) (unchanged={unchanged}, skipped={skipped}, mode={}) -> {}",
            installed,
            args.install_mode.as_str(),
            dest.display()
        )?;
        for entry in &applets {
            writeln!(
                out,
                "  {:<18} [{}] -> {} ({})",
                entry.name, entry.status, entry.path, entry.subcommand
            )?;
        }
    }
    out.flush()?;
    Ok(())
}
