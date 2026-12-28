// SPDX-License-Identifier: Apache-2.0
//! Bundled Apache-2.0 Tier-1 Ghidra `12.2_PUBLIC` SLEIGH v4 processor specifications.
//!
//! Embeds the 13 Tier-1 `.sla` v4 binaries (`x86`, `x86-64`, `AARCH64`, `AARCH64BE`, `ARM8_le`,
//! `ARM8m_le`, `ARM7_le`, `riscv.ilp32d`, `riscv.lp64d`, `mips32le`, `mips32be`, `mips64le`,
//! `mips64be`) alongside their matching `.pspec`, `.cspec`, and `.ldefs` metadata files with zero
//! external crate dependencies.
//!
//! This crate enforces `#![forbid(unsafe_code)]` and supports `#![no_std]` when compiled with
//! `--no-default-features` (disabling [`extract_to_dir`]).

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]

mod manifest;

#[cfg(feature = "std")]
use std::ffi::OsStr;
#[cfg(feature = "std")]
use std::fs::{self, File, OpenOptions};
#[cfg(feature = "std")]
use std::io::{self, ErrorKind, Read, Write};
#[cfg(feature = "std")]
use std::path::{Component, Path, PathBuf};
#[cfg(feature = "std")]
use std::sync::atomic::{AtomicU64, Ordering};

pub use manifest::SPEC_FILES;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-specs";

/// Source Ghidra release identifier for the bundled Apache-2.0 specs.
pub const GHIDRA_RELEASE: &str = "12.2_PUBLIC";

/// Maximum attempts to choose a non-colliding sibling temporary filename during extraction.
#[cfg(feature = "std")]
const MAX_TEMP_ATTEMPTS: usize = 16;

#[cfg(feature = "std")]
static EXTRACT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// One embedded Tier-1 Ghidra processor specification file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BundledSpecFile {
    /// Forward-slash relative path matching Ghidra's `Processors/` layout
    /// (for example, `"x86/data/languages/x86-64.sla"`).
    pub rel_path: &'static str,
    /// Exact embedded file bytes.
    pub bytes: &'static [u8],
    /// Lowercase 64-character hexadecimal BLAKE3 digest of [`Self::bytes`].
    pub blake3_hex: &'static str,
}

/// Return the crate package version string.
#[must_use]
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Look up an embedded specification file's raw bytes by exact forward-slash relative path
/// (for example, `"x86/data/languages/x86-64.sla"`).
#[must_use]
pub fn get_spec_file(rel_path: &str) -> Option<&'static [u8]> {
    get_spec_entry(rel_path).map(|entry| entry.bytes)
}

/// Look up full [`BundledSpecFile`] metadata by exact forward-slash relative path.
#[must_use]
pub fn get_spec_entry(rel_path: &str) -> Option<&'static BundledSpecFile> {
    match SPEC_FILES.binary_search_by_key(&rel_path, |entry| entry.rel_path) {
        Ok(idx) => Some(&SPEC_FILES[idx]),
        Err(_not_found) => None,
    }
}

/// Return the sorted list of all Tier-1 Ghidra language IDs backed by the bundled `.sla` files.
#[must_use]
pub const fn tier1_language_ids() -> &'static [&'static str] {
    manifest::TIER1_LANGUAGE_IDS
}

/// Summary of work performed by [`extract_to_dir`].
#[cfg(feature = "std")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtractReport {
    /// Number of files newly written or updated on disk.
    pub extracted: usize,
    /// Number of files already present on disk with exact matching length and bytes.
    pub skipped: usize,
    /// Total bytes written across all newly extracted/updated files.
    pub bytes_written: u64,
}

/// Extract all bundled Tier-1 specification files into `dest` using Ghidra's
/// `<Processor>/data/languages/...` directory layout.
///
/// Guarantees:
/// - Creates only real directories (refuses to traverse or create through symlinks at `dest` or
///   any subdirectory beneath `dest`).
/// - Skips files already on disk whose exact length and contents match the embedded bytes.
/// - Never overwrites a symlink or non-regular file at any target path, and writes updated files
///   atomically via `create_new` sibling temporary files plus `rename`.
#[cfg(feature = "std")]
pub fn extract_to_dir(dest: &Path) -> io::Result<ExtractReport> {
    if dest.as_os_str().is_empty() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "extraction destination path must not be empty",
        ));
    }
    let dest_norm: PathBuf = dest.components().collect();
    if dest_norm.as_os_str().is_empty() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "extraction destination path must not be empty",
        ));
    }
    ensure_root_dir(&dest_norm)?;

    let mut report = ExtractReport::default();
    for spec in SPEC_FILES {
        let components = parse_safe_rel_path(spec.rel_path)?;
        let Some((file_name, parent_dirs)) = components.split_last() else {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("bundled spec path `{}` is empty", spec.rel_path),
            ));
        };

        let mut dir = dest_norm.clone();
        for comp in parent_dirs {
            dir.push(comp);
            ensure_real_subdir(&dir)?;
        }

        let target = dir.join(file_name);
        if file_matches_exact(&target, spec.bytes)? {
            report.skipped += 1;
            continue;
        }

        write_atomic_no_symlink(&dir, file_name, &target, spec.bytes)?;
        report.extracted += 1;
        report.bytes_written = report.bytes_written.saturating_add(spec.bytes.len() as u64);
    }

    Ok(report)
}

#[cfg(feature = "std")]
fn ensure_root_dir(dest: &Path) -> io::Result<()> {
    match fs::symlink_metadata(dest) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    format!(
                        "extraction destination `{}` must be a real directory (not a symlink or file)",
                        dest.display()
                    ),
                ));
            }
            Ok(())
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {
            fs::create_dir_all(dest)?;
            let meta = fs::symlink_metadata(dest)?;
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    format!(
                        "extraction destination `{}` is not a real directory",
                        dest.display()
                    ),
                ));
            }
            Ok(())
        }
        Err(err) => Err(err),
    }
}

#[cfg(feature = "std")]
fn ensure_real_subdir(dir: &Path) -> io::Result<()> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => verify_real_dir_meta(dir, &meta),
        Err(err) if err.kind() == ErrorKind::NotFound => match fs::create_dir(dir) {
            Ok(()) => {
                let meta = fs::symlink_metadata(dir)?;
                verify_real_dir_meta(dir, &meta)
            }
            Err(create_err) if create_err.kind() == ErrorKind::AlreadyExists => {
                let meta = fs::symlink_metadata(dir)?;
                verify_real_dir_meta(dir, &meta)
            }
            Err(create_err) => Err(create_err),
        },
        Err(err) => Err(err),
    }
}

#[cfg(feature = "std")]
fn verify_real_dir_meta(dir: &Path, meta: &fs::Metadata) -> io::Result<()> {
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!(
                "refusing to traverse symlink or non-directory `{}`",
                dir.display()
            ),
        ));
    }
    Ok(())
}

#[cfg(feature = "std")]
fn parse_safe_rel_path(rel_path: &str) -> io::Result<Vec<&OsStr>> {
    if rel_path.is_empty() || rel_path.contains('\\') || rel_path.contains('\0') {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!("invalid bundled spec relative path `{rel_path}`"),
        ));
    }
    let mut parts = Vec::new();
    for comp in Path::new(rel_path).components() {
        match comp {
            Component::Normal(seg) if !seg.is_empty() => parts.push(seg),
            _ => {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    format!("unsafe bundled spec path `{rel_path}`"),
                ));
            }
        }
    }
    if parts.is_empty() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!("empty bundled spec path `{rel_path}`"),
        ));
    }
    Ok(parts)
}

#[cfg(feature = "std")]
fn file_matches_exact(target: &Path, expected: &[u8]) -> io::Result<bool> {
    let meta = match fs::symlink_metadata(target) {
        Ok(m) => m,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(err),
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!(
                "refusing to overwrite symlink or non-regular file `{}`",
                target.display()
            ),
        ));
    }
    let expected_len = expected.len() as u64;
    if meta.len() != expected_len {
        return Ok(false);
    }
    let file = File::open(target)?;
    let opened_meta = file.metadata()?;
    if !opened_meta.is_file() || opened_meta.len() != expected_len {
        return Ok(false);
    }
    let mut buf = Vec::with_capacity(expected.len());
    let _read = file
        .take(expected_len.saturating_add(1))
        .read_to_end(&mut buf)?;
    Ok(buf.as_slice() == expected)
}

#[cfg(feature = "std")]
struct TempFileHandle {
    path: PathBuf,
    file: File,
}

#[cfg(feature = "std")]
fn write_atomic_no_symlink(
    parent_dir: &Path,
    file_name: &OsStr,
    target: &Path,
    bytes: &[u8],
) -> io::Result<()> {
    let base_name = file_name.to_str().unwrap_or("spec");
    let pid = std::process::id();
    let mut opened: Option<TempFileHandle> = None;
    for _ in 0..MAX_TEMP_ATTEMPTS {
        let seq = EXTRACT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent_dir.join(format!(".{base_name}.tmp.{pid}.{seq}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                opened = Some(TempFileHandle {
                    path: candidate,
                    file,
                });
                break;
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    let Some(TempFileHandle {
        path: tmp_path,
        mut file,
    }) = opened
    else {
        return Err(io::Error::new(
            ErrorKind::AlreadyExists,
            format!(
                "failed to allocate temporary extraction file in `{}`",
                parent_dir.display()
            ),
        ));
    };

    let write_res = (|| -> io::Result<()> {
        file.write_all(bytes)?;
        file.flush()?;
        drop(file);
        match fs::symlink_metadata(target) {
            Ok(meta) if meta.file_type().is_symlink() || !meta.is_file() => {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    format!(
                        "refusing to overwrite symlink or non-regular file `{}`",
                        target.display()
                    ),
                ));
            }
            Ok(_) => {}
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
        fs::rename(&tmp_path, target)
    })();

    if let Err(err) = write_res {
        if let Err(rm_err) = fs::remove_file(&tmp_path)
            && rm_err.kind() != ErrorKind::NotFound
        {
            return Err(err);
        }
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX_BUNDLE_BYTES: usize = 5_000_000;
    const EXPECTED_SLA_COUNT: usize = 13;
    const BLAKE3_HEX_LEN: usize = 64;

    #[test]
    fn manifest_invariants_and_lookup() {
        assert_eq!(CRATE_NAME, "gndli-specs");
        assert!(!crate_version().is_empty());
        assert!(!SPEC_FILES.is_empty());

        let mut total_bytes = 0usize;
        let mut sla_count = 0usize;
        let mut prev_path: Option<&str> = None;

        for entry in SPEC_FILES {
            if let Some(prev) = prev_path {
                assert!(
                    prev < entry.rel_path,
                    "SPEC_FILES must be strictly sorted: `{prev}` >= `{}`",
                    entry.rel_path
                );
            }
            prev_path = Some(entry.rel_path);

            assert!(!entry.bytes.is_empty(), "empty file `{}`", entry.rel_path);
            assert_eq!(entry.blake3_hex.len(), BLAKE3_HEX_LEN);
            assert!(
                entry
                    .blake3_hex
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                "invalid blake3 hex for `{}`",
                entry.rel_path
            );
            assert!(!entry.rel_path.contains(".."));
            assert!(!entry.rel_path.starts_with('/'));
            assert!(!entry.rel_path.contains("AppleSilicon"));
            assert!(!entry.rel_path.contains("GPL"));
            assert!(!entry.rel_path.ends_with(".slaspec"));
            assert!(!entry.rel_path.ends_with(".sinc"));

            assert_eq!(get_spec_file(entry.rel_path), Some(entry.bytes));
            total_bytes += entry.bytes.len();
            if entry.rel_path.ends_with(".sla") {
                sla_count += 1;
            }
        }

        assert_eq!(sla_count, EXPECTED_SLA_COUNT);
        assert!(
            total_bytes < MAX_BUNDLE_BYTES,
            "bundled specs {total_bytes} bytes exceeded {MAX_BUNDLE_BYTES}"
        );
        assert_eq!(get_spec_file("nonexistent/foo.sla"), None);
    }

    #[cfg(feature = "std")]
    #[test]
    fn ldefs_references_and_language_ids_are_complete() {
        let mut discovered_ids = Vec::new();
        for entry in SPEC_FILES {
            if !entry.rel_path.ends_with(".ldefs") {
                continue;
            }
            let dir = entry
                .rel_path
                .rsplit_once('/')
                .map_or("", |(prefix, _)| prefix);
            let xml = core::str::from_utf8(entry.bytes).expect("utf-8 ldefs");
            for line in xml.split("<language").skip(1) {
                if !line.starts_with(|c: char| c.is_ascii_whitespace()) {
                    continue;
                }
                let block = line.split("</language>").next().unwrap_or(line);
                for attr in ["slafile=\"", "processorspec=\""] {
                    if let Some(val) = extract_xml_attr(block, attr) {
                        let target = format!("{dir}/{val}");
                        assert!(
                            get_spec_file(&target).is_some(),
                            "missing referenced spec `{target}` from `{}`",
                            entry.rel_path
                        );
                    }
                }
                for comp in block.split("<compiler").skip(1) {
                    if let Some(val) = extract_xml_attr(comp, "spec=\"") {
                        let target = format!("{dir}/{val}");
                        assert!(
                            get_spec_file(&target).is_some(),
                            "missing referenced cspec `{target}` from `{}`",
                            entry.rel_path
                        );
                    }
                }
                let lang_header = block.split('>').next().unwrap_or(block);
                let lang_id = extract_xml_attr(lang_header, "id=\"").expect("language id");
                discovered_ids.push(lang_id);
            }
        }
        discovered_ids.sort_unstable();
        let expected: Vec<&str> = tier1_language_ids().to_vec();
        assert_eq!(discovered_ids, expected);
        assert!(expected.contains(&"x86:LE:64:default"));
        assert!(expected.contains(&"AARCH64:LE:64:v8A"));
        assert!(expected.contains(&"ARM:LE:32:v8"));
        assert!(expected.contains(&"ARM:LE:32:v8-m"));
        assert!(expected.contains(&"RISCV:LE:64:default"));
        assert!(expected.contains(&"MIPS:BE:32:default"));
    }

    #[cfg(feature = "std")]
    fn extract_xml_attr<'a>(text: &'a str, key: &str) -> Option<&'a str> {
        let start = text.find(key)? + key.len();
        let rest = text.get(start..)?;
        let end = rest.find('"')?;
        rest.get(..end)
    }

    #[cfg(feature = "std")]
    #[test]
    fn extract_to_dir_roundtrip_skip_rewrite_and_symlink_safety() {
        let seq = EXTRACT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let base =
            std::env::temp_dir().join(format!("gndli_specs_test_{}_{seq}", std::process::id()));
        if base.exists() {
            fs::remove_dir_all(&base).expect("clean stale dir");
        }
        let dest = base.join("processors");

        // 1. Cold extraction writes every file.
        let r1 = extract_to_dir(&dest).expect("cold extract");
        assert_eq!(r1.extracted, SPEC_FILES.len());
        assert_eq!(r1.skipped, 0);
        assert!(r1.bytes_written > 0);
        let sample_path = dest.join("x86/data/languages/x86-64.sla");
        assert_eq!(
            fs::read(&sample_path).expect("read extracted sla"),
            get_spec_file("x86/data/languages/x86-64.sla").expect("bundled sla")
        );

        // 2. Warm re-extraction skips every matching file.
        let r2 = extract_to_dir(&dest).expect("warm extract");
        assert_eq!(r2.extracted, 0);
        assert_eq!(r2.skipped, SPEC_FILES.len());
        assert_eq!(r2.bytes_written, 0);

        // 3. Mutating one byte rewrites strictly that one file.
        let ldefs_path = dest.join("x86/data/languages/x86.ldefs");
        let mut mutated = fs::read(&ldefs_path).expect("read ldefs");
        mutated[0] ^= 0xff;
        fs::write(&ldefs_path, &mutated).expect("write mutated");
        let r3 = extract_to_dir(&dest).expect("repair extract");
        assert_eq!(r3.extracted, 1);
        assert_eq!(r3.skipped, SPEC_FILES.len() - 1);
        assert_eq!(
            fs::read(&ldefs_path).expect("repaired ldefs"),
            get_spec_file("x86/data/languages/x86.ldefs").expect("bundled ldefs")
        );

        // 4. Reject empty destination and symlink attacks.
        assert!(extract_to_dir(Path::new("")).is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            // 4a. Symlink at root `dest` rejected (including trailing `/` and `/.` forms).
            let outside = base.join("outside");
            fs::create_dir_all(&outside).expect("outside");
            let link_dest = base.join("link_dest");
            symlink(&outside, &link_dest).expect("symlink dest");
            assert!(extract_to_dir(&link_dest).is_err());
            let link_with_slash = PathBuf::from(format!("{}/", link_dest.display()));
            assert!(extract_to_dir(&link_with_slash).is_err());
            let link_with_slashes = PathBuf::from(format!("{}///", link_dest.display()));
            assert!(extract_to_dir(&link_with_slashes).is_err());
            assert!(extract_to_dir(&link_dest.join(".")).is_err());
            let link_with_dot_dot = PathBuf::from(format!("{}/./.", link_dest.display()));
            assert!(extract_to_dir(&link_with_dot_dot).is_err());
            assert!(
                fs::read_dir(&outside)
                    .expect("read outside")
                    .next()
                    .is_none(),
                "symlink destination bypass must not write into outside directory"
            );

            // 4b. Symlink at intermediate subdirectory rejected.
            let sub_dest = base.join("sub_symlink_dest");
            fs::create_dir_all(&sub_dest).expect("sub_dest");
            symlink(&outside, sub_dest.join("AARCH64")).expect("symlink subdir");
            assert!(extract_to_dir(&sub_dest).is_err());

            // 4c. Symlink at target file rejected without clobbering victim.
            let victim = base.join("victim.txt");
            fs::write(&victim, b"DO_NOT_TOUCH").expect("victim");
            fs::remove_file(&ldefs_path).expect("remove ldefs");
            symlink(&victim, &ldefs_path).expect("symlink target");
            assert!(extract_to_dir(&dest).is_err());
            assert_eq!(fs::read(&victim).expect("victim intact"), b"DO_NOT_TOUCH");
        }

        fs::remove_dir_all(&base).expect("cleanup");
    }
}
