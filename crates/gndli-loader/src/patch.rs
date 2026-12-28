//! Crash-safe on-disk binary patching, container fixups (ELF/PE/Mach-O), and code-cave discovery.
//!
//! All in-memory helpers (`apply_patches_bytes`, `va_to_file_offset`, `convert_pt_note_to_pt_load`,
//! `pe_checksum`, `strip_pe_authenticode`, `resign_macho_adhoc`, `verify_macho_adhoc`,
//! `find_code_caves`) compile unconditionally on `wasm32-unknown-unknown`. Host filesystem atomic
//! writes ([`patch_export`]) are gated behind `#[cfg(not(target_arch = "wasm32"))]`.

use std::path::PathBuf;

use gndli_core::{Address, Perms, ProgramView};
use serde::{Deserialize, Serialize};
#[cfg(not(target_arch = "wasm32"))]
use sha2::{Digest, Sha256};

#[cfg(not(target_arch = "wasm32"))]
use crate::detect::detect_format;
use crate::error::LoaderError;
pub use crate::patch_ext::{
    ElfPhdrRelocation, MACH_GNDLI_SEGMENT, MachoFatSlice, MachoSectionInjection, PeSectionAppend,
    append_elf_load_segment, append_pe_section, inject_macho_gndli_section, inject_macho_segment,
    parse_macho_fat, relocate_elf_phdr_table, repack_macho_fat,
};
pub use crate::patch_fmt::{
    PeChecksumStream, convert_pt_note_to_pt_load, pe_checksum, resign_macho_adhoc,
    strip_pe_authenticode, va_to_file_offset, verify_macho_adhoc,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::patch_fmt::{
    find_pe_offsets_file, is_pe_signature_file, resign_macho_file_streaming,
    validate_fat_macho_file_patches,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::patch_grow::unsupported_grow_container_reason;
use crate::patch_grow::{append_container_section_inner, apply_patches_bytes_with_mode_inner};
pub use crate::patch_va::{
    append_container_section_in_slice, is_macho_fat, patch_macho_fat_slice,
    resign_macho_adhoc_slice, resolve_va_to_file_offset, verify_macho_adhoc_slice,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::recipe::DiagnosticKind;
use crate::recipe::{BinaryFormat, LoadDiagnostic};

/// Maximum file size accepted when extending a buffer in memory or via [`PatchMode::GrowSegment`].
pub const MAX_PATCH_FILE_BYTES: u64 = 512 * 1024 * 1024;

/// Streaming I/O chunk size used by [`patch_export`] (`64 KiB` for `O(1)` RAM).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const STREAM_CHUNK_BYTES: usize = 64 * 1024;

/// Maximum sibling-temp collision retries before giving up.
#[cfg(not(target_arch = "wasm32"))]
const MAX_TEMP_ATTEMPTS: u32 = 4_096;

/// Single byte-overwrite patch operation at a file offset.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchOp {
    /// Zero-based byte offset in the target file.
    pub offset: u64,
    /// Replacement bytes to write starting at `offset`.
    pub bytes: Vec<u8>,
}

/// Strategy controlling whether patches must stay within the original file bounds or may grow it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PatchMode {
    /// Overwrite strictly within `[0, original_len)` using `O(1)`-RAM streaming copy-on-write.
    #[default]
    InPlace,
    /// Allow writes past the original end-of-file (up to [`MAX_PATCH_FILE_BYTES`]).
    ///
    /// For flat raw binaries, zero-extends the buffer directly. For structured ELF, PE, and Mach-O
    /// containers, routes past-EOF writes through [`append_container_section`] (updating container
    /// headers instead of silently resizing) and rejects patches that straddle EOF or target
    /// malformed/ambiguous containers.
    GrowSegment,
}

/// Options controlling [`patch_export_with_options`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PatchExportOptions {
    /// Patching mode (`InPlace` vs `GrowSegment`).
    pub mode: PatchMode,
    /// When `false` (default), refuse to write if `out_path` already exists as a symlink.
    pub allow_symlink: bool,
}

/// Summary returned by [`patch_export`] after the atomic rename completes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchResult {
    /// Destination path written.
    pub out_path: PathBuf,
    /// Total final file size in bytes.
    pub bytes_written: u64,
    /// SHA-256 digest of the final written file.
    pub sha256: [u8; 32],
    /// Non-fatal container warnings (e.g., Authenticode stripped, non-ad-hoc Mach-O signature).
    pub warnings: Vec<LoadDiagnostic>,
    /// Effective [`PatchMode`] used.
    pub mode: PatchMode,
}

/// Contiguous run of padding bytes (`0x00`, `0x90`, or `0xCC`) inside an executable segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CodeCave {
    /// Starting virtual address of the cave.
    pub addr: Address,
    /// Corresponding backing file offset, if the segment is file-backed.
    pub file_offset: Option<u64>,
    /// Length of the run in bytes.
    pub len: u64,
    /// Repeated padding byte value (`0x00`, `0x90`, or `0xCC`).
    pub fill_byte: u8,
}

/// Metadata returned by [`convert_pt_note_to_pt_load`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PtNoteConversion {
    /// Virtual address assigned to the new `PT_LOAD` (`PF_R | PF_X`) segment.
    pub segment_vaddr: u64,
    /// File offset where the appended payload begins.
    pub file_offset: u64,
    /// Payload length in bytes.
    pub payload_len: u64,
    /// Index of the converted program header entry.
    pub phdr_index: usize,
}

/// Outcome of [`verify_macho_adhoc`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MachoAdhocStatus {
    /// Ad-hoc SHA-256 `CodeDirectory` is present and every code slot digest matches.
    Valid {
        /// Number of verified code page slots.
        slots_verified: u32,
    },
    /// At least one code page slot digest did not match the binary bytes.
    Invalid {
        /// Zero-based index of the first mismatching slot.
        slot: u32,
    },
    /// Every code page slot in `[0, codeLimit)` matched, but unsigned bytes exist between
    /// `codeLimit` and `LC_CODE_SIGNATURE` and/or after `LC_CODE_SIGNATURE`.
    UncoveredBytes {
        /// Number of verified code page slots covering `[0, codeLimit)`.
        slots_verified: u32,
        /// Number of unsigned bytes in `[codeLimit, dataoff)`.
        gap_bytes: u64,
        /// Number of unsigned bytes in `[dataoff + datasize, file_len)`.
        trailing_bytes: u64,
    },
    /// Mach-O binary does not contain an `LC_CODE_SIGNATURE` load command.
    NotSigned,
    /// Mach-O signature lacks the `CS_ADHOC` flag (signed with a real certificate/identity).
    NonAdhoc,
    /// `CodeDirectory` uses a hash algorithm other than SHA-256 (e.g., SHA-1).
    UnsupportedHash {
        /// Raw `hashType` byte from `CodeDirectory`.
        hash_type: u8,
    },
}

impl MachoAdhocStatus {
    /// Return `true` iff the ad-hoc signature is present and every slot verified cleanly.
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        matches!(self, Self::Valid { .. })
    }
}

// ---------------------------------------------------------------------------
// In-memory patching (`wasm32`-clean)
// ---------------------------------------------------------------------------

/// Unified location metadata returned by [`append_container_section`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContainerAppendResult {
    /// Detected container format that was extended.
    pub format: BinaryFormat,
    /// File offset where the appended payload begins.
    pub file_offset: u64,
    /// Assigned virtual address (or PE RVA) for the appended payload.
    pub vaddr: u64,
    /// Exact unpadded payload length in bytes.
    pub payload_len: u64,
    /// Non-fatal container diagnostics (e.g., cleared PE Authenticode directory or Mach-O ad-hoc
    /// re-sign / uncovered-bytes warnings).
    #[serde(default)]
    pub warnings: Vec<LoadDiagnostic>,
}

/// Append a new segment or section carrying `payload` to an ELF, PE, or thin Mach-O binary,
/// dispatching to [`append_elf_load_segment`], [`append_pe_section`], or
/// [`inject_macho_gndli_section`] (and running ad-hoc SHA-256 re-signing on Mach-O, surfacing
/// diagnostics in [`ContainerAppendResult::warnings`]).
pub fn append_container_section(
    bytes: &[u8],
    section_name: &str,
    payload: &[u8],
    perms: Perms,
) -> Result<(Vec<u8>, ContainerAppendResult), LoaderError> {
    append_container_section_inner(bytes, section_name, payload, perms)
}

/// Apply `patches` in-place to a copy of `orig` (rejecting any patch extending past `orig.len()`).
///
/// Works on all targets including `wasm32-unknown-unknown`.
pub fn apply_patches_bytes(orig: &[u8], patches: &[PatchOp]) -> Result<Vec<u8>, LoaderError> {
    let mut out = orig.to_vec();
    let orig_len = orig.len() as u64;
    for op in patches {
        let end = op
            .offset
            .checked_add(op.bytes.len() as u64)
            .ok_or_else(|| LoaderError::Patch("patch offset + len overflow".to_string()))?;
        if end > orig_len {
            return Err(LoaderError::Patch(format!(
                "in-place patch [{:#x}, {end:#x}) exceeds buffer length {orig_len:#x}",
                op.offset
            )));
        }
        let s = op.offset as usize;
        let e = end as usize;
        out[s..e].copy_from_slice(&op.bytes);
    }
    Ok(out)
}

/// Apply `patches` to a copy of `orig` under `mode`, running PE checksum / Authenticode stripping
/// and Mach-O ad-hoc re-signing fixups when applicable.
///
/// Under [`PatchMode::GrowSegment`], writes past EOF on ELF, PE, and Mach-O containers are routed
/// through [`append_container_section`] (or [`patch_macho_fat_slice`] for single-slice Fat Mach-O)
/// so container headers stay valid; raw zero-extension is reserved strictly for unstructured raw
/// (or empty) buffers.
pub fn apply_patches_bytes_with_mode(
    orig: &[u8],
    patches: &[PatchOp],
    mode: PatchMode,
) -> Result<(Vec<u8>, Vec<LoadDiagnostic>), LoaderError> {
    let applied = apply_patches_bytes_with_mode_inner(orig, patches, mode)?;
    Ok((applied.bytes, applied.warnings))
}

// ---------------------------------------------------------------------------
// Crash-safe atomic on-disk writer (non-`wasm32`)
// ---------------------------------------------------------------------------

#[cfg(not(target_arch = "wasm32"))]
static TEMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(not(target_arch = "wasm32"))]
struct TempFileGuard {
    path: Option<PathBuf>,
}

#[cfg(not(target_arch = "wasm32"))]
impl TempFileGuard {
    const fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _removed = std::fs::remove_file(path);
        }
    }
}

/// Statistics returned by [`StreamingCopyOnWrite::copy`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopyStats {
    /// Total logical bytes transferred from source to destination (including skipped holes).
    pub bytes_copied: u64,
    /// Bytes skipped via `SeekFrom::Current` because their chunk was all zero (sparse hole).
    pub sparse_hole_bytes: u64,
}

/// Safe (`#![forbid(unsafe_code)]`), `O(1)`-RAM streaming file copier with optional sparse-hole
/// preservation via [`std::io::Seek`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamingCopyOnWrite {
    chunk_size: usize,
    preserve_sparse: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl Default for StreamingCopyOnWrite {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl StreamingCopyOnWrite {
    /// Construct a copier using the default `64 KiB` chunk size with sparse-hole preservation on.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            chunk_size: STREAM_CHUNK_BYTES,
            preserve_sparse: true,
        }
    }

    /// Override the streaming chunk size (clamped to `4 KiB..=16 MiB`).
    #[must_use]
    pub fn with_chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = chunk_size.clamp(4 * 1024, 16 * 1024 * 1024);
        self
    }

    /// Toggle `Seek`-based sparse-hole preservation for all-zero chunks.
    #[must_use]
    pub const fn with_preserve_sparse(mut self, enabled: bool) -> Self {
        self.preserve_sparse = enabled;
        self
    }

    /// Stream-copy from `src` into a fresh/zeroed `dst` using `O(1)` RAM.
    ///
    /// When `preserve_sparse` is enabled and the stream ends inside an all-zero hole, callers must
    /// ensure the destination file length is set to `stats.bytes_copied` (e.g., via
    /// `File::set_len`).
    pub fn copy<R: std::io::Read, W: std::io::Write + std::io::Seek>(
        &self,
        src: &mut R,
        dst: &mut W,
    ) -> Result<CopyStats, LoaderError> {
        use std::io::{ErrorKind, SeekFrom};
        let mut buf = vec![0u8; self.chunk_size];
        let mut stats = CopyStats::default();
        loop {
            let n = match src.read(&mut buf) {
                Ok(n) => n,
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) => return Err(LoaderError::Io(err)),
            };
            if n == 0 {
                break;
            }
            let chunk = &buf[..n];
            if self.preserve_sparse && chunk.iter().all(|&b| b == 0) {
                let _pos = dst.seek(SeekFrom::Current(n as i64))?;
                stats.sparse_hole_bytes = stats.sparse_hole_bytes.saturating_add(n as u64);
            } else {
                dst.write_all(chunk)?;
            }
            stats.bytes_copied = stats.bytes_copied.saturating_add(n as u64);
        }
        Ok(stats)
    }
}

/// Summary produced by post-write readback verification ([`verify_patch_readback`]).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadbackReport {
    /// Verified file length in bytes.
    pub file_len: u64,
    /// BLAKE3 digest computed by re-reading the destination file.
    pub blake3: [u8; 32],
    /// SHA-256 digest computed by re-reading the destination file.
    pub sha256: [u8; 32],
    /// Number of non-shadowed patch sub-spans read back and verified byte-for-byte.
    pub spans_verified: usize,
}

/// Verify the highest-precedence (last-writer-wins) byte values of `patches` against an open
/// seekable reader using `O(1)` RAM streaming reads.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn verify_resolved_spans<R: std::io::Read + std::io::Seek>(
    reader: &mut R,
    patches: &[PatchOp],
) -> Result<usize, LoaderError> {
    use std::io::SeekFrom;
    // Walk backward so earlier patches shadowed by later overlapping patches are masked out.
    let mut covered: Vec<(u64, u64)> = Vec::new();
    let mut check_segments: Vec<(u64, usize, usize, usize)> = Vec::new(); // (file_off, op_idx, rel_start, len)
    for (op_idx, op) in patches.iter().enumerate().rev() {
        if op.bytes.is_empty() {
            continue;
        }
        let op_start = op.offset;
        let op_end = op_start
            .checked_add(op.bytes.len() as u64)
            .ok_or_else(|| LoaderError::Patch("patch offset + len overflow".to_string()))?;
        let mut cursor = op_start;
        for &(c_start, c_end) in &covered {
            if c_end <= cursor {
                continue;
            }
            if c_start >= op_end {
                break;
            }
            if cursor < c_start {
                let len = (c_start - cursor) as usize;
                check_segments.push((cursor, op_idx, (cursor - op_start) as usize, len));
            }
            cursor = cursor.max(c_end);
        }
        if cursor < op_end {
            let len = (op_end - cursor) as usize;
            check_segments.push((cursor, op_idx, (cursor - op_start) as usize, len));
        }
        covered.push((op_start, op_end));
        covered.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(covered.len());
        for (s, e) in covered {
            if let Some(last) = merged.last_mut()
                && s <= last.1
            {
                last.1 = last.1.max(e);
            } else {
                merged.push((s, e));
            }
        }
        covered = merged;
    }

    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    for &(file_off, op_idx, rel_start, len) in &check_segments {
        let _p = reader.seek(SeekFrom::Start(file_off))?;
        let expected = &patches[op_idx].bytes[rel_start..rel_start + len];
        let mut done = 0usize;
        while done < len {
            let take = (len - done).min(buf.len());
            reader.read_exact(&mut buf[..take])?;
            if buf[..take] != expected[done..done + take] {
                return Err(LoaderError::Patch(format!(
                    "post-write readback mismatch at offset {:#x}",
                    file_off + done as u64
                )));
            }
            done += take;
        }
    }
    Ok(check_segments.len())
}

#[cfg(not(target_arch = "wasm32"))]
fn read_retry<R: std::io::Read>(reader: &mut R, buf: &mut [u8]) -> Result<usize, std::io::Error> {
    loop {
        match reader.read(buf) {
            Ok(n) => return Ok(n),
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct FileHeadProbe {
    format: BinaryFormat,
    head: [u8; 8],
    head_len: usize,
}

#[cfg(not(target_arch = "wasm32"))]
fn probe_file_format(
    file: &mut std::fs::File,
    total_len: u64,
) -> Result<FileHeadProbe, LoaderError> {
    use std::io::{Read, Seek, SeekFrom};
    let mut head = [0u8; 8];
    if total_len == 0 {
        return Ok(FileHeadProbe {
            format: BinaryFormat::Unknown,
            head,
            head_len: 0,
        });
    }
    // Read 8 bytes so `0xcafebabe` Java `.class` (bytes 6..8 >= 45) and Wasm v1 are recognized.
    let head_len = total_len.min(8) as usize;
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut head[..head_len])?;
    let quick = detect_format(&head[..head_len]);
    let format = if matches!(quick, BinaryFormat::Elf | BinaryFormat::MachO) {
        quick
    } else if is_pe_signature_file(file, total_len)? {
        BinaryFormat::Pe
    } else {
        BinaryFormat::Raw
    };
    file.seek(SeekFrom::Start(0))?;
    Ok(FileHeadProbe {
        format,
        head,
        head_len,
    })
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

#[cfg(not(target_arch = "wasm32"))]
fn open_readonly(
    path: &std::path::Path,
    allow_symlink: bool,
) -> Result<std::fs::File, LoaderError> {
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    if !allow_symlink {
        use std::os::unix::fs::OpenOptionsExt;
        let flag = unix_o_nofollow();
        if flag != 0 {
            opts.custom_flags(flag);
        }
    }
    #[cfg(not(unix))]
    if !allow_symlink
        && let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(LoaderError::Patch(format!(
            "refusing to follow symlink `{}` without explicit opt-in",
            path.display()
        )));
    }
    Ok(opts.open(path)?)
}

/// Re-open `path` read-only (with `O_NOFOLLOW` on Unix, rejecting symlinks and non-regular files)
/// and verify its exact byte length, SHA-256 digest, and (when provided) every non-shadowed patch
/// span byte-for-byte, returning its BLAKE3 + SHA-256 [`ReadbackReport`].
///
/// Pass `patches = &[]` when container fixups (e.g., PE checksum or Mach-O `CodeDirectory`)
/// intentionally modified bytes inside a patched span, **or** when [`PatchMode::GrowSegment`]
/// relocated past-EOF writes to an aligned appended segment/section offset (for example after an
/// ELF relocated PHT); full-file SHA-256/BLAKE3 still covers the entire output, and
/// [`patch_export_verified`] verifies the relocated tail spans and pre-fixup in-place spans
/// automatically.
#[cfg(not(target_arch = "wasm32"))]
pub fn verify_patch_readback(
    path: impl AsRef<std::path::Path>,
    expected_len: u64,
    expected_sha256: &[u8; 32],
    patches: &[PatchOp],
) -> Result<ReadbackReport, LoaderError> {
    let mut file = open_readonly(path.as_ref(), false)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(LoaderError::Patch(format!(
            "post-write readback target `{}` is not a regular file",
            path.as_ref().display()
        )));
    }
    if meta.len() != expected_len {
        return Err(LoaderError::Patch(format!(
            "post-write readback length mismatch: expected {expected_len}, got {}",
            meta.len()
        )));
    }
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    let mut sha = Sha256::new();
    let mut b3 = blake3::Hasher::new();
    let mut total_read = 0u64;
    loop {
        let n = read_retry(&mut file, &mut buf)?;
        if n == 0 {
            break;
        }
        total_read = total_read.saturating_add(n as u64);
        sha.update(&buf[..n]);
        let _h = b3.update(&buf[..n]);
    }
    if total_read != expected_len {
        return Err(LoaderError::Patch(format!(
            "post-write readback byte count mismatch: expected {expected_len}, read {total_read}"
        )));
    }
    let actual_sha: [u8; 32] = sha.finalize().into();
    if &actual_sha != expected_sha256 {
        return Err(LoaderError::Patch(
            "post-write readback SHA-256 mismatch".to_string(),
        ));
    }
    let spans_verified = verify_resolved_spans(&mut file, patches)?;
    Ok(ReadbackReport {
        file_len: meta.len(),
        blake3: *b3.finalize().as_bytes(),
        sha256: actual_sha,
        spans_verified,
    })
}

/// Crash-safely export patches via [`patch_export_with_options`] (which performs pre-fixup span
/// readback verification on the temp file) and then re-open `out_path` after atomic rename to
/// verify length, SHA-256, and BLAKE3 digest.
#[cfg(not(target_arch = "wasm32"))]
pub fn patch_export_verified(
    input_path: impl AsRef<std::path::Path>,
    out_path: impl AsRef<std::path::Path>,
    patches: &[PatchOp],
    options: PatchExportOptions,
) -> Result<(PatchResult, ReadbackReport), LoaderError> {
    let out_ref = out_path.as_ref();
    let (res, pre_fixup_spans) =
        patch_export_with_options_inner(input_path.as_ref(), out_ref, patches, options)?;
    if !options.allow_symlink {
        let meta = std::fs::symlink_metadata(out_ref)?;
        if meta.file_type().is_symlink() {
            return Err(LoaderError::Patch(
                "destination became a symlink prior to readback verification".to_string(),
            ));
        }
    }
    let mut readback = verify_patch_readback(out_ref, res.bytes_written, &res.sha256, &[])?;
    readback.spans_verified = pre_fixup_spans;
    Ok((res, readback))
}

/// Crash-safely apply `patches` from `input_path` to `out_path` via an atomic sibling temp file.
///
/// Refuses symlink destinations (use [`patch_export_with_options`] to opt in), streams in `64 KiB`
/// chunks for `O(1)` RAM in [`PatchMode::InPlace`], preserves original permission bits strictly
/// masked `& 0o0777` (stripping SUID/SGID/sticky), updates PE checksum / clears Authenticode with a
/// warning, re-signs ad-hoc SHA-256 Mach-O images (or warns honestly), calls `sync_data()`, renames
/// into place, and syncs the parent directory.
#[cfg(not(target_arch = "wasm32"))]
pub fn patch_export(
    input_path: impl AsRef<std::path::Path>,
    out_path: impl AsRef<std::path::Path>,
    patches: &[PatchOp],
    mode: PatchMode,
) -> Result<PatchResult, LoaderError> {
    patch_export_with_options(
        input_path,
        out_path,
        patches,
        PatchExportOptions {
            mode,
            allow_symlink: false,
        },
    )
}

/// Configurable variant of [`patch_export`].
#[cfg(not(target_arch = "wasm32"))]
pub fn patch_export_with_options(
    input_path: impl AsRef<std::path::Path>,
    out_path: impl AsRef<std::path::Path>,
    patches: &[PatchOp],
    options: PatchExportOptions,
) -> Result<PatchResult, LoaderError> {
    patch_export_with_options_inner(input_path.as_ref(), out_path.as_ref(), patches, options)
        .map(|(res, _spans)| res)
}

#[cfg(not(target_arch = "wasm32"))]
fn patch_export_with_options_inner(
    input_path: &std::path::Path,
    out_path: &std::path::Path,
    patches: &[PatchOp],
    options: PatchExportOptions,
) -> Result<(PatchResult, usize), LoaderError> {
    use std::fs::{File, OpenOptions};
    use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
    use std::sync::atomic::Ordering;

    if !options.allow_symlink {
        match std::fs::symlink_metadata(out_path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(LoaderError::Patch(format!(
                    "refusing to overwrite symlink destination `{}` without explicit opt-in",
                    out_path.display()
                )));
            }
            Ok(_) => {}
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => return Err(LoaderError::Io(err)),
        }
    }

    let mut src_file = open_readonly(input_path, options.allow_symlink)?;
    let src_meta = src_file.metadata()?;
    if !src_meta.is_file() {
        return Err(LoaderError::Patch(format!(
            "input path `{}` is not a regular file",
            input_path.display()
        )));
    }
    let orig_len = src_meta.len();
    let mut final_len = orig_len;

    for op in patches {
        let end = op
            .offset
            .checked_add(op.bytes.len() as u64)
            .ok_or_else(|| LoaderError::Patch("patch offset + len overflow".to_string()))?;
        match options.mode {
            PatchMode::InPlace => {
                if end > orig_len {
                    return Err(LoaderError::Patch(format!(
                        "in-place patch [{:#x}, {end:#x}) exceeds file length {orig_len:#x}",
                        op.offset
                    )));
                }
            }
            PatchMode::GrowSegment => {
                if end > MAX_PATCH_FILE_BYTES {
                    return Err(LoaderError::Patch(format!(
                        "patch end {end:#x} exceeds limit {MAX_PATCH_FILE_BYTES:#x}"
                    )));
                }
                if !op.bytes.is_empty() {
                    final_len = final_len.max(end);
                }
            }
        }
    }

    let parent = match out_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => std::path::Path::new("."),
    };
    let stem = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("patch");
    let pid = std::process::id();

    let (mut tmp_file, tmp_path) = {
        let mut opened = None;
        for attempt in 0..MAX_TEMP_ATTEMPTS {
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(".{stem}.gndli-tmp-{pid}-{seq}-{attempt}"));
            let mut oo = OpenOptions::new();
            oo.read(true).write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                oo.mode(0o600);
            }
            match oo.open(&candidate) {
                Ok(f) => {
                    opened = Some((f, candidate));
                    break;
                }
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(LoaderError::Io(err)),
            }
        }
        opened.ok_or_else(|| {
            LoaderError::Patch(format!(
                "exhausted {MAX_TEMP_ATTEMPTS} sibling temp-file names in `{}`",
                parent.display()
            ))
        })?
    };
    let mut guard = TempFileGuard::new(tmp_path.clone());

    let probe = probe_file_format(&mut src_file, orig_len)?;
    let orig_head = &probe.head[..probe.head_len];
    let growing = options.mode == PatchMode::GrowSegment && final_len > orig_len;
    if growing
        && matches!(probe.format, BinaryFormat::Raw | BinaryFormat::Unknown)
        && let Some(kind) = unsupported_grow_container_reason(orig_head)
    {
        return Err(LoaderError::Patch(format!(
            "cannot GrowSegment a {kind}; structured container growth is unsupported"
        )));
    }
    if !growing && is_macho_fat(orig_head) {
        validate_fat_macho_file_patches(&mut src_file, orig_len, patches)?;
    }
    let is_structured_grow = growing
        && matches!(
            probe.format,
            BinaryFormat::Elf | BinaryFormat::Pe | BinaryFormat::MachO
        );

    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    let mut warnings = Vec::new();
    let mut expected_sha: Option<[u8; 32]> = None;

    let verified_spans = if is_structured_grow {
        let orig_usize = usize::try_from(orig_len)
            .map_err(|_err| LoaderError::Patch("input file size exceeds usize".to_string()))?;
        let mut orig_bytes = vec![0u8; orig_usize];
        src_file.read_exact(&mut orig_bytes)?;
        let mut extra = [0u8; 1];
        if read_retry(&mut src_file, &mut extra)? != 0 {
            return Err(LoaderError::Patch(
                "input file length changed (grew) during read".to_string(),
            ));
        }
        let applied =
            apply_patches_bytes_with_mode_inner(&orig_bytes, patches, PatchMode::GrowSegment)?;
        final_len = applied.bytes.len() as u64;
        expected_sha = Some(Sha256::digest(&applied.bytes).into());
        tmp_file.write_all(&applied.bytes)?;
        warnings = applied.warnings;
        let tail_spans = verify_resolved_spans(&mut tmp_file, &applied.relocated_tail_ops)?;
        applied.pre_fixup_in_place_spans.saturating_add(tail_spans)
    } else {
        // Stream-copy original file into sibling temp in 64 KiB chunks, preserving sparse holes.
        let copy_stats = StreamingCopyOnWrite::new().copy(&mut src_file, &mut tmp_file)?;
        if copy_stats.bytes_copied != orig_len {
            return Err(LoaderError::Patch(format!(
                "input file length changed during copy: expected {orig_len}, copied {}",
                copy_stats.bytes_copied
            )));
        }
        if copy_stats.sparse_hole_bytes > 0 || final_len > orig_len {
            tmp_file.set_len(final_len)?;
        }

        // Apply patch operations in order via seek + write_all.
        for op in patches {
            if op.bytes.is_empty() {
                continue;
            }
            tmp_file.seek(SeekFrom::Start(op.offset))?;
            tmp_file.write_all(&op.bytes)?;
        }

        // Read back and verify every non-shadowed patched span prior to container fixups.
        let spans = verify_resolved_spans(&mut tmp_file, patches)?;

        // Inspect header & apply container fixups (streaming for PE and Mach-O thin/fat).
        let peek_len = final_len.min(64) as usize;
        tmp_file.seek(SeekFrom::Start(0))?;
        tmp_file.read_exact(&mut buf[..peek_len])?;
        if peek_len >= 0x40
            && &buf[..2] == b"MZ"
            && let Some(offsets) = find_pe_offsets_file(&mut tmp_file, final_len)?
        {
            if let Some(sec_off) = offsets.security_dir_offset {
                let mut entry = [0u8; 8];
                tmp_file.seek(SeekFrom::Start(sec_off))?;
                tmp_file.read_exact(&mut entry)?;
                if entry != [0u8; 8] {
                    tmp_file.seek(SeekFrom::Start(sec_off))?;
                    tmp_file.write_all(&[0u8; 8])?;
                    warnings.push(LoadDiagnostic::warning(
                        DiagnosticKind::General,
                        None,
                        "cleared PE Authenticode SECURITY data directory entry after patching",
                    ));
                }
            }
            let mut stream = PeChecksumStream::new(offsets.checksum_offset);
            tmp_file.seek(SeekFrom::Start(0))?;
            loop {
                let n = read_retry(&mut tmp_file, &mut buf)?;
                if n == 0 {
                    break;
                }
                stream.update(&buf[..n]);
            }
            let cksum = stream.finish();
            tmp_file.seek(SeekFrom::Start(offsets.checksum_offset))?;
            tmp_file.write_all(&cksum.to_le_bytes())?;
        } else if detect_format(&buf[..peek_len]) == BinaryFormat::MachO {
            let mut mw = resign_macho_file_streaming(&mut tmp_file, final_len, patches)?;
            warnings.append(&mut mw);
        }
        spans
    };

    // Stream-compute final SHA-256 over the temp file.
    tmp_file.seek(SeekFrom::Start(0))?;
    let mut hasher = Sha256::new();
    loop {
        let n = read_retry(&mut tmp_file, &mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let sha256: [u8; 32] = hasher.finalize().into();
    if let Some(exp) = expected_sha
        && sha256 != exp
    {
        return Err(LoaderError::Patch(
            "post-write temp-file SHA-256 mismatch after structured GrowSegment".to_string(),
        ));
    }

    // Preserve original permissions strictly masked `& 0o0777` (strips SUID/SGID/sticky).
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let masked_mode = src_meta.permissions().mode() & 0o0777;
        tmp_file.set_permissions(std::fs::Permissions::from_mode(masked_mode))?;
    }

    tmp_file.sync_data()?;
    drop(tmp_file);

    std::fs::rename(&tmp_path, out_path)?;
    guard.disarm();

    // Sync parent directory to make the rename durable across power loss.
    let parent_dir = File::open(parent)?;
    if let Err(err) = parent_dir.sync_all() {
        if matches!(err.kind(), ErrorKind::InvalidInput | ErrorKind::Unsupported) {
            warnings.push(LoadDiagnostic::warning(
                DiagnosticKind::General,
                None,
                format!("parent directory fsync unsupported: {err}"),
            ));
        } else {
            return Err(LoaderError::Io(err));
        }
    }

    Ok((
        PatchResult {
            out_path: out_path.to_path_buf(),
            bytes_written: final_len,
            sha256,
            warnings,
            mode: options.mode,
        },
        verified_spans,
    ))
}

// ---------------------------------------------------------------------------
// Code-cave discovery
// ---------------------------------------------------------------------------

/// Scan `READ | EXECUTE` segments in `view` for maximal contiguous runs of `0x00`, `0x90` (x86
/// `NOP`), or `0xCC` (x86 `INT3`) of length at least `min_len.max(1)`.
#[must_use]
pub fn find_code_caves(view: &ProgramView, min_len: usize) -> Vec<CodeCave> {
    let threshold = min_len.max(1);
    let mut caves = Vec::new();
    for seg in view.segments() {
        if !seg.perms.contains(Perms::RX) {
            continue;
        }
        let data = seg.bytes.as_ref();
        let mut i = 0usize;
        while i < data.len() {
            let b = data[i];
            if !matches!(b, 0x00 | 0x90 | 0xcc) {
                i += 1;
                continue;
            }
            let start = i;
            while i < data.len() && data[i] == b {
                i += 1;
            }
            let len = i - start;
            if len >= threshold {
                caves.push(CodeCave {
                    addr: Address::new(seg.range.space, seg.range.start + start as u64),
                    file_offset: seg.file_offset.map(|fo| fo + start as u64),
                    len: len as u64,
                    fill_byte: b,
                });
            }
        }
    }
    caves
}
