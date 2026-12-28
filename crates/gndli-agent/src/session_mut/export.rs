//! Diff `ProgramDb` segments against retained raw image bytes and export verified patched
//! binaries via `gndli_loader::patch_export_verified` (and `wasm32`-clean in-memory export).

#[cfg(not(target_arch = "wasm32"))]
use std::fs::{self, OpenOptions};
#[cfg(not(target_arch = "wasm32"))]
use std::io::{ErrorKind, Write as _};
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_core::ProgramView;
use gndli_loader::{
    LoadDiagnostic, PatchMode, PatchOp, apply_patches_bytes_with_mode, va_to_file_offset,
};
#[cfg(not(target_arch = "wasm32"))]
use gndli_loader::{PatchExportOptions, patch_export_verified};
use serde::{Deserialize, Serialize};

#[cfg(not(target_arch = "wasm32"))]
use crate::codec::encode_hex;
use crate::error::AgentError;
use crate::session::ProjectSession;

#[cfg(not(target_arch = "wasm32"))]
static PATCH_IN_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(not(target_arch = "wasm32"))]
struct TempFileGuard {
    path: PathBuf,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _rm = fs::remove_file(&self.path);
    }
}

/// Strongly-typed summary returned by [`ProjectSession::export_patched_binary`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchedBinaryExportDto {
    /// Destination path written.
    pub out_path: String,
    /// Final output file size in bytes.
    pub bytes_written: u64,
    /// Number of contiguous [`PatchOp`] spans exported.
    pub patch_count: usize,
    /// Total modified bytes across all exported patches.
    pub patched_bytes: usize,
    /// Lowercase hex SHA-256 digest verified on post-write readback.
    pub sha256: String,
    /// Lowercase hex BLAKE3 digest verified on post-write readback.
    pub blake3: String,
    /// Count of spans verified on pre-fixup/post-write readback.
    pub spans_verified: usize,
    /// Effective [`PatchMode`] applied.
    pub mode: PatchMode,
    /// Non-fatal container warnings (e.g. PE Authenticode cleared, Mach-O ad-hoc re-sign).
    pub warnings: Vec<LoadDiagnostic>,
}

/// Diff every initialized segment in `view` against `raw` and emit minimal contiguous
/// [`PatchOp`] spans ordered by ascending file offset.
pub(crate) fn compute_program_patch_ops(
    view: &ProgramView,
    raw: &[u8],
    mode: PatchMode,
) -> Result<Vec<PatchOp>, AgentError> {
    let mut ops: Vec<PatchOp> = Vec::new();
    let mut next_append_offset = raw.len() as u64;

    for seg in view.segments() {
        if seg.bytes.is_empty() {
            continue;
        }
        let mapped_fo = seg
            .file_offset
            .or_else(|| va_to_file_offset(raw, seg.range.start).unwrap_or(None));
        if let Some(fo) = mapped_fo {
            let Ok(start_u) = usize::try_from(fo) else {
                continue;
            };
            let overlap = raw.len().saturating_sub(start_u).min(seg.bytes.len());
            let mut idx = 0usize;
            while idx < overlap {
                if seg.bytes[idx] == raw[start_u + idx] {
                    idx += 1;
                    continue;
                }
                let run_start = idx;
                while idx < overlap && seg.bytes[idx] != raw[start_u + idx] {
                    idx += 1;
                }
                ops.push(PatchOp {
                    offset: fo.saturating_add(run_start as u64),
                    bytes: seg.bytes[run_start..idx].to_vec(),
                });
            }
            if seg.bytes.len() > overlap {
                if mode == PatchMode::GrowSegment {
                    let tail = &seg.bytes[overlap..];
                    let tail_off = fo.saturating_add(overlap as u64);
                    ops.push(PatchOp {
                        offset: tail_off,
                        bytes: tail.to_vec(),
                    });
                    next_append_offset =
                        next_append_offset.max(tail_off.saturating_add(tail.len() as u64));
                } else {
                    return Err(AgentError::InvalidArgument(format!(
                        "segment `{}` extends past original file length ({} B); use PatchMode::GrowSegment",
                        seg.name,
                        raw.len()
                    )));
                }
            }
        } else if mode == PatchMode::GrowSegment {
            ops.push(PatchOp {
                offset: next_append_offset,
                bytes: seg.bytes.to_vec(),
            });
            next_append_offset = next_append_offset.saturating_add(seg.bytes.len() as u64);
        } else {
            return Err(AgentError::InvalidArgument(format!(
                "segment `{}` ({} B) has no backing file offset; use PatchMode::GrowSegment to export added segments",
                seg.name,
                seg.bytes.len()
            )));
        }
    }

    ops.sort_by_key(|op| op.offset);
    for pair in ops.windows(2) {
        let prev_end = pair[0]
            .offset
            .checked_add(pair[0].bytes.len() as u64)
            .ok_or_else(|| {
                AgentError::InvalidArgument("patch span offset + length overflow".to_string())
            })?;
        if prev_end > pair[1].offset {
            return Err(AgentError::InvalidArgument(format!(
                "conflicting overlapping patch spans at file offsets {:#x}..{prev_end:#x} and {:#x}",
                pair[0].offset, pair[1].offset
            )));
        }
    }
    Ok(ops)
}

/// Diff active `ProgramDb` segments against retained `raw_image_bytes` into [`PatchOp`] spans.
pub(super) fn diff_program_patch_ops_inner(
    session: &ProjectSession,
    mode: PatchMode,
) -> Result<Vec<PatchOp>, AgentError> {
    let inner = session.lock()?;
    let view = inner.view()?;
    let raw = inner.raw_image_bytes.as_deref().ok_or_else(|| {
        AgentError::InvalidArgument(
            "export_patched_binary requires retained raw image bytes (load via load_binary_bytes/file)"
                .to_string(),
        )
    })?;
    compute_program_patch_ops(&view, raw, mode)
}

/// Apply active `ProgramDb` byte mutations to retained `raw_image_bytes` in memory (works on
/// `wasm32-unknown-unknown`), running ELF/PE/Mach-O container fixups when applicable.
pub(super) fn export_patched_binary_bytes_inner(
    session: &ProjectSession,
    mode: PatchMode,
) -> Result<(Vec<u8>, Vec<LoadDiagnostic>), AgentError> {
    let inner = session.lock()?;
    let view = inner.view()?;
    let raw = inner.raw_image_bytes.as_deref().ok_or_else(|| {
        AgentError::InvalidArgument(
            "export_patched_binary requires retained raw image bytes (load via load_binary_bytes/file)"
                .to_string(),
        )
    })?;
    let ops = compute_program_patch_ops(&view, raw, mode)?;
    Ok(apply_patches_bytes_with_mode(raw, &ops, mode)?)
}

/// Diff active `ProgramDb` segments against retained `raw_image_bytes` and atomically export
/// a readback-verified patched binary to `out_path` via [`patch_export_verified`].
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn export_patched_binary_inner(
    session: &ProjectSession,
    out_path: &Path,
    mode: PatchMode,
) -> Result<PatchedBinaryExportDto, AgentError> {
    let (sandbox, raw, ops) = {
        let inner = session.lock()?;
        let sandbox = inner.sandbox_mode;
        sandbox.check_host_write("export_patched_binary")?;
        let view = inner.view()?;
        let raw = inner.raw_image_bytes.clone().ok_or_else(|| {
            AgentError::InvalidArgument(
                "export_patched_binary requires retained raw image bytes (load via load_binary_bytes/file)"
                    .to_string(),
            )
        })?;
        let ops = compute_program_patch_ops(&view, &raw, mode)?;
        (sandbox, raw, ops)
    };
    let _checked = sandbox;
    let clean_out: PathBuf = out_path.components().collect();
    if let Ok(meta) = fs::symlink_metadata(&clean_out)
        && meta.file_type().is_symlink()
    {
        return Err(AgentError::InvalidArgument(format!(
            "refusing to write patched binary over symlink `{}`",
            out_path.display()
        )));
    }
    let _validated =
        crate::sandbox::validate_no_symlink_path(out_path, false).map_err(|err| match err {
            crate::sandbox::NoSymlinkPathError::Symlink(p) => AgentError::InvalidArgument(format!(
                "refusing to export patched binary through symlink `{}`",
                p.display()
            )),
            crate::sandbox::NoSymlinkPathError::ParentAfterMissing(p) => {
                AgentError::InvalidArgument(format!(
                    "refusing `..` after missing component in patched binary path `{}`",
                    p.display()
                ))
            }
            crate::sandbox::NoSymlinkPathError::NotADirectory(p) => {
                AgentError::InvalidArgument(format!(
                    "refusing to export patched binary through non-directory `{}`",
                    p.display()
                ))
            }
            crate::sandbox::NoSymlinkPathError::Io(io_err) => AgentError::Io(io_err),
        })?;
    let parent = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let resolved_parent = crate::sandbox::ensure_dir_no_symlink(parent, "patched binary")?;
    let file_name = clean_out.file_name().ok_or_else(|| {
        AgentError::InvalidArgument(format!(
            "patched binary path `{}` has no file name",
            out_path.display()
        ))
    })?;
    let resolved_out = resolved_parent.join(file_name);

    let pid = std::process::id();
    let mut tmp_in_opt: Option<(PathBuf, fs::File)> = None;
    for attempt in 0..4_096u32 {
        let seq = PATCH_IN_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = resolved_parent.join(format!(".gndli-patch-in-{pid}-{seq}-{attempt}.tmp"));
        let mut oo = OpenOptions::new();
        let _w = oo.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            let _m = oo.mode(0o600);
        }
        match oo.open(&cand) {
            Ok(f) => {
                tmp_in_opt = Some((cand, f));
                break;
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(AgentError::Io(err)),
        }
    }
    let (tmp_in_path, mut tmp_file) = tmp_in_opt.ok_or_else(|| {
        AgentError::InvalidArgument(
            "exhausted temporary filenames while staging patched binary input".to_string(),
        )
    })?;
    let _tmp_guard = TempFileGuard {
        path: tmp_in_path.clone(),
    };
    tmp_file.write_all(&raw)?;
    tmp_file.flush()?;
    drop(tmp_file);

    let patch_count = ops.len();
    let patched_bytes: usize = ops.iter().map(|op| op.bytes.len()).sum();
    let (res, readback) = patch_export_verified(
        &tmp_in_path,
        &resolved_out,
        &ops,
        PatchExportOptions {
            mode,
            allow_symlink: false,
        },
    )?;
    Ok(PatchedBinaryExportDto {
        out_path: res.out_path.display().to_string(),
        bytes_written: res.bytes_written,
        patch_count,
        patched_bytes,
        sha256: encode_hex(&readback.sha256),
        blake3: encode_hex(&readback.blake3),
        spans_verified: readback.spans_verified,
        mode: res.mode,
        warnings: res.warnings,
    })
}
