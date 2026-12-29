// SPDX-License-Identifier: MIT OR Apache-2.0
//! Handlers for `gndli patch` and `gndli asm`.

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};

use gndli_agent::gndli_sleigh::{Assembler, CompiledIsa, DisasmMode, Disassembler};
use gndli_agent::{
    AssembledInsn, MAX_LOAD_BYTES, ProjectSession, SandboxMode, apply_delta_patch,
    apply_patch_bytes_in_slice, assemble_insn, decode_hex, emit_detour_bytes, emit_nop_sled_bytes,
    encode_hex, resolve_patch_offset_strict, verify_expected_blake3,
};
use gndli_core::{ArchId, Endianness};
use gndli_loader::{
    BinaryFormat, LoadOptions, PatchMode, PatchOp, append_container_section_in_slice,
    detect_format, encode_bps, encode_ips, find_code_caves, is_macho_fat, load_bytes,
    parse_macho_fat,
};
#[cfg(not(target_arch = "wasm32"))]
use gndli_loader::{PatchExportOptions, patch_export_verified};

use crate::args::{has_implicit_isa_source, resolve_sleigh_dir_for};
use crate::args_patch::{AsmArgs, AsmOutputFormat, InjectPayload, PatchAction, PatchArgs};
use crate::commands::{read_regular_file_bounded_checked, read_regular_file_bounded_with_mode};
use crate::dto::{
    AsmOutput, CodeCaveDto, PatchApplyOutput, PatchCavesOutput, PatchInjectOutput, PatchSpanOutput,
};
use crate::error::CliError;
use crate::fs_safe::{
    copy_regular_atomic_no_symlink, ensure_dir_no_symlink, open_regular_nofollow,
    reject_non_regular_dest_if_exists, reject_symlink_ancestors, reject_symlink_if_exists,
    strip_trailing_seps, write_file_atomic_no_symlink, write_file_atomic_no_symlink_with_mode,
};

/// Maximum assembly source text read from `--file` or stdin (`4 MiB`).
const MAX_ASM_SOURCE_BYTES: usize = 4 * 1024 * 1024;

/// Streaming read buffer size (`64 KiB`) for `O(1)`-RAM BLAKE3 readback verification.
const STREAM_BUF_BYTES: usize = 64 * 1024;

struct StreamDigest {
    len: u64,
    hash: blake3::Hash,
}

#[derive(Default)]
struct EncodedDeltas {
    bps: Option<Vec<u8>>,
    ips: Option<Vec<u8>>,
}

struct DeltaOutputs {
    bps_bytes: Option<usize>,
    ips_bytes: Option<usize>,
}

struct WrittenPatchSummary {
    bytes_written: u64,
    output_len: u64,
    blake3_hex: String,
    warnings: Vec<String>,
    readback_verified: bool,
    spans_verified: usize,
    backup_path: Option<PathBuf>,
    deltas: DeltaOutputs,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct DevIno {
    dev: u64,
    ino: u64,
}

struct PathIdentity {
    label: &'static str,
    norm: PathBuf,
    dev_ino: Option<DevIno>,
}

impl PathIdentity {
    fn from_path(label: &'static str, raw: &Path, cwd: &Path) -> Self {
        let clean = strip_trailing_seps(raw);
        let abs = if clean.is_absolute() {
            clean
        } else {
            cwd.join(clean)
        };
        let norm = normalize_parent_plus_name(&abs);
        let dev_ino = read_dev_ino(&abs);
        Self {
            label,
            norm,
            dev_ino,
        }
    }

    fn collides_with(&self, other: &Self) -> bool {
        if self.norm == other.norm {
            return true;
        }
        matches!((self.dev_ino, other.dev_ino), (Some(a), Some(b)) if a == b)
    }
}

fn read_dev_ino(path: &Path) -> Option<DevIno> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let Ok(meta) = fs::symlink_metadata(path) else {
            return None;
        };
        Some(DevIno {
            dev: meta.dev(),
            ino: meta.ino(),
        })
    }
    #[cfg(not(unix))]
    {
        let _unused = path;
        None
    }
}

fn normalize_parent_plus_name(abs: &Path) -> PathBuf {
    use std::path::Component;
    let mut lex = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                let _popped = lex.pop();
            }
            other => lex.push(other.as_os_str()),
        }
    }
    let Some(name) = lex.file_name().map(std::ffi::OsStr::to_os_string) else {
        return lex;
    };
    let mut tail = vec![name];
    let mut cur = lex.parent();
    while let Some(parent) = cur {
        if let Ok(mut canon) = fs::canonicalize(parent) {
            for part in tail.into_iter().rev() {
                canon.push(part);
            }
            return canon;
        }
        let Some(pname) = parent.file_name() else {
            break;
        };
        tail.push(pname.to_os_string());
        cur = parent.parent();
    }
    lex
}

/// Reject aliasing among `{--out, --out.bak, --bps-out, --ips-out}` and between auxiliary writes
/// `{--out.bak, --bps-out, --ips-out}` and inputs `{<input>, --apply, --payload-file}`.
/// (Explicit `--out == <input>` remains permitted for atomic in-place patching.)
fn check_patch_path_aliasing(args: &PatchArgs) -> Result<(), CliError> {
    let cwd = std::env::current_dir()?;
    let mut sinks = Vec::new();
    let mut aux_sinks = Vec::new();
    if let Some(ref out) = args.out {
        sinks.push(PathIdentity::from_path("--out", out, &cwd));
        if args.backup {
            let bak = backup_path_for(out);
            sinks.push(PathIdentity::from_path("--backup (.bak)", &bak, &cwd));
            aux_sinks.push(PathIdentity::from_path("--backup (.bak)", &bak, &cwd));
        }
    }
    if let Some(ref bps) = args.bps_out {
        sinks.push(PathIdentity::from_path("--bps-out", bps, &cwd));
        aux_sinks.push(PathIdentity::from_path("--bps-out", bps, &cwd));
    }
    if let Some(ref ips) = args.ips_out {
        sinks.push(PathIdentity::from_path("--ips-out", ips, &cwd));
        aux_sinks.push(PathIdentity::from_path("--ips-out", ips, &cwd));
    }
    for i in 0..sinks.len() {
        for j in (i + 1)..sinks.len() {
            if sinks[i].collides_with(&sinks[j]) {
                return Err(CliError::usage(format!(
                    "patch output path collision between {} and {}",
                    sinks[i].label, sinks[j].label
                )));
            }
        }
    }
    let mut inputs = vec![PathIdentity::from_path("<input>", &args.input, &cwd)];
    match &args.action {
        PatchAction::Apply { patch_file } => {
            inputs.push(PathIdentity::from_path("--apply", patch_file, &cwd));
        }
        PatchAction::Inject {
            payload: InjectPayload::File(pf),
            ..
        } => {
            inputs.push(PathIdentity::from_path("--payload-file", pf, &cwd));
        }
        _ => {}
    }
    for sink in &aux_sinks {
        for inp in &inputs {
            if sink.collides_with(inp) {
                return Err(CliError::usage(format!(
                    "patch {} must not alias input {}",
                    sink.label, inp.label
                )));
            }
        }
    }
    Ok(())
}

fn write_json<W: Write, T: serde::Serialize>(out: &mut W, value: &T) -> Result<(), CliError> {
    serde_json::to_writer_pretty(&mut *out, value)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

fn patch_mode_str(mode: PatchMode) -> &'static str {
    match mode {
        PatchMode::InPlace => "in-place",
        PatchMode::GrowSegment => "grow-segment",
    }
}

fn stream_blake3_nofollow(path: &Path) -> Result<StreamDigest, CliError> {
    let mut file = open_regular_nofollow(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; STREAM_BUF_BYTES];
    let mut total = 0u64;
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let _h = hasher.update(&buf[..n]);
                total = total.saturating_add(n as u64);
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(CliError::Io(err)),
        }
    }
    Ok(StreamDigest {
        len: total,
        hash: hasher.finalize(),
    })
}

fn verify_written_blake3(dest: &Path, expected: &[u8]) -> Result<String, CliError> {
    let expected_hash = blake3::hash(expected);
    let actual = stream_blake3_nofollow(dest)?;
    if actual.len != expected.len() as u64 || actual.hash != expected_hash {
        return Err(CliError::runtime(format!(
            "post-write readback verification failed for `{}` (expected {} bytes / {}, got {} bytes / {})",
            dest.display(),
            expected.len(),
            encode_hex(expected_hash.as_bytes()),
            actual.len,
            encode_hex(actual.hash.as_bytes())
        )));
    }
    Ok(encode_hex(actual.hash.as_bytes()))
}

fn backup_path_for(dest: &Path) -> PathBuf {
    let clean = strip_trailing_seps(dest);
    let mut name: OsString = clean.as_os_str().to_os_string();
    name.push(".bak");
    PathBuf::from(name)
}

fn prepare_dest_and_backup(dest: &Path, backup: bool) -> Result<Option<PathBuf>, CliError> {
    reject_non_regular_dest_if_exists(dest)?;
    let clean = strip_trailing_seps(dest);
    reject_symlink_ancestors(&clean)?;
    let exists = match fs::symlink_metadata(&clean) {
        Ok(_) => true,
        Err(err) if err.kind() == ErrorKind::NotFound => false,
        Err(err) => return Err(CliError::Io(err)),
    };
    if backup && exists {
        let bak = backup_path_for(&clean);
        reject_non_regular_dest_if_exists(&bak)?;
    }
    let parent = clean
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    ensure_dir_no_symlink(parent)?;
    if backup && exists {
        let bak = backup_path_for(&clean);
        copy_regular_atomic_no_symlink(&clean, &bak)?;
        return Ok(Some(bak));
    }
    Ok(None)
}

fn encode_optional_deltas(
    args: &PatchArgs,
    orig: &[u8],
    patched: &[u8],
) -> Result<EncodedDeltas, CliError> {
    let bps = if args.bps_out.is_some() {
        Some(encode_bps(orig, patched, b"gndli")?)
    } else {
        None
    };
    let ips = if args.ips_out.is_some() {
        Some(encode_ips(orig, patched)?)
    } else {
        None
    };
    Ok(EncodedDeltas { bps, ips })
}

fn commit_optional_deltas(
    args: &PatchArgs,
    encoded: &EncodedDeltas,
) -> Result<DeltaOutputs, CliError> {
    let bps_bytes = encoded.bps.as_ref().map(Vec::len);
    let ips_bytes = encoded.ips.as_ref().map(Vec::len);
    if !args.dry_run {
        if let (Some(bps_path), Some(bps)) = (&args.bps_out, &encoded.bps) {
            write_file_atomic_no_symlink(bps_path, bps)?;
        }
        if let (Some(ips_path), Some(ips)) = (&args.ips_out, &encoded.ips) {
            write_file_atomic_no_symlink(ips_path, ips)?;
        }
    }
    Ok(DeltaOutputs {
        bps_bytes,
        ips_bytes,
    })
}

struct CliAsmOpts<'a> {
    sleigh_dir: Option<&'a Path>,
    cache: Option<&'a Path>,
    verify: Option<bool>,
    allow_cache_write: bool,
    sandbox: SandboxMode,
}

fn assemble_for_cli(
    arch: ArchId,
    addr: u64,
    insn: &str,
    opts: &CliAsmOpts<'_>,
) -> Result<AssembledInsn, CliError> {
    let want_verify = match opts.verify {
        Some(explicit) => explicit,
        None => opts.sleigh_dir.is_some() || opts.cache.is_some(),
    };
    if !want_verify {
        return Ok(AssembledInsn {
            bytes: assemble_insn(arch, addr, insn)?,
            verified: false,
        });
    }
    let session = ProjectSession::with_paths(
        resolve_sleigh_dir_for(opts.sleigh_dir, opts.sandbox),
        opts.cache.map(PathBuf::from),
    );
    session.set_sandbox_mode(opts.sandbox)?;
    Ok(session.assemble_insn_with_session(
        arch,
        addr,
        insn,
        Some(true),
        opts.allow_cache_write,
        opts.sandbox,
    )?)
}

fn detect_arch_from_bytes(
    bytes: &[u8],
    explicit: Option<ArchId>,
    fat_slice: Option<usize>,
) -> Result<ArchId, CliError> {
    if let Some(arch) = explicit {
        return Ok(arch);
    }
    let target = if let Some(idx) = fat_slice {
        if !is_macho_fat(bytes) {
            return Err(CliError::runtime(
                "--fat-slice is only valid for Fat Mach-O images",
            ));
        }
        let (_is_64, slices) = parse_macho_fat(bytes)?;
        let slice = slices.get(idx).ok_or_else(|| {
            CliError::runtime(format!(
                "fat slice index {idx} out of range (image has {} slice(s))",
                slices.len()
            ))
        })?;
        let start = usize::try_from(slice.offset)
            .map_err(|_err| CliError::runtime("fat slice offset overflows usize"))?;
        let end_u64 = slice
            .offset
            .checked_add(slice.size)
            .ok_or_else(|| CliError::runtime("fat slice end overflows u64"))?;
        let end = usize::try_from(end_u64)
            .map_err(|_err| CliError::runtime("fat slice end overflows usize"))?;
        bytes
            .get(start..end)
            .ok_or_else(|| CliError::runtime("fat slice range exceeds file length"))?
    } else {
        bytes
    };
    let (_db, rep) = load_bytes(target, &LoadOptions::default())?;
    if rep.endian != Endianness::Little {
        return Err(CliError::runtime(format!(
            "MiniAssembler only emits little-endian instructions (target `{}` is {})",
            rep.arch, rep.endian
        )));
    }
    Ok(rep.arch)
}

pub(crate) fn cmd_patch<W: Write>(args: &PatchArgs, out: &mut W) -> Result<(), CliError> {
    if args.bps_out.is_some() {
        args.sandbox.check_host_write("--bps-out")?;
    }
    if args.ips_out.is_some() {
        args.sandbox.check_host_write("--ips-out")?;
    }
    if args.backup {
        args.sandbox.check_host_write("--backup")?;
    }
    check_patch_path_aliasing(args)?;
    reject_symlink_if_exists(&args.input)?;
    args.sandbox.check_regular_input(&args.input)?;

    // True O(1)-RAM streaming fast path via `patch_export_verified` (`StreamingCopyOnWrite` +
    // atomic sibling temp + post-write readback). `--secure`, `--expected-blake3`, `--backup`,
    // and delta outputs use the single-open `O_NOFOLLOW` buffered path below so no re-open TOCTOU
    // or premature `.bak` overwrite can occur.
    #[cfg(not(target_arch = "wasm32"))]
    if !args.dry_run
        && !args.sandbox.is_secure()
        && args.expected_blake3.is_none()
        && !args.backup
        && args.file_offset
        && args.fat_slice.is_none()
        && args.patch_mode == PatchMode::InPlace
        && args.bps_out.is_none()
        && args.ips_out.is_none()
        && let Some(ref dest) = args.out
        && let Some(prepared) = try_prepare_streaming_op(args)?
    {
        let src_len = open_regular_nofollow(&args.input)?.metadata()?.len();
        let end = prepared
            .at
            .checked_add(prepared.bytes.len() as u64)
            .ok_or_else(|| CliError::runtime("patch offset + len overflow"))?;
        if end > src_len {
            return Err(CliError::runtime(format!(
                "in-place patch [{:#x}, {end:#x}) exceeds file length {src_len:#x}",
                prepared.at
            )));
        }
        let backup_path = prepare_dest_and_backup(dest, false)?;
        let op = PatchOp {
            offset: prepared.at,
            bytes: prepared.bytes.clone(),
        };
        let (res, readback) = patch_export_verified(
            &args.input,
            dest,
            std::slice::from_ref(&op),
            PatchExportOptions {
                mode: PatchMode::InPlace,
                allow_symlink: false,
            },
        )?;
        let summary = WrittenPatchSummary {
            bytes_written: res.bytes_written,
            output_len: res.bytes_written,
            blake3_hex: encode_hex(&readback.blake3),
            warnings: res.warnings.into_iter().map(|w| w.message).collect(),
            readback_verified: true,
            spans_verified: readback.spans_verified,
            backup_path,
            deltas: DeltaOutputs {
                bps_bytes: None,
                ips_bytes: None,
            },
        };
        return emit_span_patch_report(
            args,
            prepared.at,
            prepared.at,
            &prepared.bytes,
            prepared.asm_verified,
            &summary,
            out,
        );
    }

    let loaded = read_regular_file_bounded_with_mode(&args.input, MAX_LOAD_BYTES, args.sandbox)?;
    let bytes = loaded.bytes;
    let orig_mode = loaded.mode;
    if let Some(ref expected) = args.expected_blake3 {
        verify_expected_blake3(&bytes, expected)?;
    }

    match &args.action {
        PatchAction::Caves { min_len } => cmd_patch_caves(args, &bytes, *min_len, out),
        PatchAction::Apply { patch_file } => {
            cmd_patch_apply(args, &bytes, orig_mode, patch_file, out)
        }
        PatchAction::Inject {
            section_name,
            payload,
            perms,
        } => cmd_patch_inject(args, &bytes, orig_mode, section_name, payload, *perms, out),
        PatchAction::Hex { at, hex } => {
            let patch_bytes = decode_hex(hex)?;
            apply_cli_span_patch(args, &bytes, orig_mode, *at, patch_bytes, None, out)
        }
        PatchAction::Asm { at, insn } => {
            let arch = detect_arch_from_bytes(&bytes, args.arch, args.fat_slice)?;
            let assembled = assemble_for_cli(
                arch,
                *at,
                insn,
                &CliAsmOpts {
                    sleigh_dir: args.sleigh_dir.as_deref(),
                    cache: args.cache.as_deref(),
                    verify: args.verify,
                    allow_cache_write: !args.dry_run,
                    sandbox: args.sandbox,
                },
            )?;
            apply_cli_span_patch(
                args,
                &bytes,
                orig_mode,
                *at,
                assembled.bytes,
                Some(assembled.verified),
                out,
            )
        }
        PatchAction::Nop { at, len } => {
            let arch = detect_arch_from_bytes(&bytes, args.arch, args.fat_slice)?;
            let patch_bytes = emit_nop_sled_bytes(arch, *len)?;
            apply_cli_span_patch(args, &bytes, orig_mode, *at, patch_bytes, None, out)
        }
        PatchAction::Detour { at, to_va } => {
            if args.file_offset
                && (is_macho_fat(&bytes) || detect_format(&bytes) != BinaryFormat::Raw)
            {
                return Err(CliError::usage(
                    "patch --detour cannot be combined with --file-offset on structured containers (pass the source virtual address via --at so PC-relative displacement is accurate)",
                ));
            }
            let arch = detect_arch_from_bytes(&bytes, args.arch, args.fat_slice)?;
            let patch_bytes = emit_detour_bytes(arch, *at, *to_va)?;
            apply_cli_span_patch(args, &bytes, orig_mode, *at, patch_bytes, None, out)
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct PreparedSpan {
    at: u64,
    bytes: Vec<u8>,
    asm_verified: Option<bool>,
}

#[cfg(not(target_arch = "wasm32"))]
fn try_prepare_streaming_op(args: &PatchArgs) -> Result<Option<PreparedSpan>, CliError> {
    match &args.action {
        PatchAction::Hex { at, hex } => Ok(Some(PreparedSpan {
            at: *at,
            bytes: decode_hex(hex)?,
            asm_verified: None,
        })),
        PatchAction::Asm { at, insn } => {
            let Some(arch) = args.arch else {
                return Ok(None);
            };
            let assembled = assemble_for_cli(
                arch,
                *at,
                insn,
                &CliAsmOpts {
                    sleigh_dir: args.sleigh_dir.as_deref(),
                    cache: args.cache.as_deref(),
                    verify: args.verify,
                    allow_cache_write: !args.dry_run,
                    sandbox: args.sandbox,
                },
            )?;
            Ok(Some(PreparedSpan {
                at: *at,
                bytes: assembled.bytes,
                asm_verified: Some(assembled.verified),
            }))
        }
        PatchAction::Nop { at, len } => {
            let Some(arch) = args.arch else {
                return Ok(None);
            };
            Ok(Some(PreparedSpan {
                at: *at,
                bytes: emit_nop_sled_bytes(arch, *len)?,
                asm_verified: None,
            }))
        }
        PatchAction::Detour { .. }
        | PatchAction::Apply { .. }
        | PatchAction::Inject { .. }
        | PatchAction::Caves { .. } => Ok(None),
    }
}

struct CommittedOutput {
    bytes_written: u64,
    blake3_hex: String,
    readback_verified: bool,
    backup_path: Option<PathBuf>,
    deltas: DeltaOutputs,
}

fn commit_buffered_output(
    args: &PatchArgs,
    orig_bytes: &[u8],
    patched: &[u8],
    orig_mode: Option<u32>,
) -> Result<CommittedOutput, CliError> {
    // Encode optional deltas and validate delta destinations before touching `--out` or `.bak`.
    let encoded = encode_optional_deltas(args, orig_bytes, patched)?;
    if !args.dry_run {
        if let Some(ref bps_path) = args.bps_out {
            reject_non_regular_dest_if_exists(bps_path)?;
        }
        if let Some(ref ips_path) = args.ips_out {
            reject_non_regular_dest_if_exists(ips_path)?;
        }
    }
    let mut backup_path = None;
    let mut readback_verified = false;
    let mut bytes_written = 0u64;
    let blake3_hex = if !args.dry_run
        && let Some(ref dest) = args.out
    {
        backup_path = prepare_dest_and_backup(dest, args.backup)?;
        write_file_atomic_no_symlink_with_mode(dest, patched, orig_mode)?;
        readback_verified = true;
        bytes_written = patched.len() as u64;
        verify_written_blake3(dest, patched)?
    } else {
        encode_hex(blake3::hash(patched).as_bytes())
    };
    let deltas = commit_optional_deltas(args, &encoded)?;
    Ok(CommittedOutput {
        bytes_written,
        blake3_hex,
        readback_verified,
        backup_path,
        deltas,
    })
}

fn cmd_patch_caves<W: Write>(
    args: &PatchArgs,
    bytes: &[u8],
    min_len: usize,
    out: &mut W,
) -> Result<(), CliError> {
    let (db, _rep) = load_bytes(bytes, &LoadOptions::default())?;
    let caves: Vec<CodeCaveDto> = find_code_caves(&db.view(), min_len)
        .into_iter()
        .map(|c| CodeCaveDto {
            addr: format!("{:#x}", c.addr.offset),
            file_offset: c.file_offset.map(|o| format!("{o:#x}")),
            len: c.len,
            fill_byte: format!("0x{:02x}", c.fill_byte),
        })
        .collect();
    if args.json {
        write_json(
            out,
            &PatchCavesOutput {
                input: args.input.display().to_string(),
                min_len,
                count: caves.len(),
                caves,
            },
        )
    } else {
        writeln!(out, "caves: {} (min_len={min_len})", caves.len())?;
        for c in &caves {
            writeln!(
                out,
                "  {} (off={}) len={} fill={}",
                c.addr,
                c.file_offset.as_deref().unwrap_or("none"),
                c.len,
                c.fill_byte
            )?;
        }
        out.flush()?;
        Ok(())
    }
}

fn cmd_patch_apply<W: Write>(
    args: &PatchArgs,
    orig_bytes: &[u8],
    orig_mode: Option<u32>,
    patch_file: &Path,
    out: &mut W,
) -> Result<(), CliError> {
    let delta = read_regular_file_bounded_checked(patch_file, MAX_LOAD_BYTES, args.sandbox)?;
    let applied = apply_delta_patch(orig_bytes, &delta, "auto")?;
    let CommittedOutput {
        bytes_written,
        blake3_hex,
        readback_verified,
        backup_path,
        deltas,
    } = commit_buffered_output(args, orig_bytes, &applied.bytes, orig_mode)?;
    if args.json {
        write_json(
            out,
            &PatchApplyOutput {
                action: "apply",
                delta_format: applied.format,
                patch_file: patch_file.display().to_string(),
                input: args.input.display().to_string(),
                output: args.out.as_ref().map(|p| p.display().to_string()),
                dry_run: args.dry_run,
                backup: backup_path.as_ref().map(|p| p.display().to_string()),
                bytes_written,
                output_len: applied.bytes.len() as u64,
                blake3: blake3_hex,
                readback_verified,
                bps_out: args.bps_out.as_ref().map(|p| p.display().to_string()),
                bps_bytes: deltas.bps_bytes,
                ips_out: args.ips_out.as_ref().map(|p| p.display().to_string()),
                ips_bytes: deltas.ips_bytes,
            },
        )
    } else {
        writeln!(
            out,
            "{} {} patch {} -> {} ({} bytes, blake3={blake3_hex})",
            if args.dry_run { "dry-run" } else { "applied" },
            applied.format,
            patch_file.display(),
            args.out
                .as_ref()
                .map_or_else(|| "(none)".to_string(), |p| p.display().to_string()),
            applied.bytes.len()
        )?;
        out.flush()?;
        Ok(())
    }
}

fn cmd_patch_inject<W: Write>(
    args: &PatchArgs,
    orig_bytes: &[u8],
    orig_mode: Option<u32>,
    section_name: &str,
    payload: &InjectPayload,
    perms: gndli_core::Perms,
    out: &mut W,
) -> Result<(), CliError> {
    let payload_bytes = match payload {
        InjectPayload::Hex(h) => decode_hex(h)?,
        InjectPayload::File(p) => {
            read_regular_file_bounded_checked(p, MAX_LOAD_BYTES, args.sandbox)?
        }
    };
    let (patched, info) = append_container_section_in_slice(
        orig_bytes,
        section_name,
        &payload_bytes,
        perms,
        args.fat_slice,
    )?;
    let warnings: Vec<String> = info.warnings.into_iter().map(|w| w.message).collect();
    let CommittedOutput {
        bytes_written,
        blake3_hex,
        readback_verified,
        backup_path,
        deltas,
    } = commit_buffered_output(args, orig_bytes, &patched, orig_mode)?;
    if args.json {
        write_json(
            out,
            &PatchInjectOutput {
                action: "inject",
                format: info.format.to_string().to_ascii_lowercase(),
                section_name,
                input: args.input.display().to_string(),
                output: args.out.as_ref().map(|p| p.display().to_string()),
                dry_run: args.dry_run,
                backup: backup_path.as_ref().map(|p| p.display().to_string()),
                file_offset: format!("{:#x}", info.file_offset),
                vaddr: format!("{:#x}", info.vaddr),
                payload_len: info.payload_len,
                bytes_written,
                output_len: patched.len() as u64,
                blake3: blake3_hex,
                readback_verified,
                warnings,
                bps_out: args.bps_out.as_ref().map(|p| p.display().to_string()),
                bps_bytes: deltas.bps_bytes,
                ips_out: args.ips_out.as_ref().map(|p| p.display().to_string()),
                ips_bytes: deltas.ips_bytes,
            },
        )
    } else {
        writeln!(
            out,
            "{} section `{section_name}` ({} bytes @ vaddr={:#x}, off={:#x}) -> {} (blake3={blake3_hex})",
            if args.dry_run {
                "dry-run inject"
            } else {
                "injected"
            },
            info.payload_len,
            info.vaddr,
            info.file_offset,
            args.out
                .as_ref()
                .map_or_else(|| "(none)".to_string(), |p| p.display().to_string()),
        )?;
        for w in &warnings {
            writeln!(out, "warning: {w}")?;
        }
        out.flush()?;
        Ok(())
    }
}

fn apply_cli_span_patch<W: Write>(
    args: &PatchArgs,
    orig_bytes: &[u8],
    orig_mode: Option<u32>,
    at: u64,
    patch_bytes: Vec<u8>,
    asm_verified: Option<bool>,
    out: &mut W,
) -> Result<(), CliError> {
    let offset = resolve_patch_offset_strict(
        orig_bytes,
        at,
        patch_bytes.len(),
        args.file_offset,
        args.fat_slice,
        args.patch_mode,
    )?;
    let op = PatchOp {
        offset,
        bytes: patch_bytes.clone(),
    };
    // Reuse the already-read, `O_NOFOLLOW`-verified `orig_bytes` (no TOCTOU re-open of
    // `args.input`), and compute `patched` + deltas before touching `--out` or `.bak`.
    let (patched, diags) =
        apply_patch_bytes_in_slice(orig_bytes, &op, args.patch_mode, args.fat_slice)?;
    let warnings: Vec<String> = diags.into_iter().map(|w| w.message).collect();
    let CommittedOutput {
        bytes_written,
        blake3_hex,
        readback_verified,
        backup_path,
        deltas,
    } = commit_buffered_output(args, orig_bytes, &patched, orig_mode)?;
    let summary = WrittenPatchSummary {
        bytes_written,
        output_len: patched.len() as u64,
        blake3_hex,
        warnings,
        readback_verified,
        spans_verified: usize::from(readback_verified && !patch_bytes.is_empty()),
        backup_path,
        deltas,
    };
    emit_span_patch_report(args, at, offset, &patch_bytes, asm_verified, &summary, out)
}

fn emit_span_patch_report<W: Write>(
    args: &PatchArgs,
    at: u64,
    offset: u64,
    patch_bytes: &[u8],
    asm_verified: Option<bool>,
    summary: &WrittenPatchSummary,
    out: &mut W,
) -> Result<(), CliError> {
    let mode_str = patch_mode_str(args.patch_mode);
    if args.json {
        let payload = PatchSpanOutput {
            input: args.input.display().to_string(),
            output: args.out.as_ref().map(|p| p.display().to_string()),
            patch_mode: mode_str,
            dry_run: args.dry_run,
            backup: summary
                .backup_path
                .as_ref()
                .map(|p| p.display().to_string()),
            at: format!("{at:#x}"),
            file_offset: format!("{offset:#x}"),
            fat_slice: args.fat_slice,
            patched_bytes: patch_bytes.len(),
            bytes_hex: encode_hex(patch_bytes),
            bytes_written: summary.bytes_written,
            output_len: summary.output_len,
            blake3: &summary.blake3_hex,
            readback_verified: summary.readback_verified,
            spans_verified: summary.spans_verified,
            warnings: &summary.warnings,
            bps_out: args.bps_out.as_ref().map(|p| p.display().to_string()),
            bps_bytes: summary.deltas.bps_bytes,
            ips_out: args.ips_out.as_ref().map(|p| p.display().to_string()),
            ips_bytes: summary.deltas.ips_bytes,
            asm_verified,
        };
        return write_json(out, &payload);
    }
    let target_label = if args.dry_run {
        "(dry-run)".to_string()
    } else if let Some(ref p) = args.out {
        p.display().to_string()
    } else if args.bps_out.is_some() && args.ips_out.is_none() {
        "(bps-only)".to_string()
    } else if args.ips_out.is_some() && args.bps_out.is_none() {
        "(ips-only)".to_string()
    } else {
        "(delta-only)".to_string()
    };
    writeln!(
        out,
        "{} {} bytes at {offset:#x} -> {target_label} (mode={mode_str}, blake3={})",
        if args.dry_run { "dry-run" } else { "patched" },
        patch_bytes.len(),
        summary.blake3_hex,
    )?;
    if let Some(ref bak) = summary.backup_path {
        writeln!(out, "backup: {}", bak.display())?;
    }
    if !args.dry_run {
        if let (Some(bp), Some(n)) = (&args.bps_out, summary.deltas.bps_bytes) {
            writeln!(out, "wrote BPS1 delta {} ({n} bytes)", bp.display())?;
        }
        if let (Some(ip), Some(n)) = (&args.ips_out, summary.deltas.ips_bytes) {
            writeln!(out, "wrote IPS delta {} ({n} bytes)", ip.display())?;
        }
    }
    out.flush()?;
    Ok(())
}

pub(crate) fn load_isa_for_spec(
    arch: Option<ArchId>,
    arch_spec: &str,
    sleigh_dir: Option<&Path>,
    cache: Option<&Path>,
    sandbox: SandboxMode,
) -> Result<std::sync::Arc<CompiledIsa>, CliError> {
    if let Some(a) = arch {
        let session = ProjectSession::with_paths(
            resolve_sleigh_dir_for(sleigh_dir, sandbox),
            cache.map(PathBuf::from),
        );
        session.set_sandbox_mode(sandbox)?;
        let opts = LoadOptions {
            arch: Some(a),
            base_addr: Some(0),
            format_override: Some(BinaryFormat::Raw),
            ..LoadOptions::default()
        };
        let (_rep, _isa_loaded, _note) = session.load_binary_bytes(&[0u8], &opts, true)?;
        return Ok(session.ensure_isa()?);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use gndli_agent::AgentError;
        use gndli_agent::session::load_language_from_default_sources;
        let Some(dir) = resolve_sleigh_dir_for(sleigh_dir, sandbox) else {
            return load_language_from_default_sources(arch_spec, cache, sandbox).map_err(|err| {
                match err {
                    AgentError::NoIsaLoaded(msg) => CliError::runtime(format!(
                        "SLEIGH language ID `{arch_spec}` requires --sleigh-dir or GONDELI_SLEIGH_DIR ({msg})"
                    )),
                    other => CliError::runtime(format!("SLEIGH load failed: {other}")),
                }
            });
        };
        sandbox.check_regular_dir(&dir)?;
        if sandbox.is_secure() {
            reject_symlink_ancestors(&dir)?;
        }
        let writable_cache = if sandbox.is_secure() { None } else { cache };
        let dis = Disassembler::from_sleigh_dir(arch_spec, &dir, writable_cache)
            .map_err(|err| CliError::runtime(format!("SLEIGH load failed: {err}")))?;
        Ok(std::sync::Arc::clone(dis.isa()))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _unused = (arch_spec, sleigh_dir, cache, sandbox);
        Err(CliError::runtime(
            "SLEIGH language ID loading requires a non-wasm32 host target",
        ))
    }
}

fn read_asm_source(args: &AsmArgs) -> Result<String, CliError> {
    let Some(ref path) = args.file else {
        return Ok(args.insn.clone());
    };
    if path == Path::new("-") {
        let mut raw = Vec::new();
        let cap = (MAX_ASM_SOURCE_BYTES as u64).saturating_add(1);
        std::io::stdin().take(cap).read_to_end(&mut raw)?;
        if raw.len() > MAX_ASM_SOURCE_BYTES {
            return Err(CliError::runtime(format!(
                "assembly stdin exceeds maximum size of {MAX_ASM_SOURCE_BYTES} bytes"
            )));
        }
        return String::from_utf8(raw)
            .map_err(|_err| CliError::runtime("assembly stdin must be valid UTF-8"));
    }
    let raw = read_regular_file_bounded_checked(path, MAX_ASM_SOURCE_BYTES, args.sandbox)?;
    String::from_utf8(raw)
        .map_err(|_err| CliError::runtime("assembly input file must be valid UTF-8"))
}

fn write_asm_c_array<W: Write>(bytes: &[u8], out: &mut W) -> Result<(), CliError> {
    write!(out, "const unsigned char shellcode[{}] = {{", bytes.len())?;
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 {
            write!(out, ", ")?;
        }
        write!(out, "0x{b:02x}")?;
    }
    writeln!(out, "}};")?;
    Ok(())
}

fn write_asm_py_bytes<W: Write>(bytes: &[u8], out: &mut W) -> Result<(), CliError> {
    write!(out, "shellcode = b\"")?;
    for &b in bytes {
        write!(out, "\\x{b:02x}")?;
    }
    writeln!(out, "\"")?;
    Ok(())
}

fn build_isa_assembler(args: &AsmArgs) -> Result<Assembler, CliError> {
    let isa = load_isa_for_spec(
        args.arch,
        &args.arch_spec,
        args.sleigh_dir.as_deref(),
        args.cache.as_deref(),
        args.sandbox,
    )?;
    let mut asm = Assembler::with_isa(isa)
        .map_err(|err| CliError::runtime(format!("assembler init failed: {err}")))?;
    if args.arch == Some(ArchId::Thumb) {
        asm.set_mode(DisasmMode::THUMB)
            .map_err(|err| CliError::runtime(format!("assembler mode failed: {err}")))?;
    } else if args.arch == Some(ArchId::Arm) {
        asm.set_mode(DisasmMode::ARM)
            .map_err(|err| CliError::runtime(format!("assembler mode failed: {err}")))?;
    }
    Ok(asm)
}

pub(crate) fn cmd_asm<W: Write>(args: &AsmArgs, out: &mut W) -> Result<(), CliError> {
    let source = read_asm_source(args)?;
    let has_isa_hint = args.cache.is_some()
        || resolve_sleigh_dir_for(args.sleigh_dir.as_deref(), args.sandbox).is_some()
        || has_implicit_isa_source(args.sandbox);
    let explicit_specs = args.sleigh_dir.is_some() || args.cache.is_some();

    let force_isa = args.sleigh_asm == Some(true)
        || args.arch.is_none()
        || args.verify == Some(true)
        || (args.sleigh_asm.is_none() && args.verify.is_none() && explicit_specs);

    let (assembled, verified) = if force_isa {
        let asm = build_isa_assembler(args)?;
        let code = asm
            .assemble(args.addr, &source)
            .map_err(|err| CliError::runtime(format!("assemble failed: {err}")))?;
        (code, true)
    } else {
        let Some(arch) = args.arch else {
            return Err(CliError::usage(format!(
                "SLEIGH language ID `{}` requires --sleigh-asm with --sleigh-dir",
                args.arch_spec
            )));
        };
        let t1 = Assembler::new(arch).assemble(args.addr, &source);
        match t1 {
            Ok(code) => (code, false),
            Err(t1_err) if args.sleigh_asm != Some(false) && has_isa_hint => {
                let asm = build_isa_assembler(args)?;
                let code = asm.assemble(args.addr, &source).map_err(|t2_err| {
                    CliError::runtime(format!(
                        "assemble failed: {t1_err} (sleigh fallback: {t2_err})"
                    ))
                })?;
                (code, true)
            }
            Err(t1_err) => {
                return Err(CliError::runtime(format!("assemble failed: {t1_err}")));
            }
        }
    };

    let hex = encode_hex(&assembled.bytes);
    let eff_format = if args.json {
        AsmOutputFormat::Json
    } else {
        args.format
    };
    match eff_format {
        AsmOutputFormat::Json => {
            let arch_label = args
                .arch
                .map_or_else(|| args.arch_spec.clone(), |a| a.to_string());
            write_json(
                out,
                &AsmOutput {
                    arch: arch_label,
                    addr: format!("{:#x}", args.addr),
                    insn: source,
                    len: assembled.bytes.len(),
                    hex,
                    verified,
                    statements: assembled.statement_count,
                },
            )
        }
        AsmOutputFormat::Hex => {
            writeln!(out, "{hex}")?;
            out.flush()?;
            Ok(())
        }
        AsmOutputFormat::Raw => {
            out.write_all(&assembled.bytes)?;
            out.flush()?;
            Ok(())
        }
        AsmOutputFormat::C => {
            write_asm_c_array(&assembled.bytes, out)?;
            out.flush()?;
            Ok(())
        }
        AsmOutputFormat::Py => {
            write_asm_py_bytes(&assembled.bytes, out)?;
            out.flush()?;
            Ok(())
        }
    }
}
