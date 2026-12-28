//! Subcommand dispatch for `gndli`.

use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use gndli_agent::{DecompilePolicy, MAX_LOAD_BYTES, SandboxMode, format_hex_addr};
use gndli_core::{ArchId, BytePattern, Endianness, FileWal, ProgramDb, ScanOptions};
#[cfg(not(target_arch = "wasm32"))]
use gndli_loader::polyglot::RuntimeInspection;
use gndli_loader::{
    BsimDiffOptions, DataModel, DiffMode, LoadOptions, LoadReport, MAX_ARCHIVE_FILE_BYTES,
    TypeArchiveFormat, TypeArchiveOptions, compute_byte_signatures, detect_type_archive_format,
    diff_programs, diff_programs_bsim, import_type_archive_bytes, load_bytes, load_into,
    unpack_upx,
};
use serde::Serialize;

use crate::args::{
    CliCommand, CollabArgs, DiffArgs, InfoArgs, LoadArgs, UnpackArgs, WebArgs, usage,
};
use crate::cli_version;
use crate::commands_agent::{
    cmd_decompile, cmd_disasm, cmd_emu, cmd_mcp, cmd_query, cmd_sys, cmd_verify,
};
use crate::commands_ext::{cmd_ir, cmd_rehost};
use crate::commands_objdump::cmd_objdump;
use crate::commands_patch::{cmd_asm, cmd_patch};
pub use crate::commands_sys::{cmd_sys_with_hub, cmd_sys_with_hub_and_stop};
use crate::commands_v2::{cmd_fuzz, cmd_project, cmd_serve};
use crate::commands_w2::{cmd_debug_rca, cmd_spec};
use crate::dto::{BsimDiffMatchDto, BsimDiffOutput, PatternMatchDto};
use crate::error::CliError;
use crate::fs_safe::{
    open_regular_nofollow, reject_symlink_if_exists, write_file_atomic_no_symlink,
};
use crate::web_srv::{WebConfig, WebServer};
use crate::workbench_ws::{MAX_WORKBENCH_FRAME_BYTES, WorkbenchHub};
use crate::ws_relay::{CollabConfig, CollabRelay};

#[derive(Serialize)]
struct InfoOutput {
    path: String,
    format: String,
    arch: String,
    endian: String,
    base_addr: u64,
    base_addr_hex: String,
    entry_points: Vec<String>,
    segments: usize,
    symbols: usize,
    functions: usize,
    relocs: usize,
    revision: u64,
    digest: String,
    diagnostics: Vec<String>,
    #[cfg(not(target_arch = "wasm32"))]
    #[serde(skip_serializing_if = "Option::is_none")]
    runtime: Option<RuntimeInspection>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pattern_matches: Vec<PatternMatchDto>,
}

#[derive(Serialize)]
struct LoadOutput {
    info: InfoOutput,
    wal: Option<String>,
}

#[derive(Serialize)]
struct DiffMatchSummary {
    addr_a: String,
    name_a: String,
    addr_b: String,
    name_b: String,
    kind: String,
    confidence_bps: u16,
}

#[derive(Serialize)]
struct DiffOutput {
    mode: String,
    bin_a: String,
    bin_b: String,
    similarity_bps: u16,
    matched_count: usize,
    unmatched_a_count: usize,
    unmatched_b_count: usize,
    matched: Vec<DiffMatchSummary>,
}

#[derive(Serialize)]
struct ListenOutput {
    status: &'static str,
    url: String,
    bind: String,
}

/// Execute a parsed [`CliCommand`], writing standard output to `out` and diagnostics to stderr.
pub fn execute<W: Write>(cmd: CliCommand, out: &mut W) -> Result<(), CliError> {
    let stderr = std::io::stderr();
    let mut err = stderr.lock();
    execute_with_err(cmd, out, &mut err)
}

/// Execute a parsed [`CliCommand`], writing standard output to `out` and diagnostics to `err`.
pub fn execute_with_err<W: Write, E: Write>(
    cmd: CliCommand,
    out: &mut W,
    err: &mut E,
) -> Result<(), CliError> {
    match cmd {
        CliCommand::Help(topic) => {
            out.write_all(usage(topic).as_bytes())?;
            out.flush()?;
            Ok(())
        }
        CliCommand::Version => {
            writeln!(out, "gndli {}", cli_version())?;
            out.flush()?;
            Ok(())
        }
        CliCommand::Info(args) => cmd_info(&args, out),
        CliCommand::Load(args) => cmd_load(&args, out),
        CliCommand::Diff(args) => cmd_diff(&args, out),
        CliCommand::Unpack(args) => cmd_unpack(&args, out),
        CliCommand::Patch(args) => cmd_patch(&args, out),
        CliCommand::Asm(args) => cmd_asm(&args, out),
        CliCommand::Fuzz(args) => cmd_fuzz(&args, out, err),
        CliCommand::Rehost(args) => cmd_rehost(&args, out),
        CliCommand::Serve(target) => cmd_serve(&target, out),
        CliCommand::Project(action) => cmd_project(&action, out),
        CliCommand::Collab(args) => cmd_collab(&args, out),
        CliCommand::Web(args) => cmd_web(&args, out),
        CliCommand::DebugRca(args) => cmd_debug_rca(&args, out),
        CliCommand::Spec(args) => cmd_spec(&args, out),
        CliCommand::Objdump(args) => cmd_objdump(&args, out),
        CliCommand::Disasm(args) => cmd_disasm(&args, out),
        CliCommand::Ir(args) => cmd_ir(&args, out),
        CliCommand::Decompile(args) => cmd_decompile(&args, out),
        CliCommand::Emu(args) => cmd_emu(&args, out, err),
        CliCommand::Sys(args) => cmd_sys(&args, out, err),
        CliCommand::World(sub) => crate::commands_world::cmd_world(&sub, out),
        CliCommand::Query(args) => cmd_query(&args, out, err),
        CliCommand::Verify(args) => cmd_verify(&args, out),
        CliCommand::Mcp(args) => cmd_mcp(&args, out),
    }
}

fn build_load_options(base: Option<u64>, arch: Option<ArchId>) -> LoadOptions {
    LoadOptions {
        base_addr: base,
        arch,
        ..LoadOptions::default()
    }
}

fn report_to_info(path: &Path, report: &LoadReport) -> InfoOutput {
    InfoOutput {
        path: path.display().to_string(),
        format: report.format.to_string(),
        arch: report.arch.to_string(),
        endian: report.endian.to_string(),
        base_addr: report.base_addr,
        base_addr_hex: format!("{:#x}", report.base_addr),
        entry_points: report
            .entry_points
            .iter()
            .map(|a| format!("{:#x}", a.offset))
            .collect(),
        segments: report.segment_count,
        symbols: report.symbol_count,
        functions: report.function_count,
        relocs: report.reloc_count,
        revision: report.revision.seq,
        digest: report.revision.digest_hex(),
        diagnostics: report
            .diagnostics
            .iter()
            .map(|d| format!("{:?}: {}", d.severity, d.message))
            .collect(),
        #[cfg(not(target_arch = "wasm32"))]
        runtime: None,
        pattern_matches: Vec::new(),
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct PolyglotProbe {
    kind: String,
    inspection: RuntimeInspection,
    diagnostics: Vec<String>,
}

#[cfg(not(target_arch = "wasm32"))]
fn probe_polyglot(bytes: &[u8]) -> Result<Option<PolyglotProbe>, CliError> {
    let Some(kind) = gndli_loader::polyglot::detect_runtime(bytes) else {
        return Ok(None);
    };
    let inspection = gndli_loader::polyglot::inspect_runtime(bytes)?;
    let kind_str = format!("{kind:?}").to_ascii_lowercase();
    let diagnostics = inspection.diagnostics.clone();
    Ok(Some(PolyglotProbe {
        kind: kind_str,
        inspection,
        diagnostics,
    }))
}

fn scan_patterns_in_view(
    view: &gndli_core::ProgramView,
    patterns: &[String],
) -> Result<Vec<PatternMatchDto>, CliError> {
    let mut out = Vec::new();
    for (idx, raw) in patterns.iter().enumerate() {
        let pat = BytePattern::parse(raw)
            .map_err(|err| CliError::usage(format!("invalid --scan-pattern `{raw}`: {err}")))?;
        for hit in pat.find_in_memory(view, ScanOptions::default()) {
            out.push(PatternMatchDto {
                pattern_index: idx,
                pattern: raw.clone(),
                addr: format_hex_addr(hit.addr.offset),
                len: hit.len,
            });
        }
    }
    Ok(out)
}

fn scan_patterns_in_bytes(
    bytes: &[u8],
    patterns: &[String],
) -> Result<Vec<PatternMatchDto>, CliError> {
    let mut out = Vec::new();
    for (idx, raw) in patterns.iter().enumerate() {
        let pat = BytePattern::parse(raw)
            .map_err(|err| CliError::usage(format!("invalid --scan-pattern `{raw}`: {err}")))?;
        for off in pat.find_all(bytes) {
            out.push(PatternMatchDto {
                pattern_index: idx,
                pattern: raw.clone(),
                addr: format_hex_addr(off as u64),
                len: pat.len(),
            });
        }
    }
    Ok(out)
}

fn print_info_text<W: Write>(info: &InfoOutput, out: &mut W) -> Result<(), CliError> {
    writeln!(out, "file:      {}", info.path)?;
    writeln!(out, "format:    {}", info.format)?;
    writeln!(out, "arch:      {} ({})", info.arch, info.endian)?;
    writeln!(out, "base:      {}", info.base_addr_hex)?;
    writeln!(out, "entries:   {}", info.entry_points.join(", "))?;
    writeln!(
        out,
        "counts:    segments={} symbols={} functions={} relocs={}",
        info.segments, info.symbols, info.functions, info.relocs
    )?;
    let short_digest = &info.digest[..info.digest.len().min(16)];
    writeln!(out, "revision:  {} ({short_digest})", info.revision)?;
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(ref rt) = info.runtime {
        writeln!(out, "runtime:   {}", rt.summary)?;
    }
    for hit in &info.pattern_matches {
        writeln!(
            out,
            "pattern[{}]: {} @ {} ({} bytes)",
            hit.pattern_index, hit.pattern, hit.addr, hit.len
        )?;
    }
    for diag in &info.diagnostics {
        writeln!(out, "diag:      {diag}")?;
    }
    out.flush()?;
    Ok(())
}

pub(crate) fn read_regular_file_bounded_checked(
    path: &Path,
    max_bytes: usize,
    sandbox: SandboxMode,
) -> Result<Vec<u8>, CliError> {
    read_regular_file_bounded_with_mode(path, max_bytes, sandbox).map(|f| f.bytes)
}

/// Bounded regular-file read paired with its Unix mode bits (stripped of SUID/SGID/sticky on write).
pub(crate) struct BoundedFile {
    pub(crate) bytes: Vec<u8>,
    pub(crate) mode: Option<u32>,
}

pub(crate) fn read_regular_file_bounded_with_mode(
    path: &Path,
    max_bytes: usize,
    sandbox: SandboxMode,
) -> Result<BoundedFile, CliError> {
    sandbox.check_regular_input(path)?;
    reject_symlink_if_exists(path)?;
    let file = open_regular_nofollow(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(CliError::runtime(format!(
            "`{}` is not a regular file",
            path.display()
        )));
    }
    let mode = {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            Some(meta.permissions().mode() & 0o0777)
        }
        #[cfg(not(unix))]
        {
            None
        }
    };
    let cap = (max_bytes as u64).saturating_add(1);
    if meta.len() > max_bytes as u64 {
        return Err(CliError::runtime(format!(
            "file `{}` exceeds maximum size of {max_bytes} bytes",
            path.display()
        )));
    }
    let mut buf = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0).min(64 * 1024));
    file.take(cap).read_to_end(&mut buf)?;
    if buf.len() > max_bytes {
        return Err(CliError::runtime(format!(
            "file `{}` exceeds maximum size of {max_bytes} bytes",
            path.display()
        )));
    }
    Ok(BoundedFile { bytes: buf, mode })
}

pub(crate) fn cmd_info<W: Write>(args: &InfoArgs, out: &mut W) -> Result<(), CliError> {
    let opts = build_load_options(args.base, args.arch);
    let bytes = read_regular_file_bounded_checked(&args.binary, MAX_LOAD_BYTES, args.sandbox)?;
    let info = match load_bytes(&bytes, &opts) {
        Ok((db, report)) => {
            let mut out_info = report_to_info(&args.binary, &report);
            #[cfg(not(target_arch = "wasm32"))]
            match probe_polyglot(&bytes) {
                Ok(Some(probe)) => out_info.runtime = Some(probe.inspection),
                Ok(None) => {}
                Err(err) => out_info.diagnostics.push(format!("polyglot: {err}")),
            }
            if !args.scan_patterns.is_empty() {
                out_info.pattern_matches = scan_patterns_in_view(&db.view(), &args.scan_patterns)?;
            }
            out_info
        }
        Err(err @ gndli_loader::LoaderError::UnsupportedFormat { .. }) if args.arch.is_none() => {
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(probe) = probe_polyglot(&bytes)? {
                let digest = gndli_agent::encode_hex(blake3::hash(&bytes).as_bytes());
                let pattern_matches = if args.scan_patterns.is_empty() {
                    Vec::new()
                } else {
                    scan_patterns_in_bytes(&bytes, &args.scan_patterns)?
                };
                InfoOutput {
                    path: args.binary.display().to_string(),
                    format: probe.kind,
                    arch: "polyglot".to_string(),
                    endian: "n/a".to_string(),
                    base_addr: 0,
                    base_addr_hex: "0x0".to_string(),
                    entry_points: Vec::new(),
                    segments: 0,
                    symbols: 0,
                    functions: 0,
                    relocs: 0,
                    revision: 0,
                    digest,
                    diagnostics: probe.diagnostics,
                    runtime: Some(probe.inspection),
                    pattern_matches,
                }
            } else {
                return Err(err.into());
            }
            #[cfg(target_arch = "wasm32")]
            {
                return Err(err.into());
            }
        }
        Err(err) => return Err(err.into()),
    };
    if args.json {
        serde_json::to_writer_pretty(&mut *out, &info)?;
        writeln!(out)?;
        out.flush()?;
        Ok(())
    } else {
        print_info_text(&info, out)
    }
}

fn cmd_load<W: Write>(args: &LoadArgs, out: &mut W) -> Result<(), CliError> {
    if args.wal.is_some() {
        args.sandbox.check_host_write("--wal")?;
    }
    let opts = build_load_options(args.base, args.arch);
    let bytes = read_regular_file_bounded_checked(&args.binary, MAX_LOAD_BYTES, args.sandbox)?;
    let (mut db, mut report) = match &args.wal {
        Some(wal_path) => {
            reject_symlink_if_exists(wal_path)?;
            let wal = FileWal::open(wal_path)?;
            let init_arch = opts.arch.unwrap_or(ArchId::X86_64);
            let init_endian = init_arch.default_endianness().unwrap_or(Endianness::Little);
            let mut db = ProgramDb::with_wal(init_arch, init_endian, wal)?;
            let report = load_into(&mut db, &bytes, &opts)?;
            (db, report)
        }
        None => load_bytes(&bytes, &opts)?,
    };
    let mut ta_notes: Vec<String> = Vec::new();
    if !args.type_archives.is_empty() {
        let fallback_ptr = db.default_space().filter(|s| s.addr_bytes > 0).map_or_else(
            || u32::from(report.arch.default_pointer_bytes().unwrap_or(8)),
            |s| u32::from(s.addr_bytes),
        );
        let header_model = DataModel::for_target_with_ptr(report.format, fallback_ptr);
        for archive in &args.type_archives {
            args.sandbox.check_regular_input(archive)?;
            let lmeta = std::fs::symlink_metadata(archive)?;
            if lmeta.file_type().is_symlink() || !lmeta.file_type().is_file() {
                return Err(CliError::usage(format!(
                    "type archive `{}` must be a regular non-symlink file",
                    archive.display()
                )));
            }
            let max_ta = usize::try_from(MAX_ARCHIVE_FILE_BYTES).unwrap_or(usize::MAX);
            let ta_bytes = read_regular_file_bounded_checked(archive, max_ta, args.sandbox)?;
            let ta_opts = match detect_type_archive_format(&ta_bytes) {
                Some(TypeArchiveFormat::GhidraGdt) => TypeArchiveOptions::new(),
                _ => TypeArchiveOptions::new().with_data_model(header_model),
            };
            let idx = import_type_archive_bytes(&mut db, &ta_bytes, &ta_opts)?;
            report.revision = db.view().revision();
            ta_notes.push(format!(
                "type_archive `{}` (interned={}, reused={}, structs={}, enums={}, typedefs={}, protos={})",
                archive.display(),
                idx.stats.types_interned,
                idx.stats.types_reused,
                idx.stats.structs_defined,
                idx.stats.enums_defined,
                idx.stats.typedefs_defined,
                idx.stats.prototypes_parsed,
            ));
        }
    }
    let mut info = report_to_info(&args.binary, &report);
    info.diagnostics.extend(ta_notes);
    #[cfg(not(target_arch = "wasm32"))]
    match probe_polyglot(&bytes) {
        Ok(Some(probe)) => info.runtime = Some(probe.inspection),
        Ok(None) => {}
        Err(err) => info.diagnostics.push(format!("polyglot: {err}")),
    }
    if args.json {
        let payload = LoadOutput {
            info,
            wal: args.wal.as_ref().map(|p| p.display().to_string()),
        };
        serde_json::to_writer_pretty(&mut *out, &payload)?;
        writeln!(out)?;
        out.flush()?;
    } else {
        print_info_text(&info, out)?;
        if let Some(wal_path) = &args.wal {
            writeln!(out, "wal:       {}", wal_path.display())?;
            out.flush()?;
        }
    }
    Ok(())
}

fn cmd_diff<W: Write>(args: &DiffArgs, out: &mut W) -> Result<(), CliError> {
    let opts = LoadOptions::default();
    let bytes_a = read_regular_file_bounded_checked(&args.bin_a, MAX_LOAD_BYTES, args.sandbox)?;
    let bytes_b = read_regular_file_bounded_checked(&args.bin_b, MAX_LOAD_BYTES, args.sandbox)?;
    let (db_a, _rep_a) = load_bytes(&bytes_a, &opts)?;
    let (db_b, _rep_b) = load_bytes(&bytes_b, &opts)?;
    let view_a = db_a.view();
    let view_b = db_b.view();
    if args.mode == DiffMode::Bsim {
        let report = diff_programs_bsim(&view_a, &view_b, &BsimDiffOptions::default());
        if args.json {
            let matched: Vec<BsimDiffMatchDto> = report
                .cascade
                .matched
                .iter()
                .map(|m| BsimDiffMatchDto {
                    addr_a: format!("{:#x}", m.addr_a.offset),
                    name_a: m.name_a.clone(),
                    addr_b: format!("{:#x}", m.addr_b.offset),
                    name_b: m.name_b.clone(),
                    stage: format!("{:?}", m.stage),
                    confidence_bps: m.confidence.bps(),
                })
                .collect();
            let payload = BsimDiffOutput {
                mode: "bsim",
                bin_a: args.bin_a.display().to_string(),
                bin_b: args.bin_b.display().to_string(),
                similarity_bps: report.cascade.similarity_bps,
                matched_count: report.cascade.matched.len(),
                unmatched_a_count: report.cascade.unmatched_a.len(),
                unmatched_b_count: report.cascade.unmatched_b.len(),
                invariant_struct_count: report.invariant_struct_count,
                struct_drifts: &report.struct_drifts,
                matched,
            };
            serde_json::to_writer_pretty(&mut *out, &payload)?;
            writeln!(out)?;
        } else {
            let sim = report.cascade.similarity_bps;
            writeln!(out, "mode:       bsim")?;
            writeln!(
                out,
                "similarity: {}.{:02}% ({sim} bps)",
                sim / 100,
                sim % 100
            )?;
            writeln!(
                out,
                "matched: {}  unmatched_a: {}  unmatched_b: {}  struct_drifts: {} (invariant: {})",
                report.cascade.matched.len(),
                report.cascade.unmatched_a.len(),
                report.cascade.unmatched_b.len(),
                report.struct_drifts.len(),
                report.invariant_struct_count
            )?;
            for m in &report.cascade.matched {
                writeln!(
                    out,
                    "  {} ({:#x}) <-> {} ({:#x}) [{:?}, {} bps]",
                    m.name_a,
                    m.addr_a.offset,
                    m.name_b,
                    m.addr_b.offset,
                    m.stage,
                    m.confidence.bps()
                )?;
            }
            for d in &report.struct_drifts {
                writeln!(out, "  struct_drift: {} -> {:?}", d.name, d.drift)?;
            }
        }
        out.flush()?;
        return Ok(());
    }
    let sigs_a = compute_byte_signatures(&view_a);
    let sigs_b = compute_byte_signatures(&view_b);
    let diff = diff_programs(&view_a, &view_b, &sigs_a, &sigs_b);

    let output = DiffOutput {
        mode: "fast".to_string(),
        bin_a: args.bin_a.display().to_string(),
        bin_b: args.bin_b.display().to_string(),
        similarity_bps: diff.similarity_bps,
        matched_count: diff.matched.len(),
        unmatched_a_count: diff.unmatched_a.len(),
        unmatched_b_count: diff.unmatched_b.len(),
        matched: diff
            .matched
            .iter()
            .map(|m| DiffMatchSummary {
                addr_a: format!("{:#x}", m.addr_a.offset),
                name_a: m.name_a.clone(),
                addr_b: format!("{:#x}", m.addr_b.offset),
                name_b: m.name_b.clone(),
                kind: format!("{:?}", m.kind),
                confidence_bps: m.confidence.bps(),
            })
            .collect(),
    };

    if args.json {
        serde_json::to_writer_pretty(&mut *out, &output)?;
        writeln!(out)?;
        out.flush()?;
    } else {
        let pct_whole = output.similarity_bps / 100;
        let pct_frac = output.similarity_bps % 100;
        writeln!(
            out,
            "similarity: {pct_whole}.{pct_frac:02}% ({} bps)",
            output.similarity_bps
        )?;
        writeln!(
            out,
            "matched: {}  unmatched_a: {}  unmatched_b: {}",
            output.matched_count, output.unmatched_a_count, output.unmatched_b_count
        )?;
        for m in &output.matched {
            writeln!(
                out,
                "  {} ({}) <-> {} ({}) [{}, {} bps]",
                m.name_a, m.addr_a, m.name_b, m.addr_b, m.kind, m.confidence_bps
            )?;
        }
        out.flush()?;
    }
    Ok(())
}

#[derive(Serialize)]
struct UnpackOutput {
    input: String,
    output: String,
    input_bytes: usize,
    output_bytes: usize,
    version: u8,
    format: u8,
    method: u8,
    block_count: usize,
    checksum_verified: bool,
    blake3: String,
}

fn cmd_unpack<W: Write>(args: &UnpackArgs, out: &mut W) -> Result<(), CliError> {
    let bytes = read_regular_file_bounded_checked(&args.input, MAX_LOAD_BYTES, args.sandbox)?;
    let unpacked = unpack_upx(&bytes)?;
    write_file_atomic_no_symlink(&args.out, &unpacked.bytes)?;
    let digest = blake3::hash(&unpacked.bytes).to_hex().to_string();
    let payload = UnpackOutput {
        input: args.input.display().to_string(),
        output: args.out.display().to_string(),
        input_bytes: bytes.len(),
        output_bytes: unpacked.bytes.len(),
        version: unpacked.version,
        format: unpacked.format,
        method: unpacked.method,
        block_count: unpacked.block_count,
        checksum_verified: unpacked.checksum_verified,
        blake3: digest,
    };
    if args.json {
        serde_json::to_writer_pretty(&mut *out, &payload)?;
        writeln!(out)?;
    } else {
        writeln!(
            out,
            "unpacked {} -> {} ({} -> {} bytes, method={}, blocks={}, checksum_ok={})",
            payload.input,
            payload.output,
            payload.input_bytes,
            payload.output_bytes,
            payload.method,
            payload.block_count,
            payload.checksum_verified
        )?;
    }
    out.flush()?;
    Ok(())
}

pub(crate) fn cmd_collab<W: Write>(args: &CollabArgs, out: &mut W) -> Result<(), CliError> {
    if let Some(ref dir) = args.project {
        args.sandbox.check_host_write("collab --project")?;
        crate::commands_vcs::reject_symlink_if_exists(dir)?;
        if dir.exists() {
            args.sandbox.check_regular_dir(dir)?;
        }
    }
    let env_token = if args.token.is_some() {
        None
    } else {
        match std::env::var("GNDLI_COLLAB_TOKEN") {
            Ok(v) if !v.trim().is_empty() => Some(v),
            Ok(_) | Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err(CliError::usage("GNDLI_COLLAB_TOKEN must be valid UTF-8"));
            }
        }
    };
    let mut cfg = CollabConfig {
        max_clients: args.max_clients,
        project: args.project.clone(),
        allow_non_loopback: args.allow_non_loopback,
        sandbox: args.sandbox,
        bearer_token: args.token.clone().or(env_token),
        allowed_origins: args.allow_origins.clone(),
        require_origin: args.require_origin,
        ..CollabConfig::default()
    };
    if let Some(max_p) = args.max_payload {
        cfg.max_payload = max_p;
    }
    if let Some(rate) = args.rate_limit_per_sec {
        cfg.rate_limit_per_sec = rate;
        cfg.rate_limit_burst = rate.saturating_mul(2).max(1);
    }
    let handle = CollabRelay::start(&args.bind, cfg)?;
    let addr = handle.local_addr();
    let url = format!("ws://{addr}");
    if args.json {
        serde_json::to_writer(
            &mut *out,
            &ListenOutput {
                status: "listening",
                url,
                bind: addr.to_string(),
            },
        )?;
        writeln!(out)?;
    } else {
        writeln!(out, "listening on {url}")?;
    }
    out.flush()?;
    while handle.is_running() {
        thread::sleep(Duration::from_millis(100));
    }
    Ok(())
}

pub(crate) fn cmd_web<W: Write>(args: &WebArgs, out: &mut W) -> Result<(), CliError> {
    let hub = Arc::new(WorkbenchHub::new(MAX_WORKBENCH_FRAME_BYTES));
    cmd_web_with_hub(args, hub, out)
}

fn resolve_web_isa_dir(args: &WebArgs) -> Option<std::path::PathBuf> {
    if let Some(ref explicit) = args.isa_dir {
        return Some(explicit.clone());
    }
    if args.sandbox.is_secure() {
        return None;
    }
    for var in ["GONDELI_GHIDRA_SLA_DIR", crate::args::SLEIGH_DIR_ENV] {
        if let Some(val) = std::env::var_os(var).filter(|v| !v.is_empty()) {
            let path = std::path::PathBuf::from(val);
            if path.is_dir() {
                return Some(path);
            }
        }
    }
    None
}

/// Start `gndli web` attached to an explicit shared [`WorkbenchHub`] (for `/workbench/ws`).
pub fn cmd_web_with_hub<W: Write>(
    args: &WebArgs,
    hub: Arc<WorkbenchHub>,
    out: &mut W,
) -> Result<(), CliError> {
    let cfg = WebConfig {
        static_dir: args.static_dir.clone(),
        wasm_override: args.wasm.clone(),
        isa_dir: resolve_web_isa_dir(args),
        isa_cache_dir: args.isa_cache_dir.clone(),
        kernels_dir: args.kernels_dir.clone(),
        allow_non_loopback: args.allow_non_loopback,
        no_decompile: args.decompile_policy == DecompilePolicy::Forbidden,
        sandbox: args.sandbox,
        workbench_hub: Some(hub),
        ..WebConfig::default()
    };
    let handle = WebServer::start(&args.bind, cfg)?;
    let addr = handle.local_addr();
    let url = format!("http://{addr}");
    if args.json {
        serde_json::to_writer(
            &mut *out,
            &ListenOutput {
                status: "listening",
                url,
                bind: addr.to_string(),
            },
        )?;
        writeln!(out)?;
    } else {
        writeln!(out, "listening on {url}")?;
    }
    out.flush()?;
    while handle.is_running() {
        thread::sleep(Duration::from_millis(100));
    }
    Ok(())
}
