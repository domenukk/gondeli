//! Handlers and argument types for Wave-2 `G22` CLI ergonomics:
//! `debug rca`, `spec`, `objdump`, `project annotate`, `serve daemon`, and global [`OutputFormat`].

use std::io::Write;
use std::path::PathBuf;

use gndli_agent::sandbox::parse_strict_bool;
use gndli_agent::{
    FrozenBaseSpec, MAX_LOAD_BYTES, ProjectSession, SandboxMode, SessionRegistry, SpecModel,
    SpecSynthAgent, SpecSynthProbe, check_frozen_base_compatibility, deterministic_target_port,
    format_hex_addr, validate_loopback_addr,
};
use gndli_core::{
    Address, Annotation, ArchId, DEFAULT_RAM_SPACE, Endianness, FileWal, Perms, ProgramDb,
    Provenance, ProvenanceKind,
};
use gndli_loader::{LoadOptions, load_bytes, load_into};

use crate::args::{
    CliCommand, has_implicit_isa_source, parse_hex_u64, parse_u64, reject_extra,
    resolve_sleigh_dir_for, split_flag, take_positional, take_val,
};
use crate::args_sub::GlobalPolicy;
use crate::commands::read_regular_file_bounded_checked;
pub use crate::commands_objdump::{ObjdumpArgs, ObjdumpSyntax};
use crate::commands_spec::InstallBinsMode;
use crate::dto::{
    AnnotateOutput, DaemonDryRunOutput, DebugRcaOutput, RcaDynamicDto, RcaFuncDto, RcaSegmentDto,
    SpecFrozenErrOutput, SpecFrozenOkOutput, SpecRenderOutput,
};
use crate::error::CliError;
use crate::fs_safe::{reject_symlink_if_exists, write_file_atomic_no_symlink};

/// Global structured output format selector (`--format table|json|jsonl|sarif`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputFormat {
    /// Human-readable table/text output (default).
    #[default]
    Table,
    /// Pretty-printed JSON object/array.
    Json,
    /// Single-line newline-delimited JSON.
    Jsonl,
    /// OASIS SARIF 2.1.0 report (where supported, e.g. `query --cwe-scan`).
    Sarif,
}

impl OutputFormat {
    /// Parse `"table"`, `"text"`, `"json"`, `"jsonl"`, or `"sarif"`.
    pub fn parse(raw: &str) -> Result<Self, CliError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "table" | "text" => Ok(Self::Table),
            "json" => Ok(Self::Json),
            "jsonl" | "ndjson" => Ok(Self::Jsonl),
            "sarif" => Ok(Self::Sarif),
            other => Err(CliError::usage(format!(
                "invalid global --format `{other}` (expected table, json, jsonl, or sarif)"
            ))),
        }
    }
}

/// Options for `gndli debug rca`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DebugRcaArgs {
    /// Target binary path.
    pub binary: PathBuf,
    /// Optional faulting/crash address to classify.
    pub crash_addr: Option<u64>,
    /// Optional emulation entry address.
    pub entry: Option<u64>,
    /// Optional instruction limit for dynamic reproduction.
    pub max_insns: u64,
    /// Optional SLEIGH directory override.
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory.
    pub cache: Option<PathBuf>,
    /// Emit JSON output.
    pub json: bool,
    /// Active sandbox policy.
    pub sandbox: SandboxMode,
}

/// Sub-action for `gndli spec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecAction {
    /// Validate a `SpecModel` JSON via `SpecSynthAgent::validate_spec_model`.
    Validate,
    /// Verify forward-only compatibility against a `FrozenBaseSpec` JSON.
    CheckFrozen,
    /// Render a `SpecModel` JSON into `.slaspec` text.
    Render,
    /// Copy and optionally BLAKE3-verify a local SLEIGH spec directory into the user spec store.
    Install,
    /// Verify and install a BLAKE3-pinned spec archive (`tar`/`tar.gz`/`zip`) or manifest directory.
    Fetch,
    /// Install BusyBox-style `gndli-*` multi-call links or copies pointing to `gndli`.
    InstallBins,
}

/// Options for `gndli spec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecArgs {
    /// Selected action (`validate`, `check-frozen`, `render`, `install`, or `install-bins`).
    pub action: SpecAction,
    /// Path to `SpecModel` JSON (or source directory for `install`; empty for `install-bins`).
    pub model: PathBuf,
    /// Optional `SpecSynthProbe` JSON path (for `validate`).
    pub probe: Option<PathBuf>,
    /// Optional `FrozenBaseSpec` JSON path (for `check-frozen`).
    pub base: Option<PathBuf>,
    /// Optional output path (for `render`).
    pub out: Option<PathBuf>,
    /// Optional destination directory (for `install` / `install-bins`).
    pub dest: Option<PathBuf>,
    /// Optional expected 64-hex-char tree/bundle BLAKE3 digest (for `install` / `fetch`).
    pub expected_blake3: Option<String>,
    /// Optional pinned spec manifest file path (for `fetch`).
    pub manifest: Option<PathBuf>,
    /// Verify the spec archive or directory without writing to disk (for `fetch`).
    pub verify_only: bool,
    /// Optional remote Ghidra processor family or `"all"` to fetch from the pinned BLAKE3 catalog.
    pub remote: Option<String>,
    /// Link/copy mode for `spec install-bins` (`symlink`, `hardlink`, or `copy`).
    pub install_mode: InstallBinsMode,
    /// Overwrite existing links/files in `spec install-bins` (`--force`).
    pub force: bool,
    /// Preview actions without modifying disk in `spec install-bins` (`--dry-run`).
    pub dry_run: bool,
    /// Emit JSON output.
    pub json: bool,
    /// Active sandbox policy.
    pub sandbox: SandboxMode,
}

/// Options for `gndli serve daemon`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DaemonArgs {
    /// Logical target identifier (used to pick a deterministic port in `18100..=18899`).
    pub target: String,
    /// Optional explicit loopback bind address (defaults to `127.0.0.1:<deterministic_port>`).
    pub bind: Option<String>,
    /// Optional atomic session registry JSON path.
    pub registry: Option<PathBuf>,
    /// Optional bidirectional Unix domain `--tap-socket` path (validated; forbidden in `--secure`).
    pub tap_socket: Option<PathBuf>,
    /// Print resolved config/registration metadata and exit immediately (`--dry-run` / `--once`).
    pub dry_run: bool,
    /// Prune registry entries started more than this many seconds ago before registering
    /// (bounds long-running registry growth from crashed daemons; requires `--registry`).
    pub prune_older_than_secs: Option<u64>,
    /// Emit JSON output.
    pub json: bool,
    /// Active sandbox policy.
    pub sandbox: SandboxMode,
}

/// Parse `gndli debug rca ...`.
pub(crate) fn parse_debug(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let Some((first, tail)) = rest.split_first() else {
        return Err(CliError::usage("debug requires a subcommand: `rca`"));
    };
    if first != "rca" {
        return Err(CliError::usage(format!(
            "unknown debug subcommand `{first}` (expected `rca`)"
        )));
    }
    let mut crash_addr = None;
    let mut entry = None;
    let mut max_insns = 10_000u64;
    let mut sleigh_dir = None;
    let mut cache = None;
    let mut pos = Vec::new();
    let mut iter = tail.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--crash-addr" => {
                    crash_addr = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?);
                }
                "--entry" => {
                    entry = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?);
                }
                "--max-insns" => max_insns = parse_u64(&take_val(flag, inline, &mut iter)?, flag)?,
                "--sleigh-dir" => {
                    sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--cache" => cache = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for debug rca"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let binary = PathBuf::from(take_positional(&mut it, "binary")?);
    reject_extra(&mut it)?;
    Ok(CliCommand::DebugRca(DebugRcaArgs {
        binary,
        crash_addr,
        entry,
        max_insns,
        sleigh_dir,
        cache,
        json,
        sandbox: policy.sandbox,
    }))
}

/// Parse `gndli spec <validate|check-frozen|render|install|install-bins> ...`.
pub(crate) fn parse_spec(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let Some((first, tail)) = rest.split_first() else {
        return Err(CliError::usage(
            "spec requires a subcommand: `validate`, `check-frozen`, `render`, `install`, `fetch`, or `install-bins`",
        ));
    };
    let action = match first.as_str() {
        "validate" => SpecAction::Validate,
        "check-frozen" => SpecAction::CheckFrozen,
        "render" => SpecAction::Render,
        "install" => SpecAction::Install,
        "fetch" => SpecAction::Fetch,
        "install-bins" => SpecAction::InstallBins,
        other => {
            return Err(CliError::usage(format!(
                "unknown spec subcommand `{other}` (expected validate, check-frozen, render, install, fetch, or install-bins)"
            )));
        }
    };
    let mut probe = None;
    let mut base = None;
    let mut out = None;
    let mut dest = None;
    let mut expected_blake3 = None;
    let mut manifest = None;
    let mut verify_only = false;
    let mut remote = None;
    let mut install_mode = InstallBinsMode::Symlink;
    let mut install_mode_set = false;
    let mut force = false;
    let mut dry_run = false;
    let mut pos = Vec::new();
    let mut iter = tail.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--probe" => probe = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--base" => base = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "-o" | "--out" => out = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--dest" => dest = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--expected-blake3" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    let _checked = gndli_agent::parse_blake3_hex(&raw)
                        .map_err(|err| CliError::usage(format!("--expected-blake3: {err}")))?;
                    expected_blake3 = Some(raw);
                }
                "--manifest" => {
                    manifest = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--verify-only" => {
                    verify_only = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--remote" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        return Err(CliError::usage(
                            "--remote requires a non-empty family name or `all`",
                        ));
                    }
                    if remote.is_some() {
                        return Err(CliError::usage("specify at most one --remote"));
                    }
                    remote = Some(trimmed.to_string());
                }
                "--mode" => {
                    install_mode = InstallBinsMode::parse(&take_val(flag, inline, &mut iter)?)?;
                    install_mode_set = true;
                }
                "--force" => {
                    force = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--dry-run" => {
                    dry_run = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => return Err(CliError::usage(format!("unknown option `{flag}` for spec"))),
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let model =
        if action == SpecAction::InstallBins || (action == SpecAction::Fetch && remote.is_some()) {
            reject_extra(&mut it)?;
            PathBuf::new()
        } else {
            let pos_name = match action {
                SpecAction::Install => "src-dir",
                SpecAction::Fetch => "bundle-or-dir",
                _ => "model.json",
            };
            let m = PathBuf::from(take_positional(&mut it, pos_name)?);
            reject_extra(&mut it)?;
            m
        };
    if action == SpecAction::CheckFrozen && base.is_none() {
        return Err(CliError::usage(
            "spec check-frozen requires --base BASE.json",
        ));
    }
    if matches!(action, SpecAction::Install | SpecAction::Fetch)
        && (probe.is_some() || base.is_some() || out.is_some())
    {
        return Err(CliError::usage(
            "spec install/fetch does not accept --probe, --base, or --out",
        ));
    }
    if action == SpecAction::InstallBins
        && (probe.is_some()
            || base.is_some()
            || out.is_some()
            || expected_blake3.is_some()
            || manifest.is_some()
            || verify_only)
    {
        return Err(CliError::usage(
            "spec install-bins accepts --dest, --mode, --force, and --dry-run",
        ));
    }
    if !matches!(
        action,
        SpecAction::Install | SpecAction::Fetch | SpecAction::InstallBins
    ) && dest.is_some()
    {
        return Err(CliError::usage(
            "--dest is only valid with `spec install`, `spec fetch`, or `spec install-bins`",
        ));
    }
    if !matches!(action, SpecAction::Install | SpecAction::Fetch) && expected_blake3.is_some() {
        return Err(CliError::usage(
            "--expected-blake3 is only valid with `spec install` or `spec fetch`",
        ));
    }
    if action != SpecAction::Fetch && (manifest.is_some() || verify_only || remote.is_some()) {
        return Err(CliError::usage(
            "--manifest, --verify-only, and --remote are only valid with `spec fetch`",
        ));
    }
    if remote.is_some() && (expected_blake3.is_some() || manifest.is_some() || verify_only) {
        return Err(CliError::usage(
            "spec fetch --remote uses the compiled-in BLAKE3 catalog and cannot be combined with --expected-blake3, --manifest, or --verify-only",
        ));
    }
    if action != SpecAction::InstallBins && (install_mode_set || force || dry_run) {
        return Err(CliError::usage(
            "--mode, --force, and --dry-run are only valid with `spec install-bins`",
        ));
    }
    Ok(CliCommand::Spec(SpecArgs {
        action,
        model,
        probe,
        base,
        out,
        dest,
        expected_blake3,
        manifest,
        verify_only,
        remote,
        install_mode,
        force,
        dry_run,
        json,
        sandbox: policy.sandbox,
    }))
}

/// Parse `gndli serve daemon ...`.
pub(crate) fn parse_daemon(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<DaemonArgs, CliError> {
    let mut target = "default".to_string();
    let mut bind = None;
    let mut registry = None;
    let mut tap_socket = None;
    let mut dry_run = false;
    let mut prune_older_than_secs = None;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--target" => target = take_val(flag, inline, &mut iter)?,
                "--bind" => bind = Some(take_val(flag, inline, &mut iter)?),
                "--registry" => registry = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--tap-socket" => {
                    tap_socket = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--dry-run" | "--once" => {
                    dry_run = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--prune-older-than" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    prune_older_than_secs = Some(crate::args::parse_u64(&raw, flag)?);
                }
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for serve daemon"
                    )));
                }
            }
        } else {
            return Err(CliError::usage(format!("unexpected argument `{arg}`")));
        }
    }
    if prune_older_than_secs.is_some() && registry.is_none() {
        return Err(CliError::usage("--prune-older-than requires --registry"));
    }
    Ok(DaemonArgs {
        target,
        bind,
        registry,
        tap_socket,
        dry_run,
        prune_older_than_secs,
        json,
        sandbox: policy.sandbox,
    })
}

fn write_json<W: Write, T: serde::Serialize>(out: &mut W, value: &T) -> Result<(), CliError> {
    serde_json::to_writer_pretty(&mut *out, value)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

/// Execute `gndli debug rca`.
pub(crate) fn cmd_debug_rca<W: Write>(args: &DebugRcaArgs, out: &mut W) -> Result<(), CliError> {
    let bytes = read_regular_file_bounded_checked(&args.binary, MAX_LOAD_BYTES, args.sandbox)?;
    let (db, report) = load_bytes(&bytes, &LoadOptions::default())?;
    let fault_addr = args
        .crash_addr
        .or(args.entry)
        .or_else(|| report.entry_points.first().map(|a| a.offset))
        .unwrap_or(report.base_addr);

    let mut notes = Vec::new();
    let resolved_sleigh = resolve_sleigh_dir_for(args.sleigh_dir.as_deref(), args.sandbox);
    let has_isa_hint =
        resolved_sleigh.is_some() || args.cache.is_some() || has_implicit_isa_source(args.sandbox);
    let session = ProjectSession::with_paths(resolved_sleigh, args.cache.clone());
    session.set_sandbox_mode(args.sandbox)?;
    let _rev = session.load_db(db, Some(report.clone()))?;
    let mut dynamic_summary: Option<RcaDynamicDto> = None;
    let mut final_fault_addr = fault_addr;
    if has_isa_hint {
        match session.ensure_isa() {
            Ok(_isa) if args.max_insns > 0 => {
                let emu_req = gndli_agent::EmuRunRequest {
                    entry: args.entry,
                    max_insns: args.max_insns,
                    reset: true,
                    ..gndli_agent::EmuRunRequest::default()
                };
                match session.emu_run(emu_req) {
                    Ok(es) => {
                        if args.crash_addr.is_none()
                            && let Ok(pc_val) = gndli_agent::parse_address(&es.pc)
                        {
                            final_fault_addr = pc_val;
                        }
                        dynamic_summary = Some(RcaDynamicDto {
                            exit: es.exit,
                            pc: es.pc,
                            icount: es.icount,
                            exit_code: es.exit_code,
                        });
                    }
                    Err(err) => notes.push(format!("dynamic reproduction stopped: {err}")),
                }
            }
            Ok(_isa) => {}
            Err(err) => notes.push(format!("ISA load skipped: {err}")),
        }
    } else {
        notes.push(
            "ISA not loaded; set --sleigh-dir or GONDELI_SLEIGH_DIR for dynamic trace enrichment"
                .to_string(),
        );
    }

    let view = session.view()?;
    let addr = Address::new(DEFAULT_RAM_SPACE, final_fault_addr);
    let seg = view.segment_at(addr);
    let func = view.functions().find(|f| {
        f.entry.space == addr.space
            && final_fault_addr >= f.entry.offset
            && final_fault_addr < f.entry.offset.saturating_add(f.size.unwrap_or(1).max(1))
    });
    let (classification, hint) = if final_fault_addr < 0x1000 {
        (
            "null_page_deref",
            "low (null-page access; verify offset controllability)",
        )
    } else if let Some(s) = seg {
        if s.perms.contains(Perms::WRITE | Perms::EXECUTE) {
            ("rwx_segment_fault", "high (fault inside RWX segment)")
        } else if s.perms.contains(Perms::EXECUTE) {
            (
                "code_segment_fault",
                "medium (fault inside executable segment; inspect write/control-flow)",
            )
        } else {
            (
                "data_segment_fault",
                "medium (fault inside non-executable segment)",
            )
        }
    } else {
        (
            "unmapped_memory_access",
            "medium (unmapped address; inspect pointer provenance)",
        )
    };

    let payload = DebugRcaOutput {
        binary: args.binary.display().to_string(),
        arch: report.arch.to_string(),
        fault_addr: format_hex_addr(final_fault_addr),
        classification,
        exploitability_hint: hint,
        dynamic: dynamic_summary,
        segment: seg.map(|s| RcaSegmentDto {
            name: s.name.clone(),
            start: format_hex_addr(s.range.start),
            end: format_hex_addr(s.range.end),
            perms: format!("{:?}", s.perms),
        }),
        enclosing_func: func.map(|f| RcaFuncDto {
            name: f.name.clone(),
            entry: format_hex_addr(f.entry.offset),
        }),
        notes: notes.clone(),
    };
    if args.json {
        write_json(out, &payload)
    } else {
        writeln!(out, "fault_addr:     {}", format_hex_addr(final_fault_addr))?;
        writeln!(out, "classification: {classification}")?;
        writeln!(out, "hint:           {hint}")?;
        if let Some(s) = seg {
            writeln!(out, "segment:        {} ({:?})", s.name, s.perms)?;
        }
        if let Some(f) = func {
            writeln!(
                out,
                "function:       {} @ {}",
                f.name,
                format_hex_addr(f.entry.offset)
            )?;
        }
        for n in &notes {
            writeln!(out, "note:           {n}")?;
        }
        out.flush()?;
        Ok(())
    }
}

/// Execute `gndli spec <validate|check-frozen|render|install|install-bins>`.
pub(crate) fn cmd_spec<W: Write>(args: &SpecArgs, out: &mut W) -> Result<(), CliError> {
    if args.action == SpecAction::Install {
        return crate::commands_spec::cmd_spec_install(args, out);
    }
    if args.action == SpecAction::Fetch {
        if args.remote.is_some() {
            return crate::commands_spec::cmd_spec_fetch_remote(args, out);
        }
        return crate::commands_rewrite::cmd_spec_fetch(args, out);
    }
    if args.action == SpecAction::InstallBins {
        return crate::commands_spec::cmd_spec_install_bins(args, out);
    }
    let raw = read_regular_file_bounded_checked(&args.model, 16 * 1024 * 1024, args.sandbox)?;
    let model: SpecModel = serde_json::from_slice(&raw)?;
    match args.action {
        SpecAction::Validate => {
            let probe: SpecSynthProbe = match &args.probe {
                Some(p) => {
                    let pr = read_regular_file_bounded_checked(p, 16 * 1024 * 1024, args.sandbox)?;
                    serde_json::from_slice(&pr)?
                }
                None => SpecSynthProbe::default(),
            };
            let report = SpecSynthAgent::validate_spec_model(&model, &probe);
            if args.json {
                write_json(out, &report)?;
            } else {
                writeln!(
                    out,
                    "passed={} failed_rung={:?} indep_verified={}",
                    report.passed, report.failed_rung, report.independent_oracle_verified
                )?;
                for r in &report.rungs {
                    writeln!(
                        out,
                        "  rung {}: [{}] {} — {}",
                        r.rung,
                        if r.passed { "PASS" } else { "FAIL" },
                        r.name,
                        r.detail
                    )?;
                }
                out.flush()?;
            }
            if !report.passed {
                return Err(CliError::runtime(format!(
                    "spec validation failed at rung {:?}",
                    report.failed_rung
                )));
            }
            Ok(())
        }
        SpecAction::CheckFrozen => {
            let bp = args
                .base
                .as_ref()
                .ok_or_else(|| CliError::usage("spec check-frozen requires --base BASE.json"))?;
            let br = read_regular_file_bounded_checked(bp, 16 * 1024 * 1024, args.sandbox)?;
            let base: FrozenBaseSpec = serde_json::from_slice(&br)?;
            match check_frozen_base_compatibility(&base, &model) {
                Ok(()) => {
                    if args.json {
                        write_json(
                            out,
                            &SpecFrozenOkOutput {
                                compatible: true,
                                version: model.version,
                                base_version: base.base_version,
                            },
                        )
                    } else {
                        writeln!(
                            out,
                            "compatible: v{} -> v{}",
                            base.base_version, model.version
                        )?;
                        out.flush()?;
                        Ok(())
                    }
                }
                Err(reason) => {
                    if args.json {
                        write_json(
                            out,
                            &SpecFrozenErrOutput {
                                compatible: false,
                                reason: &reason,
                            },
                        )?;
                    }
                    Err(CliError::runtime(reason))
                }
            }
        }
        SpecAction::Render => {
            let rendered = model.render();
            if let Some(ref dest) = args.out {
                args.sandbox.check_host_write("--out")?;
                write_file_atomic_no_symlink(dest, rendered.as_bytes())?;
                if args.json {
                    return write_json(
                        out,
                        &SpecRenderOutput {
                            out: dest.display().to_string(),
                            bytes: rendered.len(),
                        },
                    );
                }
                writeln!(out, "wrote {} ({} bytes)", dest.display(), rendered.len())?;
                out.flush()?;
                return Ok(());
            }
            out.write_all(rendered.as_bytes())?;
            out.flush()?;
            Ok(())
        }
        SpecAction::Install => crate::commands_spec::cmd_spec_install(args, out),
        SpecAction::Fetch => crate::commands_rewrite::cmd_spec_fetch(args, out),
        SpecAction::InstallBins => crate::commands_spec::cmd_spec_install_bins(args, out),
    }
}

/// Options for `gndli project annotate`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnnotateArgs {
    /// Target binary path.
    pub binary: PathBuf,
    /// Guest address to annotate.
    pub addr: u64,
    /// Annotation key (e.g. `"comment"` or `"bookmark"`).
    pub key: String,
    /// Annotation body text.
    pub text: String,
    /// Optional WAL file path (forbidden in `--secure` mode).
    pub wal: Option<PathBuf>,
    /// Emit JSON output.
    pub json: bool,
    /// Active sandbox policy.
    pub sandbox: SandboxMode,
}

/// Execute `gndli project annotate`.
pub(crate) fn cmd_project_annotate<W: Write>(
    args: &AnnotateArgs,
    out: &mut W,
) -> Result<(), CliError> {
    if args.wal.is_some() {
        args.sandbox.check_host_write("--wal")?;
    }
    let bytes = read_regular_file_bounded_checked(&args.binary, MAX_LOAD_BYTES, args.sandbox)?;
    let opts = LoadOptions::default();
    let mut db = match &args.wal {
        Some(wp) => {
            reject_symlink_if_exists(wp)?;
            let sink = FileWal::open(wp)?;
            let mut db = ProgramDb::with_wal(ArchId::X86_64, Endianness::Little, sink)?;
            let _rep = load_into(&mut db, &bytes, &opts)?;
            db
        }
        None => load_bytes(&bytes, &opts)?.0,
    };
    let rev = {
        let mut tx = db.begin();
        tx.put_annotation(Annotation {
            addr: Address::new(DEFAULT_RAM_SPACE, args.addr),
            key: args.key.clone(),
            text: args.text.clone(),
            provenance: Provenance::certain(ProvenanceKind::User, "cli"),
        })?;
        tx.commit()?
    };
    let payload = AnnotateOutput {
        binary: args.binary.display().to_string(),
        addr: format_hex_addr(args.addr),
        key: &args.key,
        text: &args.text,
        wal: args.wal.as_ref().map(|p| p.display().to_string()),
        revision: rev.seq,
        digest: rev.digest_hex(),
    };
    if args.json {
        write_json(out, &payload)
    } else {
        writeln!(
            out,
            "annotated {} [{}] (rev {})",
            format_hex_addr(args.addr),
            args.key,
            rev.seq
        )?;
        out.flush()?;
        Ok(())
    }
}

/// Execute `gndli serve daemon`.
pub(crate) fn cmd_serve_daemon<W: Write>(args: &DaemonArgs, out: &mut W) -> Result<(), CliError> {
    if let Some(ref tap) = args.tap_socket {
        gndli_agent::validate_tap_socket_path(tap, args.sandbox)?;
    }
    let default_port = deterministic_target_port(&args.target);
    let bind_str = args
        .bind
        .clone()
        .unwrap_or_else(|| format!("127.0.0.1:{default_port}"));
    let sock_addr: std::net::SocketAddr = bind_str
        .parse()
        .map_err(|e| CliError::usage(format!("invalid daemon --bind `{bind_str}`: {e}")))?;
    validate_loopback_addr(&sock_addr)?;

    struct RegistryGuard {
        path: PathBuf,
        target: String,
    }
    impl Drop for RegistryGuard {
        fn drop(&mut self) {
            let _rm = SessionRegistry::new(&self.path).unregister(&self.target);
        }
    }

    let mut registered_port = sock_addr.port();
    if args.dry_run {
        if let Some(ref reg_path) = args.registry
            && args.bind.is_none()
        {
            let existing = SessionRegistry::new(reg_path).list()?;
            let used: std::collections::BTreeSet<u16> = existing
                .iter()
                .filter(|(k, _)| k.as_str() != args.target)
                .map(|(_, v)| v.port)
                .collect();
            registered_port = gndli_agent::allocate_unique_port(&args.target, &used)?;
        }
        let payload = DaemonDryRunOutput {
            status: "ready_dry_run",
            registered: false,
            target: &args.target,
            bind: std::net::SocketAddr::new(sock_addr.ip(), registered_port).to_string(),
            port: registered_port,
            registry: args.registry.as_ref().map(|p| p.display().to_string()),
            tap_socket: args.tap_socket.as_ref().map(|p| p.display().to_string()),
        };
        if args.json {
            return write_json(out, &payload);
        }
        writeln!(
            out,
            "daemon `{}` ready (dry-run, not registered) on {}",
            args.target,
            std::net::SocketAddr::new(sock_addr.ip(), registered_port)
        )?;
        out.flush()?;
        return Ok(());
    }

    let mut _reg_guard: Option<RegistryGuard> = None;
    if let Some(ref reg_path) = args.registry {
        args.sandbox.check_host_write("--registry")?;
        let reg = SessionRegistry::new(reg_path);
        if let Some(max_age) = args.prune_older_than_secs {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            let pruned = reg.prune_older_than(now.saturating_sub(max_age))?;
            tracing::info!(pruned, max_age, "pruned stale session registry entries");
        }
        let entry = if args.bind.is_none() {
            reg.register_auto_port(&args.target, std::process::id(), None, 0)?
        } else {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            reg.register(gndli_agent::SessionRegistryEntry {
                target_id: args.target.clone(),
                port: sock_addr.port(),
                pid: std::process::id(),
                binary_path: None,
                revision: 0,
                started_unix_secs: now,
            })?
        };
        registered_port = entry.port;
        _reg_guard = Some(RegistryGuard {
            path: reg_path.clone(),
            target: args.target.clone(),
        });
    }

    #[cfg(unix)]
    let _tap_guard = match &args.tap_socket {
        Some(tap_path) => {
            let server = gndli_agent::TapSocketServer::bind(tap_path, args.sandbox)?;
            server.set_nonblocking(true)?;
            Some(spawn_tap_accept_loop(server, args.target.clone()))
        }
        None => None,
    };
    #[cfg(not(unix))]
    if args.tap_socket.is_some() {
        return Err(CliError::runtime(
            "--tap-socket requires a Unix platform (unsupported on this OS)",
        ));
    }

    let collab = crate::args::CollabArgs {
        bind: std::net::SocketAddr::new(sock_addr.ip(), registered_port).to_string(),
        max_clients: crate::ws_relay::DEFAULT_MAX_CLIENTS,
        project: None,
        token: None,
        allow_origins: Vec::new(),
        require_origin: false,
        allow_non_loopback: false,
        max_payload: None,
        rate_limit_per_sec: None,
        json: args.json,
        sandbox: args.sandbox,
    };
    crate::commands::cmd_collab(&collab, out)
}

#[cfg(unix)]
const MAX_TAP_PEERS: usize = 16;

#[cfg(unix)]
struct TapLoopGuard {
    shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(unix)]
impl Drop for TapLoopGuard {
    fn drop(&mut self) {
        self.shutdown
            .store(true, std::sync::atomic::Ordering::Release);
        if let Some(handle) = self.handle.take()
            && let Err(payload) = handle.join()
        {
            tracing::error!("gndli tap accept thread panicked: {payload:?}");
        }
    }
}

#[cfg(unix)]
fn spawn_tap_accept_loop(server: gndli_agent::TapSocketServer, target: String) -> TapLoopGuard {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    let shutdown = Arc::new(AtomicBool::new(false));
    let active = Arc::new(AtomicUsize::new(0));
    let loop_shutdown = Arc::clone(&shutdown);
    let handle = match std::thread::Builder::new()
        .name("gndli-tap-accept".to_string())
        .spawn(move || {
            let mut next_id = 0u64;
            while !loop_shutdown.load(Ordering::Acquire) {
                next_id = next_id.wrapping_add(1);
                let label = format!("tap-{target}-{next_id}");
                match server.accept_one(label) {
                    Ok(mut peer) => {
                        let prev = active.fetch_add(1, Ordering::AcqRel);
                        if prev >= MAX_TAP_PEERS {
                            active.fetch_sub(1, Ordering::AcqRel);
                            drop(peer);
                            continue;
                        }
                        let peer_active = Arc::clone(&active);
                        let peer_shutdown = Arc::clone(&loop_shutdown);
                        let peer_target = target.clone();
                        let spawned = std::thread::Builder::new()
                            .name(format!("gndli-tap-peer-{next_id}"))
                            .spawn(move || {
                                while !peer_shutdown.load(Ordering::Acquire) {
                                    match peer.recv_frame(gndli_agent::MAX_PEER_FRAME_BYTES) {
                                        Ok(Some(frame)) => {
                                            let reply = format!(
                                                "{{\"ok\":true,\"target\":{},\"bytes\":{}}}",
                                                serde_json::to_string(&peer_target)
                                                    .unwrap_or_else(|_| "\"\"".to_string()),
                                                frame.len()
                                            );
                                            if peer.send_frame(reply.as_bytes()).is_err() {
                                                break;
                                            }
                                        }
                                        Ok(None) => break,
                                        Err(gndli_agent::AgentError::Io(ref io_err))
                                            if io_err.kind() == std::io::ErrorKind::WouldBlock =>
                                        {
                                            std::thread::sleep(Duration::from_millis(10));
                                        }
                                        Err(gndli_agent::AgentError::Io(ref io_err))
                                            if io_err.kind() == std::io::ErrorKind::TimedOut => {}
                                        Err(err) => {
                                            tracing::warn!("gndli tap peer error: {err}");
                                            break;
                                        }
                                    }
                                }
                                peer_active.fetch_sub(1, Ordering::AcqRel);
                            });
                        if spawned.is_err() {
                            active.fetch_sub(1, Ordering::AcqRel);
                        }
                    }
                    Err(gndli_agent::AgentError::Io(ref io_err))
                        if matches!(
                            io_err.kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                        ) =>
                    {
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    Err(err) => {
                        tracing::warn!("gndli tap accept error: {err}");
                        std::thread::sleep(Duration::from_millis(50));
                    }
                }
            }
        }) {
        Ok(h) => Some(h),
        Err(err) => {
            tracing::error!("gndli failed to spawn tap accept thread: {err}");
            None
        }
    };
    TapLoopGuard { shutdown, handle }
}
