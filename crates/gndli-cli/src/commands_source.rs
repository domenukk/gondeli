// SPDX-License-Identifier: MIT OR Apache-2.0
//! Handlers for persistent `gndli project source-{mount,list,unmount}` commands (`G30`).

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

use gndli_agent::session_gate::AuditSourcesExtDto;
use gndli_agent::session_source_tiers::mcp_args::DEFAULT_COMPILE_COMMANDS_FILE;
use gndli_agent::{
    JniLinkInput, MAX_PATH_REMAPS, ProjectSession, SandboxMode, SourceAuditScope, SourceMountEntry,
    SourceMountRegistry, SourceStructLayout, SourceTierAuditDto, SourceTierReportDto,
    SourceTierRequest, SupplyChainInput, TierAInput, TierBRequest, parse_path_remap_entry,
    parse_source_license, parse_source_role,
};
use gndli_core::SourceRole;
use gndli_loader::LoadOptions;
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::args::resolve_sleigh_dir_for;
use crate::args_source::SourceTierCliOpts;
use crate::commands::read_regular_file_bounded_checked;
use crate::dto::{
    SourceAuditFindingDto, SourceAuditOutput, SourceListOutput, SourceMountOutput,
    SourceUnmountOutput,
};
use crate::error::CliError;
use crate::fs_safe::{
    ensure_dir_no_symlink, reject_symlink_ancestors, reject_symlink_if_exists, strip_trailing_seps,
    write_file_atomic_no_symlink,
};

/// Maximum byte size of a persisted `.gndli/source_mounts.json` registry (`4 MiB`).
const MAX_SOURCE_MOUNT_STORE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum number of `SourceMountEntry` records persisted in one project store.
const MAX_SOURCE_MOUNTS: usize = 1_024;

/// Relative subdirectory inside a Gondeli project holding metadata stores.
const PROJECT_META_DIR: &str = ".gndli";

/// Filename inside `.gndli/` storing persisted external `SourceMount` descriptors.
const SOURCE_MOUNTS_FILE: &str = "source_mounts.json";

/// Maximum byte size of a JSON tier input (`--tier-a`, `--layouts`, `--jni`, `--supply-chain`).
const MAX_TIER_INPUT_BYTES: usize = 16 * 1024 * 1024;

/// Diagnostic emitted when `--allow-tier-b` is combined with `--secure`.
const TIER_B_SECURE_VIOLATION: &str =
    "sandbox violation: Tier-B compile execution (--allow-tier-b) is forbidden in --secure mode";

/// Arguments for `gndli project source-mount`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SourceMountCmdArgs<'a> {
    pub(crate) binary: &'a Path,
    pub(crate) root: &'a Path,
    pub(crate) id: Option<&'a str>,
    pub(crate) role: &'a str,
    pub(crate) license: &'a str,
    pub(crate) path_remap: &'a [String],
    pub(crate) project: Option<&'a Path>,
    pub(crate) json: bool,
    pub(crate) sandbox: SandboxMode,
}

fn write_json<W: Write, T: serde::Serialize>(out: &mut W, value: &T) -> Result<(), CliError> {
    serde_json::to_writer_pretty(&mut *out, value)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

fn source_mount_store_path(project: &Path) -> PathBuf {
    project.join(PROJECT_META_DIR).join(SOURCE_MOUNTS_FILE)
}

fn validate_project_dir(project: &Path, sandbox: SandboxMode) -> Result<PathBuf, CliError> {
    let clean = strip_trailing_seps(project);
    reject_symlink_ancestors(&clean)?;
    sandbox.check_regular_dir(&clean)?;
    if !clean.is_dir() {
        return Err(CliError::runtime(format!(
            "project directory `{}` does not exist or is not a directory",
            project.display()
        )));
    }
    Ok(clean)
}

fn load_source_mount_registry(
    project: &Path,
    sandbox: SandboxMode,
) -> Result<SourceMountRegistry, CliError> {
    let meta_dir = project.join(PROJECT_META_DIR);
    reject_symlink_if_exists(&meta_dir)?;
    let store = source_mount_store_path(project);
    match fs::symlink_metadata(&store) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(CliError::runtime(format!(
                "sandbox violation: refusing to read symlink source-mount store `{}`",
                store.display()
            )));
        }
        Ok(_) => {}
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(SourceMountRegistry::new()),
        Err(err) => return Err(CliError::Io(err)),
    }
    let raw = read_regular_file_bounded_checked(&store, MAX_SOURCE_MOUNT_STORE_BYTES, sandbox)?;
    Ok(serde_json::from_slice(&raw)?)
}

fn save_source_mount_registry(
    project: &Path,
    registry: &SourceMountRegistry,
) -> Result<PathBuf, CliError> {
    if registry.total_len() > MAX_SOURCE_MOUNTS {
        return Err(CliError::runtime(format!(
            "source-mount store exceeds maximum of {MAX_SOURCE_MOUNTS} mounts"
        )));
    }
    let mut bytes = serde_json::to_vec_pretty(registry)?;
    bytes.push(b'\n');
    if bytes.len() > MAX_SOURCE_MOUNT_STORE_BYTES {
        return Err(CliError::runtime(format!(
            "serialized source-mount store ({} bytes) exceeds maximum of {MAX_SOURCE_MOUNT_STORE_BYTES} bytes",
            bytes.len()
        )));
    }
    let meta_dir = project.join(PROJECT_META_DIR);
    ensure_dir_no_symlink(&meta_dir)?;
    let store = source_mount_store_path(project);
    write_file_atomic_no_symlink(&store, &bytes)?;
    Ok(store)
}

pub(crate) fn parse_cli_path_remaps(raw: &[String]) -> Result<Vec<(String, String)>, CliError> {
    if raw.len() > MAX_PATH_REMAPS {
        return Err(CliError::usage(format!(
            "--path-remap exceeds maximum of {MAX_PATH_REMAPS} entries"
        )));
    }
    let mut seen_from = BTreeSet::new();
    let mut out = Vec::with_capacity(raw.len());
    for item in raw {
        let pair = parse_path_remap_entry(item).map_err(|err| CliError::usage(err.to_string()))?;
        if !seen_from.insert(pair.0.clone()) {
            return Err(CliError::usage(format!(
                "duplicate --path-remap source prefix `{}`",
                pair.0
            )));
        }
        out.push(pair);
    }
    Ok(out)
}

pub(crate) fn cmd_project_source_mount<W: Write>(
    args: &SourceMountCmdArgs<'_>,
    out: &mut W,
) -> Result<(), CliError> {
    if args.project.is_some() {
        args.sandbox
            .check_host_write("project source-mount --project")?;
    }
    let clean_root = strip_trailing_seps(args.root);
    args.sandbox.check_regular_input(args.binary)?;
    args.sandbox.check_regular_dir(&clean_root)?;
    if args.sandbox.is_secure() {
        reject_symlink_ancestors(&clean_root)?;
    }
    if !clean_root.is_dir() {
        return Err(CliError::runtime(format!(
            "source root `{}` is not a directory",
            args.root.display()
        )));
    }
    let remaps = parse_cli_path_remaps(args.path_remap)?;
    let session = ProjectSession::new();
    session.set_sandbox_mode(args.sandbox)?;
    let (_rep, _, _) = session.load_binary_file(args.binary, &LoadOptions::default(), false)?;
    let mount_id = args.id.map(str::to_string).unwrap_or_else(|| {
        clean_root
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("source")
            .to_string()
    });
    let entry = SourceMountEntry {
        id: mount_id,
        root_label: clean_root.display().to_string(),
        role: parse_source_role(args.role)?,
        license: parse_source_license(args.license)?,
        path_remap: remaps,
    };
    let _mounted_raw = session.mount_source(entry.clone())?;
    let (count, persisted, store_path) = if let Some(project) = args.project {
        let clean_proj = validate_project_dir(project, args.sandbox)?;
        let mut registry = load_source_mount_registry(&clean_proj, args.sandbox)?;
        registry
            .mount(entry.clone())
            .map_err(|err| CliError::runtime(err.to_string()))?;
        let count = registry.entries().len();
        let saved = save_source_mount_registry(&clean_proj, &registry)?;
        (count, true, Some(saved))
    } else {
        (1, false, None)
    };
    let payload = SourceMountOutput {
        mounted: entry,
        count,
        persisted,
        store_path: store_path.as_ref().map(|p| p.display().to_string()),
    };
    if args.json {
        write_json(out, &payload)
    } else {
        let status = match &store_path {
            Some(p) => format!("persisted to {}", p.display()),
            None => "ephemeral, not persisted; pass --project DIR to persist".to_string(),
        };
        writeln!(
            out,
            "mounted {} -> {} (role={}, license={}, remaps={}, {status})",
            payload.mounted.id,
            clean_root.display(),
            args.role,
            args.license,
            args.path_remap.len(),
        )?;
        out.flush()?;
        Ok(())
    }
}

pub(crate) fn cmd_project_source_list<W: Write>(
    project: &Path,
    exclude_roles: &[String],
    json_out: bool,
    sandbox: SandboxMode,
    out: &mut W,
) -> Result<(), CliError> {
    let clean_proj = validate_project_dir(project, sandbox)?;
    let mut registry = load_source_mount_registry(&clean_proj, sandbox)?;
    for raw in exclude_roles {
        let role: SourceRole = parse_source_role(raw)?;
        registry.exclude_role(role);
    }
    let mounts: Vec<&SourceMountEntry> = registry.entries();
    let store = source_mount_store_path(&clean_proj);
    if json_out {
        return write_json(
            out,
            &SourceListOutput {
                project: clean_proj.display().to_string(),
                store_path: store.display().to_string(),
                count: mounts.len(),
                mounts,
            },
        );
    }
    writeln!(out, "source mounts: {} ({})", mounts.len(), store.display())?;
    for m in mounts {
        writeln!(
            out,
            "  {} -> {} (role={:?}, license={:?}, remaps={})",
            m.id,
            m.root_label,
            m.role,
            m.license,
            m.path_remap.len()
        )?;
    }
    out.flush()?;
    Ok(())
}

pub(crate) fn cmd_project_source_unmount<W: Write>(
    project: &Path,
    id: &str,
    json_out: bool,
    sandbox: SandboxMode,
    out: &mut W,
) -> Result<(), CliError> {
    sandbox.check_host_write("project source-unmount")?;
    let clean_proj = validate_project_dir(project, sandbox)?;
    let mut registry = load_source_mount_registry(&clean_proj, sandbox)?;
    let removed = registry
        .unmount(id)
        .map_err(|err| CliError::runtime(err.to_string()))?;
    let count = registry.entries().len();
    let store = save_source_mount_registry(&clean_proj, &registry)?;
    if json_out {
        return write_json(
            out,
            &SourceUnmountOutput {
                unmounted: removed.id,
                count,
                persisted: true,
                store_path: store.display().to_string(),
            },
        );
    }
    writeln!(
        out,
        "unmounted {} (remaining={count}, store={})",
        removed.id,
        store.display()
    )?;
    out.flush()?;
    Ok(())
}

/// Arguments for `gndli project source-audit`.
#[derive(Clone, Debug)]
pub(crate) struct SourceAuditCmdArgs<'a> {
    pub(crate) binary: &'a Path,
    pub(crate) root: &'a Path,
    pub(crate) func: Option<&'a str>,
    pub(crate) path_remap: &'a [String],
    pub(crate) exclude_roles: &'a [String],
    pub(crate) r8_mapping: Option<&'a Path>,
    pub(crate) supply_chain: Option<&'a Path>,
    pub(crate) sleigh_dir: Option<&'a Path>,
    pub(crate) cache: Option<&'a Path>,
    pub(crate) tiers: &'a SourceTierCliOpts,
    pub(crate) json: bool,
    pub(crate) sandbox: SandboxMode,
}

/// Typed JSON output for `gndli project source-audit` (legacy fields + scoped tier results).
#[derive(Clone, Debug, Serialize)]
struct SourceAuditCliOutput {
    #[serde(flatten)]
    base: SourceAuditOutput,
    scope: SourceAuditScope,
    hints_verified: usize,
    tiers: SourceTierReportDto,
}

fn read_json_input<T: DeserializeOwned>(
    path: Option<&Path>,
    sandbox: SandboxMode,
) -> Result<Option<T>, CliError> {
    let Some(p) = path else {
        return Ok(None);
    };
    let raw = read_regular_file_bounded_checked(p, MAX_TIER_INPUT_BYTES, sandbox)?;
    Ok(Some(serde_json::from_slice(&raw)?))
}

fn build_tier_request(
    args: &SourceAuditCmdArgs<'_>,
    exclude_roles: Vec<SourceRole>,
    path_remap: Vec<(String, String)>,
) -> Result<SourceTierRequest, CliError> {
    let mut req = SourceTierRequest::new(args.root, SourceRole::FirstParty);
    req.func = args.func.map(str::to_string);
    req.exclude_roles = exclude_roles;
    req.path_remap = path_remap;
    req.scope = args.tiers.scope;
    req.tier_a = read_json_input::<TierAInput>(args.tiers.tier_a.as_deref(), args.sandbox)?;
    req.layouts =
        read_json_input::<Vec<SourceStructLayout>>(args.tiers.layouts.as_deref(), args.sandbox)?
            .unwrap_or_default();
    req.jni = read_json_input::<JniLinkInput>(args.tiers.jni.as_deref(), args.sandbox)?;
    req.align = args.tiers.align.clone();
    if args.tiers.allow_tier_b {
        req.tier_b = Some(TierBRequest {
            compile_commands: args
                .tiers
                .compile_commands
                .clone()
                .unwrap_or_else(|| args.root.join(DEFAULT_COMPILE_COMMANDS_FILE)),
            allow_untrusted_build: true,
        });
    }
    Ok(req)
}

fn to_cli_output(
    report: SourceTierAuditDto,
    ext: Option<AuditSourcesExtDto>,
) -> SourceAuditCliOutput {
    let audit = report.audit;
    SourceAuditCliOutput {
        base: SourceAuditOutput {
            root: audit.root,
            files_scanned: audit.files_scanned,
            hints_collected: audit.hints_collected,
            functions_audited: audit.functions_audited,
            finding_count: audit.finding_count,
            findings: audit
                .findings
                .into_iter()
                .map(|f| SourceAuditFindingDto {
                    id: f.id,
                    rule_id: f.rule_id,
                    cwe: f.cwe,
                    severity: f.severity,
                    fidelity: f.fidelity,
                    site_addr: f.site_addr,
                    message: f.message,
                })
                .collect(),
            ext,
        },
        scope: report.scope,
        hints_verified: report.hints_verified,
        tiers: report.tiers,
    }
}

/// Execute `gndli project source-audit` with scoped Tier-A/Tier-B, alignment, layout drift, and
/// JNI linking stages.
pub(crate) fn cmd_project_source_audit<W: Write>(
    args: &SourceAuditCmdArgs<'_>,
    out: &mut W,
) -> Result<(), CliError> {
    if args.tiers.allow_tier_b && args.sandbox.is_secure() {
        return Err(CliError::runtime(TIER_B_SECURE_VIOLATION));
    }
    args.sandbox.check_regular_input(args.binary)?;
    args.sandbox.check_regular_dir(args.root)?;
    if !args.root.is_dir() {
        return Err(CliError::runtime(format!(
            "source root `{}` is not a directory",
            args.root.display()
        )));
    }
    let remaps = parse_cli_path_remaps(args.path_remap)?;
    let mut excl = Vec::with_capacity(args.exclude_roles.len());
    for r in args.exclude_roles {
        excl.push(parse_source_role(r)?);
    }
    let req = build_tier_request(args, excl.clone(), remaps)?;
    let session = ProjectSession::with_paths(
        resolve_sleigh_dir_for(args.sleigh_dir, args.sandbox),
        args.cache.map(Path::to_path_buf),
    );
    session.set_sandbox_mode(args.sandbox)?;
    let (_rep, _, _) = session.load_binary_file(args.binary, &LoadOptions::default(), true)?;
    let report = session.source_audit_tiers_dto(&req)?;
    let ext = if args.r8_mapping.is_some() || args.supply_chain.is_some() {
        let sc = read_json_input::<SupplyChainInput>(args.supply_chain, args.sandbox)?;
        Some(session.audit_sources_ext_dto(
            args.r8_mapping,
            None,
            &[],
            sc.as_ref(),
            args.func,
            &excl,
        )?)
    } else {
        None
    };
    let res = to_cli_output(report, ext);
    if args.json {
        return write_json(out, &res);
    }
    writeln!(
        out,
        "audited {} file(s), {} hint(s) ({} verified), {} function(s) -> {} finding(s) [scope={}]",
        res.base.files_scanned,
        res.base.hints_collected,
        res.hints_verified,
        res.base.functions_audited,
        res.base.finding_count,
        res.scope.as_str()
    )?;
    if let Some(ref ta) = res.tiers.tier_a {
        writeln!(
            out,
            "tier-a: {} span(s), {} macro(s), {} layout(s), {} rejected path(s)",
            ta.stats.spans_inserted,
            ta.stats.macros_inserted,
            ta.stats.layouts_inserted,
            ta.stats.rejected_paths
        )?;
    }
    if let Some(ref tb) = res.tiers.tier_b {
        writeln!(
            out,
            "tier-b: {}/{} entr(y/ies) compiled ({} total)",
            tb.succeeded, tb.entries_run, tb.entries_total
        )?;
    }
    for a in &res.tiers.alignments {
        writeln!(
            out,
            "align {}:{} -> {} [{:?}] {}",
            a.file, a.line, a.entry, a.status, a.reason
        )?;
    }
    for l in &res.tiers.layouts {
        writeln!(out, "layout {} [{:?}]", l.name, l.report.status)?;
    }
    for j in &res.tiers.jni_links {
        writeln!(
            out,
            "jni {}.{}{} -> {} [{:?}]",
            j.class_name, j.method_name, j.descriptor, j.native_addr, j.kind
        )?;
    }
    out.flush()?;
    Ok(())
}
