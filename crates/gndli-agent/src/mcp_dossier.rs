// SPDX-License-Identifier: MIT OR Apache-2.0
//! Budgeted first-turn strongly-typed `project.dossier` summary and `project.vcs_*` MCP handlers.
//!
//! Keeps the 16-tool MCP v2 catalog intact by exposing dossier & VCS actions under `project`.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, FuncId, IsaFeatureProfile, SymbolKind};
use gndli_lift::CfgEdgeKind;
use gndli_loader::PackerInfo;
use serde::Serialize;

use crate::agents::LoaderAgent;
use crate::codec::format_hex_addr;
use crate::error::AgentError;
use crate::mcp_tools_dto::ProjectInfoWorkspaceResponse;
use crate::mcp_v2_args::ProjectArgs;
use crate::sandbox::SandboxMode;
use crate::session::{AgentWorkspace, IsaFeaturesDto};
use crate::types_parse::format_type_brief;

const DEFAULT_TOP_FUNCTIONS: usize = 15;
const MAX_TOP_FUNCTIONS: usize = 50;
const DEFAULT_MAX_IMPORTS: usize = 30;
const MAX_IMPORTS: usize = 200;
const DEFAULT_MAX_STRINGS: usize = 20;
const MAX_STRINGS: usize = 100;
const MAX_STRING_PREVIEW_BYTES: usize = 160;
const SCORE_IN_DEGREE_WEIGHT: u64 = 64;
const SCORE_OUT_DEGREE_WEIGHT: u64 = 32;
const SCORE_COMPLEXITY_WEIGHT: u64 = 48;
const SCORE_ENTRY_BONUS: u64 = 256;

/// Summary of `LoaderAgent::recommend_load_plan` embedded in [`DossierResponse`].
#[derive(Clone, Debug, Serialize)]
pub(crate) struct DossierLoaderPlanDto {
    pub format: String,
    pub arch: Option<String>,
    pub endian: Option<String>,
    pub language_id: Option<String>,
    pub compiler_id: Option<String>,
    pub has_sla: bool,
    pub preferred_archives: Vec<String>,
    pub confidence_bps: u16,
}

/// Priority function item inside [`DossierResponse`].
#[derive(Clone, Debug, Serialize)]
pub(crate) struct DossierFuncDto {
    pub id: u64,
    pub name: String,
    pub entry: String,
    pub size: u64,
    pub score: u64,
    pub is_entry: bool,
    pub call_in_degree: usize,
    pub call_out_degree: usize,
    pub complexity: Option<u32>,
    pub signature: Option<String>,
}

/// Import item inside [`DossierResponse`].
#[derive(Clone, Debug, Serialize)]
pub(crate) struct DossierImportDto {
    pub name: String,
    pub addr: String,
    #[serde(rename = "type")]
    pub ty: Option<String>,
}

/// Suspicious string item inside [`DossierResponse`].
#[derive(Clone, Debug, Serialize)]
pub(crate) struct DossierStringDto {
    pub addr: String,
    pub segment: String,
    pub reason: &'static str,
    pub value: String,
}

/// Attached/detached VCS status summary inside [`DossierResponse`].
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum DossierVcsDto {
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    Detached { attached: bool, root: String },
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    Attached {
        attached: bool,
        root: String,
        head_commit: String,
        head_change: String,
        dirty_files: usize,
        unresolved_conflicts: usize,
        targets: Vec<String>,
    },
}

/// Strongly-typed response returned by `project(action="dossier")`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct DossierResponse {
    pub project: ProjectInfoWorkspaceResponse,
    pub packer: Option<PackerInfo>,
    pub isa_features: IsaFeaturesDto,
    pub loader_plan: Option<DossierLoaderPlanDto>,
    pub entry_points: Vec<String>,
    pub top_functions: Vec<DossierFuncDto>,
    pub imports: Vec<DossierImportDto>,
    pub total_imports: usize,
    pub suspicious_strings: Vec<DossierStringDto>,
    pub vcs: Option<DossierVcsDto>,
    pub truncated: bool,
}

/// Strongly-typed response returned by `project(action="vcs_conflicts")`.
#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
#[derive(Clone, Debug, Serialize)]
pub(crate) struct VcsConflictsResponse {
    pub count: usize,
    pub conflicts: Vec<crate::vcs::SemanticConflict>,
}

/// Strongly-typed response returned by `project(action="vcs_resolve")`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct VcsResolveResponse {
    pub resolved: String,
    pub choice: String,
    pub remaining_conflicts: usize,
    pub committed: bool,
    pub commit_id: Option<String>,
}

struct RankedFunc {
    score: u64,
    size: u64,
    entry: u64,
    id: FuncId,
    name: String,
    signature: Option<String>,
    is_entry: bool,
    call_in_degree: usize,
    call_out_degree: usize,
    complexity: Option<u32>,
}

struct RankedString {
    priority: u8,
    addr: String,
    segment: String,
    reason: &'static str,
    value: String,
}

/// Build a single budgeted first-turn LLM-agent summary (`project.dossier`).
pub(crate) fn handle_project_dossier(
    workspace: &AgentWorkspace,
    args: &ProjectArgs,
    sandbox: SandboxMode,
) -> Result<DossierResponse, AgentError> {
    let sess = workspace.active_session();
    let top_n = args
        .top_n
        .unwrap_or(DEFAULT_TOP_FUNCTIONS)
        .clamp(1, MAX_TOP_FUNCTIONS);
    let max_imports = args
        .max_imports
        .unwrap_or(DEFAULT_MAX_IMPORTS)
        .min(MAX_IMPORTS);
    let max_strings = args
        .max_strings
        .unwrap_or(DEFAULT_MAX_STRINGS)
        .min(MAX_STRINGS);

    let project = ProjectInfoWorkspaceResponse {
        info: sess.project_info_dto()?,
        active_target: workspace.active_id().to_string(),
        targets: workspace.list_sessions(),
        packed_lift_cache: None,
        lift_cache_stats: None,
    };

    let (isa_features, entry_points, loader_plan, packer, top_functions, imports, total_imports) = {
        let inner = sess.lock()?;
        let Some(ref db) = inner.db else {
            return Err(AgentError::NoProjectLoaded);
        };
        let view = db.view();
        let rev = view.revision();
        let isa_features = inner.load_report.as_ref().map_or_else(
            || IsaFeatureProfile::from_arch_default(view.arch()),
            |r| r.isa_features,
        );
        let entry_addrs: Vec<Address> = inner
            .load_report
            .as_ref()
            .map(|r| r.entry_points.clone())
            .unwrap_or_default();
        let entry_set: BTreeSet<u64> = entry_addrs.iter().map(|a| a.offset).collect();
        let entry_points: Vec<String> = entry_addrs
            .iter()
            .map(|a| format_hex_addr(a.offset))
            .collect();
        let packer = inner.load_report.as_ref().map(|r| r.packer.clone());

        let loader_plan = if let Some(raw) = inner.raw_image_bytes.as_deref() {
            let sleigh_dir = inner.resolved_sleigh_dir();
            let archive_dir = inner.type_archive_dir.as_deref();
            if sandbox.is_secure() {
                if let Some(ref sd) = sleigh_dir
                    && std::fs::symlink_metadata(sd).is_ok()
                {
                    sandbox.check_regular_dir(sd)?;
                }
                if let Some(ad) = archive_dir
                    && std::fs::symlink_metadata(ad).is_ok()
                {
                    sandbox.check_regular_dir(ad)?;
                }
            }
            let plan = LoaderAgent::recommend_load_plan(raw, sleigh_dir.as_deref(), archive_dir);
            Some(DossierLoaderPlanDto {
                format: plan.format.to_string(),
                arch: plan.arch.map(|a| a.to_string()),
                endian: plan.endian.map(|e| e.to_string()),
                language_id: plan.language_id,
                compiler_id: plan.compiler_id,
                has_sla: plan.has_sla,
                preferred_archives: plan.preferred_archives,
                confidence_bps: plan.confidence_bps,
            })
        } else {
            None
        };

        let mut entry_to_fid: BTreeMap<u64, FuncId> = BTreeMap::new();
        for f in view.functions() {
            let _p = entry_to_fid.entry(f.entry.offset).or_insert(f.id);
        }
        let mut in_deg: BTreeMap<FuncId, usize> = BTreeMap::new();
        let mut out_deg: BTreeMap<FuncId, usize> = BTreeMap::new();

        for f in view.functions() {
            if let Some(lifted) = inner.lifted_cache.get(&(rev, f.entry)) {
                let mut seen_targets: BTreeSet<u64> = BTreeSet::new();
                for bb in lifted.blocks.values() {
                    for edge in &bb.edges {
                        if edge.kind == CfgEdgeKind::Call
                            && let Some(t) = edge.target
                            && seen_targets.insert(t.offset)
                            && let Some(&callee) = entry_to_fid.get(&t.offset)
                        {
                            *out_deg.entry(f.id).or_insert(0) += 1;
                            *in_deg.entry(callee).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        for edge in view.indirect_edges() {
            if let (Some(&src), Some(&dst)) = (
                entry_to_fid.get(&edge.from.offset),
                entry_to_fid.get(&edge.to.offset),
            ) {
                *out_deg.entry(src).or_insert(0) += 1;
                *in_deg.entry(dst).or_insert(0) += 1;
            }
        }
        for reloc in view.relocations() {
            if let Some(target) = reloc.target_addr
                && let Some(&callee) = entry_to_fid.get(&target.offset)
            {
                *in_deg.entry(callee).or_insert(0) += 1;
            }
        }

        let mut ranked: Vec<RankedFunc> = view
            .functions()
            .filter(|f| !f.is_thunk)
            .map(|f| {
                let size = f.size.unwrap_or(0);
                let cin = in_deg.get(&f.id).copied().unwrap_or(0);
                let cout = out_deg.get(&f.id).copied().unwrap_or(0);
                let is_entry = entry_set.contains(&f.entry.offset);
                let complexity = inner
                    .decomp_cache
                    .get(&(rev, f.id))
                    .map(|d| d.metrics.cyclomatic_complexity);
                let score = size
                    .saturating_add((cin as u64).saturating_mul(SCORE_IN_DEGREE_WEIGHT))
                    .saturating_add((cout as u64).saturating_mul(SCORE_OUT_DEGREE_WEIGHT))
                    .saturating_add(
                        u64::from(complexity.unwrap_or(0)).saturating_mul(SCORE_COMPLEXITY_WEIGHT),
                    )
                    .saturating_add(if is_entry { SCORE_ENTRY_BONUS } else { 0 });
                let signature = f
                    .signature
                    .map(|tid| format_type_brief(view.types(), tid, 0));
                RankedFunc {
                    score,
                    size,
                    entry: f.entry.offset,
                    id: f.id,
                    name: f.name.clone(),
                    signature,
                    is_entry,
                    call_in_degree: cin,
                    call_out_degree: cout,
                    complexity,
                }
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.score
                .cmp(&a.score)
                .then_with(|| b.size.cmp(&a.size))
                .then_with(|| a.entry.cmp(&b.entry))
                .then_with(|| a.id.cmp(&b.id))
        });
        ranked.truncate(top_n);

        let top_functions: Vec<DossierFuncDto> = ranked
            .into_iter()
            .map(|rf| DossierFuncDto {
                id: rf.id.0,
                name: rf.name,
                entry: format_hex_addr(rf.entry),
                size: rf.size,
                score: rf.score,
                is_entry: rf.is_entry,
                call_in_degree: rf.call_in_degree,
                call_out_degree: rf.call_out_degree,
                complexity: rf.complexity,
                signature: rf.signature,
            })
            .collect();

        let mut import_syms: Vec<_> = view
            .symbols()
            .filter(|s| s.kind == SymbolKind::Import)
            .collect();
        import_syms.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.addr.cmp(&b.addr)));
        let total_imports = import_syms.len();
        import_syms.truncate(max_imports);
        let imports: Vec<DossierImportDto> = import_syms
            .into_iter()
            .map(|s| DossierImportDto {
                name: s.name.clone(),
                addr: format_hex_addr(s.addr.offset),
                ty: s.ty.map(|tid| format_type_brief(view.types(), tid, 0)),
            })
            .collect();

        (
            isa_features,
            entry_points,
            loader_plan,
            packer,
            top_functions,
            imports,
            total_imports,
        )
    };

    let mut suspicious: Vec<RankedString> = Vec::new();
    if max_strings > 0 {
        let strings = sess.list_strings(4, None)?;
        for s in strings {
            if let Some((priority, reason)) = classify_suspicious_string(&s.value) {
                suspicious.push(RankedString {
                    priority,
                    addr: s.addr,
                    segment: s.segment,
                    reason,
                    value: clip_utf8(&s.value, MAX_STRING_PREVIEW_BYTES),
                });
            }
        }
        suspicious.sort_by(|a, b| {
            b.priority
                .cmp(&a.priority)
                .then_with(|| a.addr.cmp(&b.addr))
                .then_with(|| a.value.cmp(&b.value))
        });
        suspicious.truncate(max_strings);
    }
    let suspicious_strings: Vec<DossierStringDto> = suspicious
        .into_iter()
        .map(|rs| DossierStringDto {
            addr: rs.addr,
            segment: rs.segment,
            reason: rs.reason,
            value: rs.value,
        })
        .collect();

    let vcs = read_optional_vcs_status(workspace, args.project_dir.as_deref(), sandbox)?;

    Ok(DossierResponse {
        project,
        packer,
        isa_features: IsaFeaturesDto {
            bits: isa_features.bits(),
            names: isa_features
                .names()
                .into_iter()
                .map(str::to_string)
                .collect(),
            display: isa_features.to_string(),
        },
        loader_plan,
        entry_points,
        top_functions,
        imports,
        total_imports,
        suspicious_strings,
        vcs,
        truncated: false,
    })
}

fn classify_suspicious_string(value: &str) -> Option<(u8, &'static str)> {
    let lower = value.to_ascii_lowercase();
    if lower.contains("/bin/sh")
        || lower.contains("/bin/bash")
        || lower.contains("cmd.exe")
        || lower.contains("powershell")
        || lower.contains("/etc/passwd")
        || lower.contains("/etc/shadow")
    {
        return Some((100, "shell_or_sensitive_path"));
    }
    if lower.contains("-----begin ") || lower.contains("private key") || lower.contains("api_key") {
        return Some((95, "secret_or_key_material"));
    }
    if lower.contains("http://")
        || lower.contains("https://")
        || lower.contains("ws://")
        || lower.contains("wss://")
        || lower.contains("ftp://")
    {
        return Some((90, "url"));
    }
    if value.contains("%n") || value.contains("%s") {
        return Some((85, "format_string"));
    }
    for kw in [
        "password", "passwd", "secret", "token", "auth", "bearer", "admin", "root",
    ] {
        if lower.contains(kw) {
            return Some((80, "credential_or_auth"));
        }
    }
    for kw in [
        "system", "popen", "execve", "strcpy", "sprintf", "memcpy", "dlopen", "chmod", "socket",
        "connect", "eval(",
    ] {
        if lower.contains(kw) {
            return Some((75, "exec_or_sink_keyword"));
        }
    }
    if looks_like_ipv4(value) {
        return Some((70, "ipv4_literal"));
    }
    None
}

fn looks_like_ipv4(s: &str) -> bool {
    let mut parts = s.trim().split('.');
    let mut count = 0u8;
    for part in parts.by_ref() {
        if part.is_empty() || part.len() > 3 || !part.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        if part.parse::<u8>().is_err() {
            return false;
        }
        count += 1;
        if count > 4 {
            return false;
        }
    }
    count == 4
}

fn clip_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let keep = max_bytes.saturating_sub(3);
    let mut end = keep.min(s.len());
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &s[..end])
}

#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
fn check_secure_project_dirs(
    dir: &std::path::Path,
    sandbox: SandboxMode,
) -> Result<(), AgentError> {
    if sandbox.is_secure() {
        sandbox.check_regular_dir(dir)?;
        let gndli_dir = dir.join(".gndli");
        if std::fs::symlink_metadata(&gndli_dir).is_ok() {
            sandbox.check_regular_dir(&gndli_dir)?;
        }
        let jj_dir = gndli_dir.join("jj");
        if std::fs::symlink_metadata(&jj_dir).is_ok() {
            sandbox.check_regular_dir(&jj_dir)?;
        }
    }
    Ok(())
}

#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
pub(crate) fn resolve_project_dir<'a>(
    workspace: &'a AgentWorkspace,
    project_dir: Option<&'a str>,
    sandbox: SandboxMode,
) -> Result<&'a std::path::Path, AgentError> {
    let path = match project_dir.filter(|s| !s.trim().is_empty()) {
        Some(raw) => std::path::Path::new(raw),
        None => workspace.project_dir().ok_or_else(|| {
            AgentError::InvalidArgument(
                "VCS action requires `project_dir` (or an AgentWorkspace with project_dir configured)"
                    .to_string(),
            )
        })?,
    };
    check_secure_project_dirs(path, sandbox)?;
    Ok(path)
}

#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
fn read_optional_vcs_status(
    workspace: &AgentWorkspace,
    project_dir: Option<&str>,
    sandbox: SandboxMode,
) -> Result<Option<DossierVcsDto>, AgentError> {
    let Some(dir) = project_dir
        .filter(|s| !s.trim().is_empty())
        .map(std::path::Path::new)
        .or_else(|| workspace.project_dir())
    else {
        return Ok(None);
    };
    check_secure_project_dirs(dir, sandbox)?;
    if !dir.join(".gndli/jj").is_dir() {
        return Ok(Some(DossierVcsDto::Detached {
            attached: false,
            root: dir.display().to_string(),
        }));
    }
    let repo = crate::vcs::JjProjectRepo::open(dir, crate::vcs::VcsIdentity::default())?;
    let st = repo.status()?;
    Ok(Some(DossierVcsDto::Attached {
        attached: true,
        root: st.root,
        head_commit: st.head_commit,
        head_change: st.head_change,
        dirty_files: st.dirty_files,
        unresolved_conflicts: st.unresolved_conflicts,
        targets: st.targets,
    }))
}

#[cfg(not(all(feature = "vcs-jj", not(target_arch = "wasm32"))))]
fn read_optional_vcs_status(
    _workspace: &AgentWorkspace,
    _project_dir: Option<&str>,
    _sandbox: SandboxMode,
) -> Result<Option<DossierVcsDto>, AgentError> {
    Ok(None)
}

/// MCP handler for `project.vcs_status`.
#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
pub(crate) fn handle_project_vcs_status(
    workspace: &AgentWorkspace,
    args: &ProjectArgs,
    sandbox: SandboxMode,
) -> Result<crate::vcs::VcsStatus, AgentError> {
    let dir = resolve_project_dir(workspace, args.project_dir.as_deref(), sandbox)?;
    let repo = crate::vcs::JjProjectRepo::open(dir, crate::vcs::VcsIdentity::default())?;
    repo.status()
}

/// MCP handler for `project.vcs_status` when `vcs-jj` is disabled.
#[cfg(not(all(feature = "vcs-jj", not(target_arch = "wasm32"))))]
pub(crate) fn handle_project_vcs_status(
    _workspace: &AgentWorkspace,
    _args: &ProjectArgs,
    _sandbox: SandboxMode,
) -> Result<DossierVcsDto, AgentError> {
    Err(AgentError::Unsupported(
        "VCS actions require building `gndli-agent` with `--features vcs-jj` (non-wasm32)"
            .to_string(),
    ))
}

/// MCP handler for `project.vcs_conflicts`.
#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
pub(crate) fn handle_project_vcs_conflicts(
    workspace: &AgentWorkspace,
    args: &ProjectArgs,
    sandbox: SandboxMode,
) -> Result<VcsConflictsResponse, AgentError> {
    let dir = resolve_project_dir(workspace, args.project_dir.as_deref(), sandbox)?;
    let repo = crate::vcs::JjProjectRepo::open(dir, crate::vcs::VcsIdentity::default())?;
    let conflicts = repo.list_conflicts()?;
    Ok(VcsConflictsResponse {
        count: conflicts.len(),
        conflicts,
    })
}

/// MCP handler for `project.vcs_conflicts` when `vcs-jj` is disabled.
#[cfg(not(all(feature = "vcs-jj", not(target_arch = "wasm32"))))]
pub(crate) fn handle_project_vcs_conflicts(
    _workspace: &AgentWorkspace,
    _args: &ProjectArgs,
    _sandbox: SandboxMode,
) -> Result<VcsResolveResponse, AgentError> {
    Err(AgentError::Unsupported(
        "VCS actions require building `gndli-agent` with `--features vcs-jj` (non-wasm32)"
            .to_string(),
    ))
}

/// MCP handler for `project.vcs_resolve` (also accepted as `vcs.resolve`).
pub(crate) fn handle_project_vcs_resolve(
    workspace: &AgentWorkspace,
    args: &ProjectArgs,
    sandbox: SandboxMode,
) -> Result<VcsResolveResponse, AgentError> {
    sandbox.check_host_write("vcs.resolve")?;
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    {
        let dir = resolve_project_dir(workspace, args.project_dir.as_deref(), sandbox)?;
        let conflict_id = args
            .conflict_id
            .as_deref()
            .or(args.id.as_deref())
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                AgentError::InvalidArgument("vcs.resolve requires `conflict_id`".to_string())
            })?;
        let choice_raw = args.choice.as_deref().ok_or_else(|| {
            AgentError::InvalidArgument(
                "vcs.resolve requires `choice` (`ours`, `theirs`, `base`, or `custom`)".to_string(),
            )
        })?;
        let choice = match choice_raw.trim().to_ascii_lowercase().as_str() {
            "ours" => crate::vcs::ConflictChoice::Ours,
            "theirs" => crate::vcs::ConflictChoice::Theirs,
            "base" => crate::vcs::ConflictChoice::Base,
            "custom" => {
                let toml_text = if let Some(raw_toml) = args.custom_toml.as_deref() {
                    raw_toml.to_string()
                } else if let Some(ref custom_val) = args.custom {
                    let tv = custom_val.to_toml_value()?;
                    toml::to_string_pretty(&tv).map_err(|err| {
                        AgentError::InvalidArgument(format!(
                            "cannot serialize custom JSON to TOML: {err}"
                        ))
                    })?
                } else {
                    return Err(AgentError::InvalidArgument(
                        "vcs.resolve with choice=\"custom\" requires `custom` (JSON) or `custom_toml` (string)"
                            .to_string(),
                    ));
                };
                crate::vcs::ConflictChoice::Custom(toml_text)
            }
            other => {
                return Err(AgentError::InvalidArgument(format!(
                    "invalid vcs.resolve choice `{other}` (expected ours|theirs|base|custom)"
                )));
            }
        };
        let mut identity = crate::vcs::VcsIdentity::default();
        if let Some(author) = args.author.as_deref().filter(|s| !s.trim().is_empty()) {
            identity.name = author.to_string();
        }
        if let Some(email) = args.email.as_deref().filter(|s| !s.trim().is_empty()) {
            identity.email = email.to_string();
        }
        let mut repo = crate::vcs::JjProjectRepo::open(dir, identity)?;
        let remaining = repo.resolve_conflict(conflict_id, &choice)?;
        let commit = args.commit.unwrap_or(false);
        let commit_id = if commit {
            let msg = args
                .message
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("resolve conflict {conflict_id} ({choice_raw})"));
            Some(repo.snapshot_commit(&msg)?.commit_id)
        } else {
            None
        };
        Ok(VcsResolveResponse {
            resolved: conflict_id.to_string(),
            choice: choice_raw.trim().to_ascii_lowercase(),
            remaining_conflicts: remaining,
            committed: commit,
            commit_id,
        })
    }
    #[cfg(not(all(feature = "vcs-jj", not(target_arch = "wasm32"))))]
    {
        let _unused = (workspace, args);
        Err(AgentError::Unsupported(
            "VCS actions require building `gndli-agent` with `--features vcs-jj` (non-wasm32)"
                .to_string(),
        ))
    }
}
