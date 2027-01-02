//! MCP v2 compact-16 tool profile, `--tools` group filtering, `llm_tool::ToolDefinition`
//! projection, and strongly-typed composite dispatch.

use std::collections::BTreeSet;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::path::PathBuf;

use gndli_core::AnalysisPolicy;
use gndli_ir::IrFormatOptions;
use gndli_loader::{
    ArchiveImportStats, TypeArchiveFormat, TypeArchiveOptions, detect_type_archive_format,
};
use llm_tool::{ToolEffect, ToolProvenance};
use serde::{Deserialize, Serialize};

use crate::agents::{AutoLoadPlan, LoaderAgent};
use crate::codec::decode_base64;
use crate::error::AgentError;
use crate::mcp_dossier::{
    DossierResponse, VcsResolveResponse, handle_project_dossier, handle_project_vcs_conflicts,
    handle_project_vcs_resolve, handle_project_vcs_status,
};
use crate::mcp_tools::tool_load_binary;
use crate::mcp_tools_args::LoadBinaryArgs;
use crate::mcp_tools_dto::{
    LoadBinaryResponse, ProjectInfoWorkspaceResponse, ProjectTargetsResponse, SaveLiftCacheResponse,
};
mod catalog;

pub use catalog::*;

use crate::mcp_v2_args::{AgentsArgs, DisasmArgs, ProjectAction, ProjectArgs};
use crate::mcp_vcs::{VcsExtraResponse, handle_project_vcs_extra};
use crate::sandbox::SandboxMode;
use crate::sanitize::OutputSanitization;
use crate::session::AgentWorkspace;
use crate::session_ir::{FunctionIrOutput, IrOutputMode};

const DEFAULT_IR_PCODE_COUNT: usize = 64;

/// Shared immutable dispatch parameters passed to typed MCP tool handlers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ToolDispatchCtx {
    pub profile: McpProfile,
    pub sandbox: SandboxMode,
    pub max_bytes: usize,
    pub compact: bool,
    pub sanitization: OutputSanitization,
}

/// Tool-surface profile advertised by [`crate::McpServer`] on `tools/list`.
///
/// Regardless of advertised profile, `tools/call` accepts both the 16 composite `v2` tool
/// names and the 31 flat legacy tool names (subject to any active `--tools` group filter).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpProfile {
    /// Compact 16 orthogonal composite `snake_case` tools (`--profile=v2`).
    #[default]
    V2Compact,
    /// Full 31 flat legacy tools (`--profile=full`).
    Full,
    /// Opt-in 52 Ghidra-compatible routes (`--profile=ghidra-compat`).
    GhidraCompat,
}

impl McpProfile {
    /// Parse a CLI profile selector (`v2` | `compact` | `full` | `ghidra-compat`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "v2" | "v2_compact" | "compact" => Ok(Self::V2Compact),
            "full" | "legacy" => Ok(Self::Full),
            "ghidra-compat" | "ghidra_compat" | "ghidra" => Ok(Self::GhidraCompat),
            other => Err(format!(
                "invalid MCP profile `{other}` (expected `v2`, `full`, or `ghidra-compat`)"
            )),
        }
    }

    /// Return the canonical CLI name (`"v2"`, `"full"`, or `"ghidra-compat"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V2Compact => "v2",
            Self::Full => "full",
            Self::GhidraCompat => "ghidra-compat",
        }
    }
}

/// Opt-in tool group for `--tools <group1,group2>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolGroup {
    /// Project lifecycle, inspection, and transactional mutations.
    Core,
    /// Disassembly, IR/P-code, diffing, source mounts/overlays, and non-decompile export.
    Static,
    /// High-level decompilation (`decomp`, `decompile`, `export_c`, `export_rs`).
    Decomp,
    /// Emulation, full-system boot, and coverage-guided fuzzing.
    Dynamic,
    /// GNDQL queries, CWE scans, symbolic execution, and fidelity verification.
    Query,
    /// Read-only assembly, code-cave discovery, and in-memory patch/BPS previews.
    Patch,
    /// Autonomous analysis agents (wavefront, loader, spec synth, deobf).
    Agents,
}

impl ToolGroup {
    /// Parse a single group token.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "core" => Ok(Self::Core),
            "static" => Ok(Self::Static),
            "decomp" | "decompile" => Ok(Self::Decomp),
            "dynamic" => Ok(Self::Dynamic),
            "query" => Ok(Self::Query),
            "patch" => Ok(Self::Patch),
            "agents" => Ok(Self::Agents),
            other => Err(format!(
                "unknown tool group `{other}` (expected core, static, decomp, dynamic, query, patch, or agents)"
            )),
        }
    }

    /// Parse a comma-separated list of tool groups.
    pub fn parse_list(raw: &str) -> Result<BTreeSet<Self>, String> {
        let mut out = BTreeSet::new();
        for part in raw.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let _ins = out.insert(Self::parse(trimmed)?);
        }
        if out.is_empty() {
            return Err("`--tools` must list at least one group".to_string());
        }
        Ok(out)
    }

    /// Return the canonical lowercase group identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Static => "static",
            Self::Decomp => "decomp",
            Self::Dynamic => "dynamic",
            Self::Query => "query",
            Self::Patch => "patch",
            Self::Agents => "agents",
        }
    }
}

/// Canonical ordered list of the 16 compact `v2` composite MCP tool names.
pub const V2_TOOL_NAMES: &[&str] = &[
    "agents", "decomp", "diff", "disasm", "emu", "export", "fuzz", "inspect", "mutate", "patch",
    "project", "query", "source", "sys", "verify", "world",
];

/// Map any MCP tool name (16 compact `v2`, 31 flat legacy, or 52 Ghidra-compat) to its [`ToolGroup`].
#[must_use]
pub fn tool_group_for_name(name: &str) -> Option<ToolGroup> {
    match name {
        "project" | "inspect" | "mutate" | "load_binary" | "project_info" | "list_functions"
        | "list_symbols" | "list_strings" | "list_segments" | "read_bytes" | "set_symbol"
        | "set_comment" | "set_type" | "set_prototype" | "batch_mutate" => Some(ToolGroup::Core),
        "disasm" | "diff" | "source" | "export" => Some(ToolGroup::Static),
        "decomp" | "decompile" | "source_overlay" | "export_c" | "export_rs" => {
            Some(ToolGroup::Decomp)
        }
        "emu" | "sys" | "world" | "fuzz" | "emu_run" | "emu_snapshot" | "ttd_seek"
        | "symbiosis_commit" | "sys_boot" => Some(ToolGroup::Dynamic),
        "query" | "verify" | "run_gndql" | "cwe_scan" | "symbex_reach" | "verify_rungs" => {
            Some(ToolGroup::Query)
        }
        "patch" => Some(ToolGroup::Patch),
        "agents"
        | "wavefront_next"
        | "wavefront_complete"
        | "loader_agent_analyze"
        | "spec_synth_validate"
        | "deobf_probe" => Some(ToolGroup::Agents),
        other => crate::ghidra_compat::ghidra_compat_group(other),
    }
}

/// Classify the [`ToolEffect`] (`ReadOnly`, `Mutating`, or `Destructive`) of any Gondeli MCP tool.
#[must_use]
pub fn tool_effect_for_name(name: &str) -> ToolEffect {
    match name {
        "inspect"
        | "disasm"
        | "decomp"
        | "query"
        | "verify"
        | "export"
        | "patch"
        | "project_info"
        | "list_functions"
        | "list_symbols"
        | "list_strings"
        | "list_segments"
        | "read_bytes"
        | "decompile"
        | "source_overlay"
        | "run_gndql"
        | "cwe_scan"
        | "symbex_reach"
        | "verify_rungs"
        | "export_c"
        | "export_rs"
        | "loader_agent_analyze"
        | "spec_synth_validate" => ToolEffect::ReadOnly,
        "project" | "mutate" | "emu" | "sys" | "world" | "diff" | "source" | "agents" | "fuzz"
        | "load_binary" | "set_symbol" | "set_comment" | "set_type" | "set_prototype"
        | "batch_mutate" | "emu_run" | "emu_snapshot" | "ttd_seek" | "symbiosis_commit"
        | "sys_boot" | "wavefront_next" | "wavefront_complete" | "deobf_probe" => {
            ToolEffect::Mutating
        }
        other => crate::ghidra_compat::ghidra_compat_effect(other),
    }
}

/// Classify the [`ToolProvenance`] tier of any Gondeli MCP tool.
#[must_use]
pub fn tool_provenance_for_name(name: &str) -> ToolProvenance {
    match name {
        "project_info" | "wavefront_next" | "wavefront_complete" => ToolProvenance::Trusted,
        _ => ToolProvenance::WorkspaceLocal,
    }
}

/// Lightweight typed pre-dispatch probe extracting policy/sandbox/budget fields from raw JSON
/// arguments without building an untyped `serde_json::Value` DOM.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct CallSecurityProbe {
    pub action: Option<String>,
    pub insn: Option<serde::de::IgnoredAny>,
    pub include_decomp: Option<bool>,
    pub include_ir: Option<bool>,
    pub include_rs: Option<bool>,
    pub use_jit: Option<BoolOrNonFalse>,
    pub jit: Option<BoolOrNonFalse>,
    pub use_z3: Option<BoolOrNonFalse>,
    pub z3: Option<BoolOrNonFalse>,
    pub use_bitwuzla: Option<BoolOrNonFalse>,
    pub bitwuzla: Option<BoolOrNonFalse>,
    pub plugin: Option<PresentValue>,
    pub plugins: Option<PresentValue>,
    pub dynamic_plugin: Option<PresentValue>,
    pub tap: Option<NonNullPresent>,
    pub slirp: Option<BoolOrNonFalse>,
    pub share_9p: Option<NonNullPresent>,
    pub host_fs: Option<BoolOrNonFalse>,
    pub sysroot: Option<NonNullPresent>,
    pub rw_sysroot: Option<NonNullPresent>,
    pub net_mode: Option<String>,
    #[cfg(feature = "lua-jit")]
    pub lua_script: Option<NonNullPresent>,
    pub lua_path: Option<NonNullPresent>,
    pub max_bytes: Option<u64>,
    pub compact: Option<bool>,
}

/// Distinguishes `false`/`null` from any truthy/non-boolean value for fail-closed sandbox checks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoolOrNonFalse(pub bool);

impl<'de> Deserialize<'de> for BoolOrNonFalse {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de_v> serde::de::Visitor<'de_v> for V {
            type Value = BoolOrNonFalse;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any JSON value")
            }
            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(BoolOrNonFalse(v))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(BoolOrNonFalse(false))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(BoolOrNonFalse(false))
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(BoolOrNonFalse(true))
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(BoolOrNonFalse(true))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(BoolOrNonFalse(true))
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(BoolOrNonFalse(true))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de_v>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(BoolOrNonFalse(true))
            }
            fn visit_map<A: serde::de::MapAccess<'de_v>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(BoolOrNonFalse(true))
            }
        }
        deserializer.deserialize_any(V)
    }
}

/// Marker recording that a forbidden key (like `plugin`) appeared even if `null`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PresentValue;

impl<'de> Deserialize<'de> for PresentValue {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let _ign = serde::de::IgnoredAny::deserialize(deserializer)?;
        Ok(Self)
    }
}

/// Marker recording that a key appeared with a non-null JSON value (e.g. `lua_script`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct NonNullPresent(pub bool);

impl<'de> Deserialize<'de> for NonNullPresent {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Option::<serde::de::IgnoredAny>::deserialize(deserializer).map(|o| Self(o.is_some()))
    }
}

/// Enforce [`SandboxMode`] on probed tool arguments before deserialization/dispatch.
pub(crate) fn check_tool_args_sandbox_probe(
    sandbox: SandboxMode,
    probe: &CallSecurityProbe,
) -> Result<(), AgentError> {
    if !sandbox.is_secure() {
        return Ok(());
    }
    if probe.use_jit.is_some_and(|v| v.0) || probe.jit.is_some_and(|v| v.0) {
        return sandbox.check_jit();
    }
    if probe.use_z3.is_some_and(|v| v.0) || probe.z3.is_some_and(|v| v.0) {
        return sandbox.check_z3();
    }
    if probe.use_bitwuzla.is_some_and(|v| v.0) || probe.bitwuzla.is_some_and(|v| v.0) {
        return sandbox.check_bitwuzla();
    }
    if probe.plugin.is_some() || probe.plugins.is_some() || probe.dynamic_plugin.is_some() {
        sandbox.check_dynamic_plugins()?;
    }
    if probe.tap.is_some_and(|v| v.0) {
        return Err(AgentError::InvalidArgument(format!(
            "{}host TAP interface (`tap`) is forbidden in --secure mode over MCP",
            crate::error::SANDBOX_VIOLATION_PREFIX
        )));
    }
    if probe.slirp.is_some_and(|v| v.0) {
        return Err(AgentError::InvalidArgument(format!(
            "{}host SLIRP network egress (`slirp`) is forbidden in --secure mode over MCP",
            crate::error::SANDBOX_VIOLATION_PREFIX
        )));
    }
    if probe.share_9p.is_some_and(|v| v.0) {
        return Err(AgentError::InvalidArgument(format!(
            "{}host 9p directory share (`share_9p`) is forbidden in --secure mode over MCP",
            crate::error::SANDBOX_VIOLATION_PREFIX
        )));
    }
    if probe.host_fs.is_some_and(|v| v.0)
        || probe.sysroot.is_some_and(|v| v.0)
        || probe.rw_sysroot.is_some_and(|v| v.0)
    {
        return Err(AgentError::InvalidArgument(format!(
            "{}host filesystem sysroot access is forbidden in --secure mode over MCP",
            crate::error::SANDBOX_VIOLATION_PREFIX
        )));
    }
    if probe
        .net_mode
        .as_deref()
        .is_some_and(|m| m.trim().eq_ignore_ascii_case("host"))
    {
        return Err(AgentError::InvalidArgument(format!(
            "{}host networking (`net_mode=host`) is forbidden in --secure mode over MCP",
            crate::error::SANDBOX_VIOLATION_PREFIX
        )));
    }
    if probe.lua_path.is_some_and(|v| v.0) {
        return Err(AgentError::InvalidArgument(format!(
            "{}Lua script file paths (`lua_path`) are forbidden in --secure mode over MCP; pass inline `lua_script` instead",
            crate::error::SANDBOX_VIOLATION_PREFIX
        )));
    }
    #[cfg(feature = "lua-jit")]
    if probe.lua_script.is_some_and(|v| v.0) {
        return Err(AgentError::InvalidArgument(format!(
            "{}Lua JIT (--features lua-jit) is forbidden in --secure mode over MCP; rebuild with non-JIT `--features lua` to run sandboxed Lua in interpreter mode",
            crate::error::SANDBOX_VIOLATION_PREFIX
        )));
    }
    Ok(())
}

/// Enforce [`AnalysisPolicy`] on probed tool arguments before dispatch.
pub(crate) fn check_tool_policy_probe(
    policy: AnalysisPolicy,
    tool_name: &str,
    probe: &CallSecurityProbe,
) -> Result<(), AgentError> {
    match tool_name {
        n if matches!(
            n,
            "decomp" | "decompile" | "export_c" | "export_rs" | "source_overlay"
        ) || crate::ghidra_compat::is_ghidra_compat_decomp_tool(n) =>
        {
            policy.check_decompile(tool_name)?;
        }
        n if crate::ghidra_compat::is_ghidra_compat_disasm_tool(n) => {
            policy.check_disasm(n)?;
        }
        n if crate::ghidra_compat::is_ghidra_compat_ir_tool(n) => {
            policy.check_ir_output(n)?;
        }
        "project" => {
            if probe.action.as_deref() == Some("vcs_diff") {
                if probe.include_decomp.unwrap_or(false) || probe.include_rs.unwrap_or(false) {
                    policy.check_decompile("project.vcs_diff")?;
                }
                if probe.include_ir.unwrap_or(false) {
                    policy.check_ir_output("project.vcs_diff")?;
                }
            }
        }
        "export" => {
            let action = probe.action.as_deref().unwrap_or("c");
            if matches!(action, "c" | "export_c" | "rs" | "export_rs") {
                policy.check_decompile(&format!("export.{action}"))?;
            }
        }
        "source" => {
            let action = probe.action.as_deref().unwrap_or("overlay");
            if matches!(action, "overlay" | "overlay_enrich") {
                policy.check_decompile(&format!("source.{action}"))?;
            }
        }
        "verify" => {
            if probe.action.as_deref() == Some("recomp") {
                policy.check_decompile("verify.recomp")?;
            }
        }
        "disasm" => match probe.action.as_deref() {
            Some("ir") => policy.check_ir_output("disasm.ir")?,
            Some("pcode") => policy.check_ir_output("disasm.pcode")?,
            Some("asm") => {}
            None if probe.insn.is_some() => {}
            None | Some("disasm") => policy.check_disasm("disasm")?,
            Some(other) => {
                return Err(AgentError::InvalidArgument(format!(
                    "unknown disasm action `{other}` (expected disasm|asm|ir|pcode)"
                )));
            }
        },
        _ => {}
    }
    Ok(())
}

/// Polymorphic strongly-typed response for `project` composite actions.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum ProjectToolResponse {
    Info(Box<ProjectInfoWorkspaceResponse>),
    SaveLiftCache(SaveLiftCacheResponse),
    Load(Box<LoadBinaryResponse>),
    ImportTypes(ImportTypesToolResponse),
    Dossier(Box<DossierResponse>),
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    VcsStatus(crate::vcs::VcsStatus),
    #[cfg(not(all(feature = "vcs-jj", not(target_arch = "wasm32"))))]
    VcsStatus(crate::mcp_dossier::DossierVcsDto),
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    VcsConflicts(crate::mcp_dossier::VcsConflictsResponse),
    VcsResolve(VcsResolveResponse),
    VcsExtra(Box<VcsExtraResponse>),
    Targets(ProjectTargetsResponse),
}

/// Typed response for `project(action="import_types")`.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum ImportTypesToolResponse {
    #[cfg(not(target_arch = "wasm32"))]
    Auto {
        auto: bool,
        count: usize,
        archives: Vec<ArchiveImportStats>,
        revision: u64,
        digest: String,
    },
    Single {
        stats: ArchiveImportStats,
        revision: u64,
        digest: String,
    },
}

/// Dispatch `project` composite actions cleanly with strongly-typed [`ProjectArgs`].
pub(crate) fn handle_project(
    workspace: &mut AgentWorkspace,
    args: &ProjectArgs,
    sandbox: SandboxMode,
) -> Result<ProjectToolResponse, AgentError> {
    match args.action {
        ProjectAction::Info => {
            let sess = workspace.active_session();
            let info = sess.project_info_dto()?;
            let (packed_lift_cache, lift_cache_stats) = if sess.is_packed_lift_cache_active()? {
                (Some(true), Some(sess.lift_cache_stats()?))
            } else {
                (None, None)
            };
            Ok(ProjectToolResponse::Info(Box::new(
                ProjectInfoWorkspaceResponse {
                    info,
                    active_target: workspace.active_id().to_string(),
                    targets: workspace.list_sessions(),
                    packed_lift_cache,
                    lift_cache_stats,
                },
            )))
        }
        ProjectAction::SaveLiftCache => {
            let sess = workspace.active_session();
            let saved_shards = sess.save_lift_cache_in_sandbox(sandbox)?;
            Ok(ProjectToolResponse::SaveLiftCache(SaveLiftCacheResponse {
                saved_shards,
                active: sess.is_packed_lift_cache_active()?,
            }))
        }
        ProjectAction::Load => {
            if let Some(tid) = args.target.as_deref().filter(|s| !s.trim().is_empty()) {
                if workspace.get_session(tid).is_none() {
                    let _created = workspace.create_session(tid)?;
                }
                workspace.set_active(tid)?;
            }
            let sess = workspace.active_session();
            let effective_sandbox =
                crate::sandbox::strict_meet_sandbox(sandbox, sess.sandbox_mode()?);
            let load_args = LoadBinaryArgs {
                input: args.input.clone(),
                base: args.base.clone(),
                arch: args.arch.clone(),
                endian: args.endian.clone(),
                sleigh_dir: args.sleigh_dir.clone(),
                cache_dir: args.cache_dir.clone(),
                lift_cache_dir: args.lift_cache_dir.clone(),
                type_archive_dir: args.type_archive_dir.clone(),
                type_archives: args.type_archives.clone(),
                pdb_path: args.pdb_path.clone(),
                auto_types: args.auto_types,
                auto: args.auto,
                apply_to_functions: args.apply_to_functions,
                max_types: args.max_types,
                load_dwarf: args.load_dwarf,
                auto_isa: args.auto_isa,
                budget: args.budget,
            };
            Ok(ProjectToolResponse::Load(Box::new(tool_load_binary(
                &sess,
                &load_args,
                effective_sandbox,
            )?)))
        }
        ProjectAction::ImportTypes => handle_project_import_types_typed(workspace, args, sandbox)
            .map(ProjectToolResponse::ImportTypes),
        ProjectAction::Dossier => Ok(ProjectToolResponse::Dossier(Box::new(
            handle_project_dossier(workspace, args, sandbox)?,
        ))),
        ProjectAction::VcsStatus => Ok(ProjectToolResponse::VcsStatus(handle_project_vcs_status(
            workspace, args, sandbox,
        )?)),
        ProjectAction::VcsConflicts => {
            #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
            {
                Ok(ProjectToolResponse::VcsConflicts(
                    handle_project_vcs_conflicts(workspace, args, sandbox)?,
                ))
            }
            #[cfg(not(all(feature = "vcs-jj", not(target_arch = "wasm32"))))]
            {
                let _res = handle_project_vcs_conflicts(workspace, args, sandbox)?;
                Err(AgentError::Unsupported(
                    "VCS actions require `--features vcs-jj`".to_string(),
                ))
            }
        }
        ProjectAction::VcsResolve => Ok(ProjectToolResponse::VcsResolve(
            handle_project_vcs_resolve(workspace, args, sandbox)?,
        )),
        ProjectAction::VcsLog
        | ProjectAction::VcsCommit
        | ProjectAction::VcsDiff
        | ProjectAction::VcsRecover
        | ProjectAction::VcsMerge
        | ProjectAction::VcsRebase
        | ProjectAction::VcsBookmarks
        | ProjectAction::VcsUndo => Ok(ProjectToolResponse::VcsExtra(Box::new(
            handle_project_vcs_extra(workspace, args, sandbox)?,
        ))),
        ProjectAction::ListTargets => Ok(ProjectToolResponse::Targets(ProjectTargetsResponse {
            created: None,
            removed: None,
            active: workspace.active_id().to_string(),
            targets: workspace.list_sessions(),
            count: Some(workspace.len()),
        })),
        ProjectAction::CreateTarget => {
            let tid = args.target.as_deref().ok_or_else(|| {
                AgentError::InvalidArgument("project.create_target requires `target`".to_string())
            })?;
            let _created = workspace.create_session(tid)?;
            Ok(ProjectToolResponse::Targets(ProjectTargetsResponse {
                created: Some(tid.to_string()),
                removed: None,
                active: workspace.active_id().to_string(),
                targets: workspace.list_sessions(),
                count: None,
            }))
        }
        ProjectAction::SwitchTarget => {
            let tid = args.target.as_deref().ok_or_else(|| {
                AgentError::InvalidArgument("project.switch_target requires `target`".to_string())
            })?;
            workspace.set_active(tid)?;
            Ok(ProjectToolResponse::Targets(ProjectTargetsResponse {
                created: None,
                removed: None,
                active: workspace.active_id().to_string(),
                targets: workspace.list_sessions(),
                count: None,
            }))
        }
        ProjectAction::RemoveTarget => {
            let tid = args.target.as_deref().ok_or_else(|| {
                AgentError::InvalidArgument("project.remove_target requires `target`".to_string())
            })?;
            workspace.remove_session(tid)?;
            Ok(ProjectToolResponse::Targets(ProjectTargetsResponse {
                created: None,
                removed: Some(tid.to_string()),
                active: workspace.active_id().to_string(),
                targets: workspace.list_sessions(),
                count: None,
            }))
        }
    }
}

fn handle_project_import_types_typed(
    workspace: &AgentWorkspace,
    args: &ProjectArgs,
    sandbox: SandboxMode,
) -> Result<ImportTypesToolResponse, AgentError> {
    let sess = workspace.active_session();
    if args.auto.unwrap_or(false) {
        #[cfg(target_arch = "wasm32")]
        {
            let _unused = (sess, sandbox);
            return Err(AgentError::Unsupported(
                "automatic type-archive directory discovery is unsupported on wasm32".to_string(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let dir = args.type_archive_dir.as_deref().map(Path::new);
            if let Some(d) = dir
                && sandbox.is_secure()
            {
                sandbox.check_regular_dir(d)?;
            }
            let stats = sess.auto_load_type_archives(dir)?;
            let rev = sess.revision()?;
            return Ok(ImportTypesToolResponse::Auto {
                auto: true,
                count: stats.len(),
                archives: stats,
                revision: rev.seq,
                digest: rev.digest_hex(),
            });
        }
    }
    // Overrides layer on top of the session defaults so the target data model (e.g. LLP64 for
    // PE x64) is preserved; `.gdt` archives keep `data_model: None`.
    let opts_for =
        |fmt: Option<TypeArchiveFormat>| -> Result<Option<TypeArchiveOptions>, AgentError> {
            if args.apply_to_functions.is_none() && args.max_types.is_none() {
                return Ok(None);
            }
            let mut opts = sess.default_type_archive_options(fmt)?;
            if let Some(apply) = args.apply_to_functions {
                opts.apply_to_functions = apply;
            }
            if let Some(mt) = args.max_types {
                opts.max_types = mt;
            }
            Ok(Some(opts))
        };
    let stats = if let Some(header) = args.header.as_deref() {
        let opts = opts_for(Some(TypeArchiveFormat::CHeader))?;
        sess.import_c_header(header, opts.as_ref())?
    } else if let Some(b64) = args.input.base64.as_deref() {
        let bytes = decode_base64(b64)?;
        let opts = opts_for(detect_type_archive_format(&bytes))?;
        sess.import_type_archive_bytes(&bytes, opts.as_ref())?
    } else if let Some(path) = args.input.path.as_deref() {
        #[cfg(target_arch = "wasm32")]
        {
            let _unused = (path, sandbox, &opts_for);
            return Err(AgentError::Unsupported(
                "filesystem type-archive loading is unsupported on wasm32".to_string(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let bytes = sess.read_type_archive_file_in_sandbox(Path::new(path), sandbox)?;
            let opts = opts_for(detect_type_archive_format(&bytes))?;
            sess.import_type_archive_bytes(&bytes, opts.as_ref())?
        }
    } else {
        return Err(AgentError::InvalidArgument(
            "project.import_types requires one of `header`, `path`, `base64`, or `auto: true`"
                .to_string(),
        ));
    };
    let rev = sess.revision()?;
    Ok(ImportTypesToolResponse::Single {
        stats,
        revision: rev.seq,
        digest: rev.digest_hex(),
    })
}

/// Dispatch `disasm(action="ir"|"pcode")` returning a strongly-typed [`FunctionIrOutput`].
pub(crate) fn handle_disasm_ir(
    workspace: &AgentWorkspace,
    args: &DisasmArgs,
    default_mode: IrOutputMode,
) -> Result<FunctionIrOutput, AgentError> {
    let sess = workspace.active_session();
    let mode = match args.mode.as_deref() {
        Some(m) => IrOutputMode::parse(m).map_err(AgentError::InvalidArgument)?,
        None => default_mode,
    };
    let opts = IrFormatOptions::default();
    if let Some(sel) = args.func.as_ref().and_then(|s| s.non_empty()) {
        sess.format_function_ir(sel, mode, &opts)
    } else if let Some(addr) = args.addr.as_ref().and_then(|a| a.non_empty()) {
        if mode == IrOutputMode::Pcode {
            let count = args.count.unwrap_or(DEFAULT_IR_PCODE_COUNT);
            sess.format_addr_pcode(addr, count, &opts)
        } else {
            sess.format_function_ir(addr, mode, &opts)
        }
    } else {
        Err(AgentError::InvalidArgument(
            "disasm.ir/pcode requires `func` or `addr`".to_string(),
        ))
    }
}

pub(crate) fn handle_agents_loader_plan_typed(
    workspace: &AgentWorkspace,
    args: &AgentsArgs,
    sandbox: SandboxMode,
) -> Result<AutoLoadPlan, AgentError> {
    let sess = workspace.active_session();
    let bytes = args.input.read_bytes_checked(sandbox)?;
    let sleigh_dir = match args.sleigh_dir.as_deref() {
        Some(s) if !s.is_empty() => Some(PathBuf::from(s)),
        _ => sess.lock()?.resolved_sleigh_dir(),
    };
    let archive_dir = match args.type_archive_dir.as_deref() {
        Some(s) if !s.is_empty() => Some(PathBuf::from(s)),
        _ => sess.type_archive_dir()?,
    };
    if sandbox.is_secure() {
        if let Some(ref sd) = sleigh_dir
            && std::fs::symlink_metadata(sd).is_ok()
        {
            sandbox.check_regular_dir(sd)?;
        }
        if let Some(ref ad) = archive_dir
            && std::fs::symlink_metadata(ad).is_ok()
        {
            sandbox.check_regular_dir(ad)?;
        }
    }
    Ok(LoaderAgent::recommend_load_plan(
        &bytes,
        sleigh_dir.as_deref(),
        archive_dir.as_deref(),
    ))
}
