// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strongly-typed MCP tool dispatch and `wasm32`-clean [`llm_tool::ToolRegistry`] builder.
//!
//! Connects all 16 `V2Compact` composite tools, 31 `Full` flat tools, and 52 `GhidraCompat`
//! compatibility routes into `llm_tool::ToolRegistry` using typed `Deserialize` + `JsonSchema`
//! arguments, live session sandbox/policy meets (`#1384`), and budgeted `Serialize` DTO outputs.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use gndli_core::{AnalysisPolicy, DecompilePolicy};
use llm_tool::{
    OutputSanitization as LlmOutputSanitization, ToolContext, ToolError, ToolOutput, ToolRegistry,
    TruncationAlignment, TruncationPolicy,
};
use serde::{Deserialize, Serialize};

use crate::budget::{ResponseBudget, encode_budgeted_typed};
use crate::error::AgentError;
use crate::ghidra_compat::{GhidraCompatArgs, dispatch_ghidra_compat_json};
use crate::mcp_mut::{
    handle_batch_mutate, handle_mutate_v2, handle_set_comment, handle_set_prototype,
    handle_set_symbol, handle_set_type,
};
use crate::mcp_patch::{PatchToolArgs, format_patch_deser_error, handle_patch_tool};
use crate::mcp_tools::{
    tool_cwe_scan, tool_decompile, tool_list_functions, tool_list_segments, tool_list_strings,
    tool_list_symbols, tool_load_binary, tool_read_bytes, tool_run_gndql, tool_source_overlay,
    tool_symbex_reach, tool_verify_rungs,
};
use crate::mcp_tools_args::{
    BatchMutateArgs, CweScanArgs, DeobfProbeArgs, EmuRunArgs, EmuSnapshotArgs, ExportCArgs,
    ExportRsArgs, ListFunctionsArgs, ListSegmentsArgs, ListStringsArgs, ListSymbolsArgs,
    LoadBinaryArgs, LoaderAgentAnalyzeArgs, ProjectInfoArgs, ReadBytesArgs, RunGndqlArgs,
    SetCommentArgs, SetPrototypeArgs, SetSymbolArgs, SetTypeArgs, SourceOverlayArgs,
    SpecSynthValidateArgs, SymbexReachArgs, SymbiosisCommitArgs, SysBootArgs, TtdSeekArgs,
    VerifyRungsArgs, WavefrontCompleteArgs, WavefrontNextArgs,
};
use crate::mcp_tools_exec::{
    tool_deobf_probe, tool_emu_run, tool_emu_snapshot, tool_export_c, tool_export_rs,
    tool_loader_agent, tool_spec_synth, tool_symbiosis_commit, tool_sys_boot, tool_ttd_seek,
    tool_wavefront_complete, tool_wavefront_next,
};
use crate::mcp_types::McpToolErrorDto;
use crate::mcp_v2::{
    CallSecurityProbe, McpProfile, ToolDispatchCtx, ToolGroup, check_tool_args_sandbox_probe,
    check_tool_policy_probe, filtered_llm_tool_definitions, handle_project, tool_group_for_name,
};
use crate::mcp_v2_args::{
    AgentsArgs, DecompArgs, DiffArgs, DisasmArgs, EmuArgs, ExportArgs, FuzzArgs, InspectArgs,
    MutateArgs, ProjectArgs, QueryArgs, SourceArgs, SysArgs, VerifyArgs,
};
use crate::mcp_v2_ext::{handle_diff_tool, handle_fuzz_tool, handle_source_tool};
use crate::mcp_world::{WorldArgs, handle_world_tool};
use crate::sandbox::{SandboxMode, strict_meet_policy, strict_meet_sandbox};
use crate::sanitize::OutputSanitization;
use crate::session::AgentWorkspace;

mod v2;

use v2::{
    dispatch_agents_v2, dispatch_disasm_v2, dispatch_emu_v2, dispatch_export_v2,
    dispatch_inspect_v2, dispatch_query_v2, dispatch_sys_v2, dispatch_verify_v2,
};

/// Shared mutable runtime state injected into [`llm_tool::ToolContext`] via `set_ext`.
#[derive(Debug)]
pub struct McpRuntimeState {
    /// Active multi-target workspace protected by a mutex for async handlers.
    pub workspace: Arc<Mutex<AgentWorkspace>>,
    /// Configured response byte budget.
    pub budget: ResponseBudget,
    /// Active advertised MCP profile.
    pub profile: McpProfile,
    /// Optional `--tools` group allowlist.
    pub tool_groups: Option<BTreeSet<ToolGroup>>,
    /// Configured server-level sandbox mode (met with active session's mode on every call).
    pub sandbox: SandboxMode,
    /// Configured server-level analysis policy (met with active session's policy on every call).
    pub analysis_policy: AnalysisPolicy,
    /// Configured boundary sanitization policy.
    pub sanitization: OutputSanitization,
    /// Default lossless `Deflate-D` compaction setting.
    pub compact: bool,
    /// Per-request override for `resources/read` `max_bytes` & `compact` (cleared on guard drop).
    pub resource_override: Mutex<Option<ResourceBudgetOverride>>,
}

/// Optional per-request budget override forwarded to `#[llm_resource]` handlers.
#[derive(Clone, Copy, Debug)]
pub struct ResourceBudgetOverride {
    /// Maximum serialized bytes for the resource payload (accounting for JSON-RPC envelope).
    pub max_bytes: usize,
    /// Compaction override.
    pub compact: bool,
}

impl McpRuntimeState {
    /// Compute the effective [`SandboxMode`] and [`AnalysisPolicy`] by taking the strict meet
    /// with the active [`crate::ProjectSession`] on every call (`#1384` P1 fix).
    pub(crate) fn live_sandbox_and_policy(
        &self,
        ws: &AgentWorkspace,
    ) -> Result<(SandboxMode, AnalysisPolicy), AgentError> {
        let active = ws.active_session();
        let eff_sandbox = strict_meet_sandbox(
            strict_meet_sandbox(self.sandbox, ws.sandbox_mode()),
            active.sandbox_mode()?,
        );
        let mut eff_policy = strict_meet_policy(
            strict_meet_policy(self.analysis_policy, ws.analysis_policy()),
            active.analysis_policy()?,
        );
        if self
            .tool_groups
            .as_ref()
            .is_some_and(|allowed| !allowed.contains(&ToolGroup::Decomp))
        {
            eff_policy = eff_policy.with_decompile(DecompilePolicy::Forbidden);
        }
        Ok((eff_sandbox, eff_policy))
    }
}

/// Build a [`ToolRegistry`] populated with all advertised tools for `(profile, tool_groups, policy)`
/// wired directly to [`McpRuntimeState`] via [`ToolContext::get_ext`].
///
/// Works identically on native targets and `wasm32-unknown-unknown`.
#[must_use]
pub fn build_tool_registry(
    profile: McpProfile,
    tool_groups: Option<&BTreeSet<ToolGroup>>,
    policy: AnalysisPolicy,
    sanitization: OutputSanitization,
    budget: ResponseBudget,
) -> ToolRegistry {
    let defs = filtered_llm_tool_definitions(profile, tool_groups, policy);
    let mut reg = ToolRegistry::new()
        .with_output_floor(sanitization.to_llm_tool())
        .with_truncation_policy(
            TruncationPolicy::new(budget.hard_max_bytes)
                .with_alignment(TruncationAlignment::LineBoundary),
        );
    for def in defs {
        let tool_name = def.name.clone();
        // When `sanitization == Raw`, explicitly opt the tool out of `llm_tool`'s default
        // `SanitizeTokens` so internal FFI/CLI raw callers receive unmodified output.
        let effective_def = if sanitization == OutputSanitization::Raw {
            def.with_output_sanitization(LlmOutputSanitization::None)
        } else {
            def
        };
        // HYGIENE: `llm_tool::ToolRegistry::register_dynamic` requires a `serde_json::Value` signature.
        reg.register_dynamic(effective_def, move |args_val, ctx| {
            let name = tool_name.clone();
            Box::pin(async move {
                let raw_json = match serde_json::to_string(&args_val) {
                    Ok(s) => s,
                    Err(e) => return Err(ToolError::new(format!("invalid tool arguments: {e}"))),
                };
                execute_registered_tool_str(&name, &raw_json, ctx)
            })
        });
    }
    reg
}

/// Execute a named MCP tool from raw JSON arguments using the shared [`McpRuntimeState`] stored
/// inside `ctx`.
pub(crate) fn execute_registered_tool_str(
    tool_name: &str,
    raw_json: &str,
    ctx: &ToolContext,
) -> Result<ToolOutput, ToolError> {
    let state = ctx
        .get_ext::<Arc<McpRuntimeState>>()
        .ok_or_else(|| ToolError::new("MCP runtime state missing from ToolContext"))?;
    let mut ws = state
        .workspace
        .lock()
        .map_err(|_| ToolError::new("MCP workspace lock poisoned"))?;
    match dispatch_tool_call_inner(&state, &mut ws, tool_name, raw_json, None) {
        Ok(json_text) => Ok(ToolOutput::new(json_text)),
        Err(err_text) => Err(ToolError::new(err_text)),
    }
}

/// Core synchronous dispatch shared by both `llm_tool::ToolRegistry` handlers and
/// `McpServer::handle_request_str` (including cross-profile legacy aliases and JSON-RPC
/// envelope-aware `max_bytes` fitting).
///
/// Returns `Ok(json_payload)` on tool success or `Err(json_error_payload)` on structured tool
/// error (formatted as [`McpToolErrorDto`] with `code`, `error`, `isError`, and profile `hint`).
pub(crate) fn dispatch_tool_call_inner(
    state: &McpRuntimeState,
    ws: &mut AgentWorkspace,
    tool_name: &str,
    raw_json: &str,
    budget_override: Option<usize>,
) -> Result<String, String> {
    let probe: CallSecurityProbe = match serde_json::from_str(raw_json) {
        Ok(p) => p,
        Err(err) => {
            let ae = AgentError::InvalidArgument(format!("invalid tool arguments: {err}"));
            return Err(encode_tool_error_dto(
                state,
                &ae,
                state.budget.default_max_bytes,
                state.compact,
            ));
        }
    };

    let requested_max = probe
        .max_bytes
        .map(|v| usize::try_from(v).unwrap_or(usize::MAX));
    let max_bytes = budget_override.unwrap_or_else(|| state.budget.resolve(requested_max));
    let compact = probe.compact.unwrap_or(state.compact);

    let (eff_sandbox, eff_policy) = match state.live_sandbox_and_policy(ws) {
        Ok(pair) => pair,
        Err(err) => return Err(encode_tool_error_dto(state, &err, max_bytes, compact)),
    };

    if let Some(ref allowed) = state.tool_groups {
        let enabled = tool_group_for_name(tool_name).is_some_and(|g| allowed.contains(&g));
        if !enabled {
            let err = AgentError::Core(gndli_core::ProgramError::PolicyDenied(format!(
                "tool `{tool_name}` is not enabled by --tools"
            )));
            return Err(encode_tool_error_dto(state, &err, max_bytes, compact));
        }
    }

    if let Err(err) = check_tool_args_sandbox_probe(eff_sandbox, &probe)
        .and_then(|()| check_tool_policy_probe(eff_policy, tool_name, &probe))
    {
        return Err(encode_tool_error_dto(state, &err, max_bytes, compact));
    }

    let dispatch_ctx = ToolDispatchCtx {
        profile: state.profile,
        sandbox: eff_sandbox,
        max_bytes,
        compact,
        sanitization: state.sanitization,
    };

    match dispatch_named_tool_typed(ws, tool_name, raw_json, dispatch_ctx) {
        Ok(text) => Ok(text),
        Err(err) => Err(encode_tool_error_dto(state, &err, max_bytes, compact)),
    }
}

fn encode_tool_error_dto(
    state: &McpRuntimeState,
    err: &AgentError,
    max_bytes: usize,
    compact: bool,
) -> String {
    let dto = McpToolErrorDto::from_agent_error(err, state.profile);
    encode_budgeted_typed(&dto, max_bytes, compact, state.sanitization).unwrap_or_else(|_| {
        "{\"error\":\"internal error\",\"code\":\"internal\",\"isError\":true}".to_string()
    })
}

pub(super) fn parse_args<T: for<'de> Deserialize<'de>>(raw_json: &str) -> Result<T, AgentError> {
    serde_json::from_str(raw_json)
        .map_err(|err| AgentError::InvalidArgument(format!("invalid tool arguments: {err}")))
}

pub(super) fn enc<T: Serialize>(
    res: Result<T, AgentError>,
    ctx: ToolDispatchCtx,
) -> Result<String, AgentError> {
    let val = res?;
    encode_budgeted_typed(&val, ctx.max_bytes, ctx.compact, ctx.sanitization)
}

/// Dispatch any known Gondeli MCP tool (16 `V2Compact`, 31 `Full`, or 52 `GhidraCompat`) from
/// raw JSON arguments string using strongly-typed deserialization and serialization.
pub(crate) fn dispatch_named_tool_typed(
    ws: &mut AgentWorkspace,
    tool_name: &str,
    raw_json: &str,
    ctx: ToolDispatchCtx,
) -> Result<String, AgentError> {
    // 1. 16 V2Compact composite tools
    match tool_name {
        "project" => {
            let args: ProjectArgs = parse_args(raw_json)?;
            return enc(handle_project(ws, &args, ctx.sandbox), ctx);
        }
        "inspect" => {
            let args: InspectArgs = parse_args(raw_json)?;
            return dispatch_inspect_v2(ws, args, ctx);
        }
        "disasm" => {
            let args: DisasmArgs = parse_args(raw_json)?;
            return dispatch_disasm_v2(ws, args, ctx);
        }
        "decomp" | "decompile" => {
            let args: DecompArgs = parse_args(raw_json)?;
            let sess = ws.active_session();
            return enc(tool_decompile(&sess, &args, ctx.max_bytes), ctx);
        }
        "mutate" => {
            let args: MutateArgs = parse_args(raw_json)?;
            let sess = ws.active_session();
            return enc(handle_mutate_v2(&sess, args), ctx);
        }
        "query" => {
            let args: QueryArgs = parse_args(raw_json)?;
            return dispatch_query_v2(ws, args, ctx);
        }
        "verify" => {
            let args: VerifyArgs = parse_args(raw_json)?;
            return dispatch_verify_v2(ws, args, ctx);
        }
        "emu" => {
            let args: EmuArgs = parse_args(raw_json)?;
            return dispatch_emu_v2(ws, args, ctx);
        }
        "sys" => {
            let args: SysArgs = parse_args(raw_json)?;
            return dispatch_sys_v2(ws, args, ctx);
        }
        "world" => {
            let args: WorldArgs = parse_args(raw_json)?;
            return enc(handle_world_tool(ws, &args, ctx.sandbox), ctx);
        }
        "patch" => {
            let args: PatchToolArgs =
                serde_json::from_str(raw_json).map_err(|err| format_patch_deser_error(&err))?;
            return enc(handle_patch_tool(ws, &args, ctx.sandbox), ctx);
        }
        "diff" => {
            let args: DiffArgs = parse_args(raw_json)?;
            return enc(handle_diff_tool(ws, &args, ctx.sandbox), ctx);
        }
        "source" => {
            let args: SourceArgs = parse_args(raw_json)?;
            return enc(handle_source_tool(ws, &args, ctx.sandbox), ctx);
        }
        "agents" => {
            let args: AgentsArgs = parse_args(raw_json)?;
            return dispatch_agents_v2(ws, args, raw_json, ctx);
        }
        "export" => {
            let args: ExportArgs = parse_args(raw_json)?;
            return dispatch_export_v2(ws, args, ctx);
        }
        "fuzz" => {
            let args: FuzzArgs = parse_args(raw_json)?;
            return enc(handle_fuzz_tool(ws, &args), ctx);
        }
        _ => {}
    }

    // 2. 52 GhidraCompat routes (when GhidraCompat profile is active)
    if ctx.profile == McpProfile::GhidraCompat {
        let gargs: GhidraCompatArgs = parse_args(raw_json)?;
        if let Some(res) = dispatch_ghidra_compat_json(ws, tool_name, &gargs, ctx) {
            return res;
        }
    }

    // 3. 31 Full flat legacy tools
    let sess = ws.active_session();
    match tool_name {
        "load_binary" => {
            let args: LoadBinaryArgs = parse_args(raw_json)?;
            enc(tool_load_binary(&sess, &args, ctx.sandbox), ctx)
        }
        "project_info" => {
            let _args: ProjectInfoArgs = parse_args(raw_json)?;
            enc(sess.project_info_dto(), ctx)
        }
        "list_functions" => {
            let args: ListFunctionsArgs = parse_args(raw_json)?;
            enc(tool_list_functions(&sess, &args), ctx)
        }
        "list_symbols" => {
            let args: ListSymbolsArgs = parse_args(raw_json)?;
            enc(tool_list_symbols(&sess, &args), ctx)
        }
        "list_strings" => {
            let args: ListStringsArgs = parse_args(raw_json)?;
            enc(tool_list_strings(&sess, &args), ctx)
        }
        "list_segments" => {
            let args: ListSegmentsArgs = parse_args(raw_json)?;
            enc(tool_list_segments(&sess, &args), ctx)
        }
        "read_bytes" => {
            let args: ReadBytesArgs = parse_args(raw_json)?;
            enc(tool_read_bytes(&sess, &args), ctx)
        }
        "source_overlay" => {
            let args: SourceOverlayArgs = parse_args(raw_json)?;
            enc(tool_source_overlay(&sess, &args), ctx)
        }
        "set_symbol" => {
            let args: SetSymbolArgs = parse_args(raw_json)?;
            enc(handle_set_symbol(&sess, args), ctx)
        }
        "set_comment" => {
            let args: SetCommentArgs = parse_args(raw_json)?;
            enc(handle_set_comment(&sess, args), ctx)
        }
        "set_type" => {
            let args: SetTypeArgs = parse_args(raw_json)?;
            enc(handle_set_type(&sess, args), ctx)
        }
        "set_prototype" => {
            let args: SetPrototypeArgs = parse_args(raw_json)?;
            enc(handle_set_prototype(&sess, args), ctx)
        }
        "batch_mutate" => {
            let args: BatchMutateArgs = parse_args(raw_json)?;
            enc(handle_batch_mutate(&sess, args), ctx)
        }
        "run_gndql" => {
            let args: RunGndqlArgs = parse_args(raw_json)?;
            enc(tool_run_gndql(&sess, &args), ctx)
        }
        "cwe_scan" => {
            let args: CweScanArgs = parse_args(raw_json)?;
            enc(tool_cwe_scan(&sess, &args), ctx)
        }
        "symbex_reach" => {
            let args: SymbexReachArgs = parse_args(raw_json)?;
            enc(tool_symbex_reach(&sess, &args), ctx)
        }
        "verify_rungs" => {
            let args: VerifyRungsArgs = parse_args(raw_json)?;
            enc(tool_verify_rungs(&sess, &args), ctx)
        }
        "emu_run" => {
            let args: EmuRunArgs = parse_args(raw_json)?;
            enc(tool_emu_run(&sess, &args, ctx.sandbox), ctx)
        }
        "emu_snapshot" => {
            let args: EmuSnapshotArgs = parse_args(raw_json)?;
            enc(tool_emu_snapshot(&sess, &args), ctx)
        }
        "ttd_seek" => {
            let args: TtdSeekArgs = parse_args(raw_json)?;
            enc(tool_ttd_seek(&sess, &args), ctx)
        }
        "symbiosis_commit" => {
            let args: SymbiosisCommitArgs = parse_args(raw_json)?;
            enc(tool_symbiosis_commit(&sess, &args), ctx)
        }
        "sys_boot" => {
            let args: SysBootArgs = parse_args(raw_json)?;
            enc(tool_sys_boot(&sess, &args, ctx.sandbox), ctx)
        }
        "export_c" => {
            let args: ExportCArgs = parse_args(raw_json)?;
            enc(tool_export_c(&sess, &args), ctx)
        }
        "export_rs" => {
            let args: ExportRsArgs = parse_args(raw_json)?;
            enc(tool_export_rs(&sess, &args), ctx)
        }
        "wavefront_next" => {
            let args: WavefrontNextArgs = parse_args(raw_json)?;
            enc(tool_wavefront_next(&sess, &args), ctx)
        }
        "wavefront_complete" => {
            let args: WavefrontCompleteArgs = parse_args(raw_json)?;
            enc(tool_wavefront_complete(&sess, &args), ctx)
        }
        "loader_agent_analyze" => {
            let args: LoaderAgentAnalyzeArgs = parse_args(raw_json)?;
            enc(tool_loader_agent(&args, ctx.sandbox), ctx)
        }
        "spec_synth_validate" => {
            let args: SpecSynthValidateArgs = parse_args(raw_json)?;
            enc(tool_spec_synth(&args), ctx)
        }
        "deobf_probe" => {
            let args: DeobfProbeArgs = parse_args(raw_json)?;
            enc(tool_deobf_probe(&sess, &args), ctx)
        }
        other => Err(AgentError::NotFound {
            kind: "tool",
            id: other.to_string(),
        }),
    }
}
