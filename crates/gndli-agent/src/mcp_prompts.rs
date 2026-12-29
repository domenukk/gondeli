// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strongly-typed MCP `#[llm_prompt]` workflows (compiled with `md_tmpl::include_template!`) and
//! `#[llm_resource]` providers (`gondeli://project/{info,revision,f0}`).
//!
//! 100% `wasm32`-clean (depends only on `md-tmpl` and `llm-tool`).

use std::sync::Arc;

use llm_tool::{
    PromptRegistry, ResourceOutput, ResourceRegistry, ToolError, llm_prompt, llm_resource,
};
use md_tmpl::include_template;
use serde::Serialize;

use crate::budget::encode_budgeted_typed;
use crate::mcp_dispatch::McpRuntimeState;
use crate::mcp_dossier::handle_project_dossier;
use crate::mcp_v2::ToolGroup;
use crate::mcp_v2_args::ProjectArgs;
use crate::sanitize::OutputSanitization;
use crate::session::ProjectInfoDto;

include_template!("templates/prompts/binary_triage.tmpl.md");
include_template!("templates/prompts/vuln_audit.tmpl.md");
include_template!("templates/prompts/firmware_bringup.tmpl.md");
include_template!("templates/prompts/dynamic_bug_hunt.tmpl.md");

const DEFAULT_TRIAGE_TOP_FUNCS: usize = 10;
const DEFAULT_TRIAGE_IMPORTS: usize = 20;
const DEFAULT_TRIAGE_STRINGS: usize = 15;
const MAX_VULN_PROMPT_FINDINGS: usize = 25;

/// Typed payload for `gondeli://project/revision`.
#[derive(Clone, Debug, Serialize)]
struct RevisionResourceDto {
    revision: u64,
    digest: String,
}

/// Typed F0 entry inside [`F0ResourceDto`].
#[derive(Clone, Debug, Serialize)]
struct F0StatusDto {
    status: &'static str,
    verified: bool,
    detail: String,
}

/// Typed payload for `gondeli://project/f0`.
#[derive(Clone, Debug, Serialize)]
struct F0ResourceDto {
    revision: u64,
    digest: String,
    f0: Option<F0StatusDto>,
}

fn resource_encode<T: Serialize>(
    state: &McpRuntimeState,
    uri: &str,
    payload: &T,
) -> Result<ResourceOutput, ToolError> {
    let (max_bytes, compact) = match state.resource_override.lock() {
        Ok(guard) => match *guard {
            Some(ov) => (ov.max_bytes, ov.compact),
            None => (state.budget.default_max_bytes, state.compact),
        },
        Err(_poisoned) => (state.budget.default_max_bytes, state.compact),
    };
    let text = encode_budgeted_typed(payload, max_bytes, compact, state.sanitization)
        .map_err(|err| ToolError::new(err.to_string()))?;
    Ok(ResourceOutput::text(uri, Some("application/json"), text))
}

/// Active project metadata, revision, counts, and fidelity summary.
#[llm_resource(
    uri = "gondeli://project/info",
    name = "Project Info",
    mime_type = "application/json",
    provenance = "workspace_local"
)]
pub(crate) fn project_info_resource(
    #[llm_tool(ext)] state: Arc<McpRuntimeState>,
) -> Result<ResourceOutput, ToolError> {
    let ws = state
        .workspace
        .lock()
        .map_err(|_| ToolError::new("workspace lock poisoned"))?;
    let info = ws
        .active_session()
        .project_info_dto()
        .map_err(|err| ToolError::new(err.to_string()))?;
    resource_encode(&state, "gondeli://project/info", &info)
}

/// Current monotonic revision sequence number and BLAKE3 digest.
#[llm_resource(
    uri = "gondeli://project/revision",
    name = "Project Revision",
    mime_type = "application/json",
    provenance = "trusted"
)]
pub(crate) fn project_revision_resource(
    #[llm_tool(ext)] state: Arc<McpRuntimeState>,
) -> Result<ResourceOutput, ToolError> {
    let ws = state
        .workspace
        .lock()
        .map_err(|_| ToolError::new("workspace lock poisoned"))?;
    let rev = ws
        .active_session()
        .revision()
        .map_err(|err| ToolError::new(err.to_string()))?;
    let dto = RevisionResourceDto {
        revision: rev.seq,
        digest: rev.digest_hex(),
    };
    resource_encode(&state, "gondeli://project/revision", &dto)
}

/// Honest F0 function accounting verification summary.
#[llm_resource(
    uri = "gondeli://project/f0",
    name = "F0 Symbol Accounting",
    mime_type = "application/json",
    provenance = "workspace_local"
)]
pub(crate) fn project_f0_resource(
    #[llm_tool(ext)] state: Arc<McpRuntimeState>,
) -> Result<ResourceOutput, ToolError> {
    let ws = state
        .workspace
        .lock()
        .map_err(|_| ToolError::new("workspace lock poisoned"))?;
    let rep = ws
        .active_session()
        .verify_rungs(&["f0".to_string()], None, None, None, false)
        .map_err(|err| ToolError::new(err.to_string()))?;
    let first = rep.outcomes.first().map(|o| {
        let (status, detail) = match &o.status {
            gndli_query::RungStatus::Pass { detail } => ("Pass", detail.clone()),
            gndli_query::RungStatus::Fail { reason, .. } => ("Fail", reason.clone()),
            gndli_query::RungStatus::Inconclusive { reason } => ("Inconclusive", reason.clone()),
        };
        F0StatusDto {
            status,
            verified: o.status.is_verified(),
            detail,
        }
    });
    let dto = F0ResourceDto {
        revision: rep.revision.seq,
        digest: rep.revision.digest_hex(),
        f0: first,
    };
    resource_encode(&state, "gondeli://project/f0", &dto)
}

/// Scalar header fields of the `binary_triage` prompt derived from `project.info`.
struct TriageHeader {
    format: String,
    arch: String,
    endian: String,
    revision: i64,
    functions_count: i64,
    symbols_count: i64,
}

impl TriageHeader {
    fn from_info(info: &ProjectInfoDto) -> Self {
        match info {
            ProjectInfoDto::Loaded(loaded) => Self {
                format: loaded.format.clone(),
                arch: loaded.arch.clone(),
                endian: loaded.endian.clone(),
                revision: i64::try_from(loaded.revision).unwrap_or(i64::MAX),
                functions_count: i64::try_from(loaded.counts.functions).unwrap_or(i64::MAX),
                symbols_count: i64::try_from(loaded.counts.symbols).unwrap_or(i64::MAX),
            },
            ProjectInfoDto::Unloaded { .. } => Self {
                format: "unloaded".to_string(),
                arch: "unknown".to_string(),
                endian: "unknown".to_string(),
                revision: 0,
                functions_count: 0,
                symbols_count: 0,
            },
        }
    }
}

/// Reject a prompt whose backing analysis belongs to a tool group disabled by `--tools`.
fn require_prompt_group(
    state: &McpRuntimeState,
    group: ToolGroup,
    prompt: &str,
) -> Result<(), ToolError> {
    if state
        .tool_groups
        .as_ref()
        .is_none_or(|allowed| allowed.contains(&group))
    {
        return Ok(());
    }
    Err(ToolError::new(format!(
        "prompt `{prompt}` requires the `{}` tool group, which is disabled by --tools",
        group.as_str()
    )))
}

/// Re-apply Gondeli's boundary sanitizer (including [`crate::sanitize::GONDELI_EXTRA_TAGS`]) to
/// a rendered prompt so binary-derived names cannot smuggle delimiter tags past `md-tmpl`.
fn finish_prompt(state: &McpRuntimeState, rendered: &str) -> String {
    match state.sanitization {
        OutputSanitization::Raw => rendered.to_string(),
        OutputSanitization::SanitizeTokens | OutputSanitization::Quarantine => {
            crate::sanitize::sanitize_str(rendered)
        }
    }
}

/// Triage loaded binary dossier, priority functions, imports, and strings via `md-tmpl`.
#[llm_prompt(provenance = "workspace_local")]
pub(crate) fn binary_triage(
    /// Optional focus area (e.g. "firmware bring-up", "input parsers", "memory safety").
    focus: Option<String>,
    #[llm_tool(ext)] state: Arc<McpRuntimeState>,
) -> Result<String, ToolError> {
    require_prompt_group(&state, ToolGroup::Core, "binary_triage")?;
    let ws = state
        .workspace
        .lock()
        .map_err(|_| ToolError::new("workspace lock poisoned"))?;
    let (eff_sandbox, policy) = state
        .live_sandbox_and_policy(&ws)
        .map_err(|err| ToolError::new(err.to_string()))?;
    let allow_decomp = policy.allow_decompile();
    let focus_str = focus.unwrap_or_else(|| "firmware bring-up and memory safety".to_string());
    let target_id = ws.active_id().to_string();
    let dossier_args = ProjectArgs {
        top_n: Some(DEFAULT_TRIAGE_TOP_FUNCS),
        max_imports: Some(DEFAULT_TRIAGE_IMPORTS),
        max_strings: Some(DEFAULT_TRIAGE_STRINGS),
        ..ProjectArgs::default()
    };
    match handle_project_dossier(&ws, &dossier_args, eff_sandbox) {
        Ok(dossier) => {
            let TriageHeader {
                format,
                arch,
                endian,
                revision,
                functions_count,
                symbols_count,
            } = TriageHeader::from_info(&dossier.project.info);
            let top_functions: Vec<binary_triage::ParamsTopFunctionsItem> = dossier
                .top_functions
                .into_iter()
                .map(|f| {
                    binary_triage::ParamsTopFunctionsItem::builder()
                        .name(f.name)
                        .entry(f.entry)
                        .size(i64::try_from(f.size).unwrap_or(i64::MAX))
                        .build()
                })
                .collect();
            let imports: Vec<binary_triage::ParamsImportsItem> = dossier
                .imports
                .into_iter()
                .map(|i| {
                    binary_triage::ParamsImportsItem::builder()
                        .name(i.name)
                        .addr(i.addr)
                        .build()
                })
                .collect();
            let suspicious_strings: Vec<binary_triage::ParamsSuspiciousStringsItem> = dossier
                .suspicious_strings
                .into_iter()
                .map(|s| {
                    binary_triage::ParamsSuspiciousStringsItem::builder()
                        .addr(s.addr)
                        .reason(s.reason)
                        .value(s.value)
                        .build()
                })
                .collect();
            let params = binary_triage::Params::builder()
                .target_id(target_id)
                .format(format)
                .arch(arch)
                .endian(endian)
                .revision(revision)
                .functions_count(functions_count)
                .symbols_count(symbols_count)
                .top_functions(top_functions)
                .imports(imports)
                .suspicious_strings(suspicious_strings)
                .focus(focus_str)
                .allow_decomp(allow_decomp)
                .build();
            params
                .render()
                .map(|text| finish_prompt(&state, &text))
                .map_err(|err| ToolError::new(format!("binary_triage template error: {err}")))
        }
        Err(_err) => {
            let params = binary_triage::Params::builder()
                .target_id(target_id)
                .format("unloaded")
                .arch("unknown")
                .endian("unknown")
                .revision(0)
                .functions_count(0)
                .symbols_count(0)
                .focus(focus_str)
                .allow_decomp(allow_decomp)
                .build();
            params
                .render()
                .map(|text| finish_prompt(&state, &text))
                .map_err(|err| ToolError::new(format!("binary_triage template error: {err}")))
        }
    }
}

/// Audit CWE defects and promote F1 candidates to concrete F3 findings via `md-tmpl`.
#[llm_prompt(provenance = "workspace_local")]
pub(crate) fn vuln_audit(
    /// Optional CWE filter (e.g. "CWE-119", "CWE-787").
    focus_cwe: Option<String>,
    #[llm_tool(ext)] state: Arc<McpRuntimeState>,
) -> Result<String, ToolError> {
    require_prompt_group(&state, ToolGroup::Query, "vuln_audit")?;
    let ws = state
        .workspace
        .lock()
        .map_err(|_| ToolError::new("workspace lock poisoned"))?;
    let (_eff_sandbox, policy) = state
        .live_sandbox_and_policy(&ws)
        .map_err(|err| ToolError::new(err.to_string()))?;
    let allow_decomp = policy.allow_decompile();
    let target_id = ws.active_id().to_string();
    let sess = ws.active_session();
    let cwe_filter = focus_cwe
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let (arch, revision) = match sess.project_info_dto() {
        Ok(ProjectInfoDto::Loaded(loaded)) => (
            loaded.arch,
            i64::try_from(loaded.revision).unwrap_or(i64::MAX),
        ),
        _ => ("unknown".to_string(), 0),
    };
    let all_findings = sess
        .cwe_scan()
        .map_err(|err| ToolError::new(format!("vuln_audit cwe_scan failed: {err}")))?;
    let filtered: Vec<_> = all_findings
        .into_iter()
        .filter(|f| {
            cwe_filter.as_ref().is_none_or(|needle| {
                f.cwe
                    .as_deref()
                    .is_some_and(|c| c.to_ascii_lowercase().contains(needle))
            })
        })
        .collect();
    let total_findings = i64::try_from(filtered.len()).unwrap_or(i64::MAX);
    let items: Vec<vuln_audit::ParamsFindingsItem> = filtered
        .into_iter()
        .take(MAX_VULN_PROMPT_FINDINGS)
        .map(|f| {
            vuln_audit::ParamsFindingsItem::builder()
                .id(f.id)
                .rule_id(f.rule_id)
                .cwe(f.cwe.unwrap_or_default())
                .severity(f.severity.to_string())
                .fidelity(f.fidelity.to_string())
                .site_addr(crate::codec::format_hex_addr(f.site_addr.offset))
                .message(f.message)
                .build()
        })
        .collect();
    let params = vuln_audit::Params::builder()
        .target_id(target_id)
        .arch(arch)
        .revision(revision)
        .total_findings(total_findings)
        .focus_cwe(focus_cwe.unwrap_or_else(|| "all".to_string()))
        .findings(items)
        .allow_decomp(allow_decomp)
        .build();
    params
        .render()
        .map(|text| finish_prompt(&state, &text))
        .map_err(|err| ToolError::new(format!("vuln_audit template error: {err}")))
}

/// Non-decompiling workflow to load, extend ISA/MMIO specs, and boot unknown firmware images.
#[llm_prompt(provenance = "workspace_local")]
pub(crate) fn firmware_bringup(
    /// Optional architecture or board hint (e.g. "aarch64", "cortex-m33", "riscv64").
    arch_hint: Option<String>,
    #[llm_tool(ext)] state: Arc<McpRuntimeState>,
) -> Result<String, ToolError> {
    require_prompt_group(&state, ToolGroup::Core, "firmware_bringup")?;
    let ws = state
        .workspace
        .lock()
        .map_err(|_| ToolError::new("workspace lock poisoned"))?;
    let target_id = ws.active_id().to_string();
    let header = match ws.active_session().project_info_dto() {
        Ok(info) => TriageHeader::from_info(&info),
        Err(_err) => TriageHeader {
            format: "unloaded".to_string(),
            arch: "unknown".to_string(),
            endian: "unknown".to_string(),
            revision: 0,
            functions_count: 0,
            symbols_count: 0,
        },
    };
    let hint = arch_hint
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "auto-detect".to_string());
    let params = firmware_bringup::Params::builder()
        .target_id(target_id)
        .format(header.format)
        .arch(header.arch)
        .endian(header.endian)
        .revision(header.revision)
        .arch_hint(hint)
        .build();
    params
        .render()
        .map(|text| finish_prompt(&state, &text))
        .map_err(|err| ToolError::new(format!("firmware_bringup template error: {err}")))
}

/// Non-decompiling dynamic defect-discovery workflow combining sanitizers, guard rewriting, fuzzing, and diffing.
#[llm_prompt(provenance = "workspace_local")]
pub(crate) fn dynamic_bug_hunt(
    /// Optional defect focus area (e.g. "memory safety", "input parsers", "concurrency").
    focus: Option<String>,
    #[llm_tool(ext)] state: Arc<McpRuntimeState>,
) -> Result<String, ToolError> {
    require_prompt_group(&state, ToolGroup::Dynamic, "dynamic_bug_hunt")?;
    let ws = state
        .workspace
        .lock()
        .map_err(|_| ToolError::new("workspace lock poisoned"))?;
    let target_id = ws.active_id().to_string();
    let header = match ws.active_session().project_info_dto() {
        Ok(info) => TriageHeader::from_info(&info),
        Err(_err) => TriageHeader {
            format: "unloaded".to_string(),
            arch: "unknown".to_string(),
            endian: "unknown".to_string(),
            revision: 0,
            functions_count: 0,
            symbols_count: 0,
        },
    };
    let focus_str = focus
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "memory safety and input parsers".to_string());
    let params = dynamic_bug_hunt::Params::builder()
        .target_id(target_id)
        .format(header.format)
        .arch(header.arch)
        .revision(header.revision)
        .functions_count(header.functions_count)
        .focus(focus_str)
        .build();
    params
        .render()
        .map(|text| finish_prompt(&state, &text))
        .map_err(|err| ToolError::new(format!("dynamic_bug_hunt template error: {err}")))
}

/// Build the Gondeli [`PromptRegistry`] (`binary_triage`, `vuln_audit`, `firmware_bringup`, `dynamic_bug_hunt`).
#[must_use]
pub fn build_prompt_registry(sanitization: OutputSanitization) -> PromptRegistry {
    PromptRegistry::new()
        .with_output_floor(sanitization.to_llm_tool())
        .with_prompt(BinaryTriage)
        .with_prompt(VulnAudit)
        .with_prompt(FirmwareBringup)
        .with_prompt(DynamicBugHunt)
}

/// Build the Gondeli [`ResourceRegistry`] (`gondeli://project/{info,revision,f0}`).
#[must_use]
pub fn build_resource_registry(sanitization: OutputSanitization) -> ResourceRegistry {
    ResourceRegistry::new()
        .with_output_floor(sanitization.to_llm_tool())
        .with_resource(ProjectInfoResource)
        .with_resource(ProjectRevisionResource)
        .with_resource(ProjectF0Resource)
}
