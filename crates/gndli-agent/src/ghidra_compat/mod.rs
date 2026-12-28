//! Opt-in `--profile=ghidra-compat` (`52` strongly-typed compatibility MCP routes).
//!
//! Maps classic reverse-engineering MCP tool names deterministically onto Gondeli's native
//! `v2` / legacy handlers while enforcing the exact same `--tools` group filters,
//! `SandboxMode::Secure`, and monotonic `--no-decompile` policy. Includes Wave-13 `C2` fixes:
//! `rename_data` defaults `kind = "data"`, `set_local_variable_type` maps `new_type` +
//! `variable_name`, and `set_function_prototype` parses C prototype strings.

use llm_tool::{ToolDefinition, ToolEffect, ToolProvenance};
use serde::Serialize;

use crate::budget::ResponseBudget;
use crate::codec::format_hex_addr;
use crate::error::AgentError;
use crate::mcp_mut::{handle_set_comment, handle_set_symbol};
use crate::mcp_tools::{
    DecompileToolResponse, tool_cwe_scan, tool_decompile, tool_disasm, tool_list_functions,
    tool_list_segments, tool_list_strings, tool_list_symbols, tool_read_bytes, tool_run_gndql,
    tool_symbex_reach, tool_verify_rungs,
};
use crate::mcp_tools_args::{
    CweScanArgs, EmuRunArgs, ExportCArgs, ExportRsArgs, ListFunctionsArgs, ListSegmentsArgs,
    ListStringsArgs, ListSymbolsArgs, ReadBytesArgs, RunGndqlArgs, SetCommentArgs, SetSymbolArgs,
    SymbexReachArgs, VerifyRungsArgs,
};
use crate::mcp_tools_exec::{tool_emu_run, tool_export_c, tool_export_rs};
mod args;
mod helpers;

use crate::mcp_types::{FuncSelector, HexAddr, McpToolDefDto, tool_def_from_schema};
use crate::mcp_v2::{ToolGroup, handle_disasm_ir, handle_project};
use crate::mcp_v2_args::{
    DecompArgs, DiffAction, DiffArgs, DisasmArgs, ProjectAction, ProjectArgs,
};
use crate::mcp_v2_ext::{handle_diff_tool, handle_sarif_export};
use crate::sandbox::SandboxMode;
use crate::sanitize::OutputSanitization;
use crate::session::AgentWorkspace;
use crate::session_ir::IrOutputMode;
pub use args::GhidraCompatArgs;
use helpers::{
    handle_ghidra_set_local_var_type, handle_ghidra_set_prototype, handle_list_scopes,
    handle_rename_variable, handle_xrefs,
};

/// Canonical ordered list of the exact `52` `ghidra-compat` MCP tool names.
pub const GHIDRA_COMPAT_TOOL_NAMES: &[&str] = &[
    // Core / program / listing (14)
    "get_program_info",
    "get_current_program",
    "open_program",
    "load_program",
    "list_programs",
    "switch_program",
    "close_program",
    "list_methods",
    "list_functions_by_name",
    "get_function_by_address",
    "search_functions_by_name",
    "list_classes",
    "list_namespaces",
    "list_segments_compat",
    // Symbols / imports / exports / strings / memory (12)
    "list_data_items",
    "list_defined_data",
    "list_defined_strings",
    "search_strings",
    "list_imports",
    "list_exports",
    "get_symbol_at",
    "search_symbols",
    "read_memory",
    "get_bytes",
    "get_xrefs_to",
    "get_xrefs_from",
    // Disassembly / IR / P-Code (6)
    "disassemble_function",
    "disassemble_at",
    "get_pcode",
    "get_pcode_function",
    "get_high_ir",
    "get_raw_ir",
    // Decompilation / export (gated by ToolGroup::Decomp + --no-decompile) (5)
    "decompile_function",
    "decompile_function_by_address",
    "get_decompiled_c",
    "export_decompiled_c",
    "export_decompiled_rs",
    // Mutations (8)
    "rename_function",
    "rename_function_by_address",
    "rename_data",
    "rename_variable",
    "set_decompiler_comment",
    "set_disassembly_comment",
    "set_function_prototype",
    "set_local_variable_type",
    // Analysis / query / verify / dynamic / diff (7)
    "run_query",
    "scan_vulnerabilities",
    "export_sarif",
    "find_path_to_address",
    "verify_project",
    "diff_programs",
    "emulate_function",
];

/// Return `true` when `name` is one of the `52` `ghidra-compat` routes that emits
/// decompiled C/Rust (strictly hidden and rejected under `--no-decompile`).
#[must_use]
pub fn is_ghidra_compat_decomp_tool(name: &str) -> bool {
    matches!(
        name,
        "decompile_function"
            | "decompile_function_by_address"
            | "get_decompiled_c"
            | "export_decompiled_c"
            | "export_decompiled_rs"
    )
}

/// Return `true` when `name` is one of the `52` `ghidra-compat` routes that emits
/// disassembly (hidden and rejected when `AnalysisPolicy::allow_disasm == false`).
#[must_use]
pub fn is_ghidra_compat_disasm_tool(name: &str) -> bool {
    matches!(name, "disassemble_function" | "disassemble_at")
}

/// Return `true` when `name` is one of the `52` `ghidra-compat` routes that emits
/// IR or P-Code (hidden and rejected when `AnalysisPolicy::allow_ir_output == false`).
#[must_use]
pub fn is_ghidra_compat_ir_tool(name: &str) -> bool {
    matches!(
        name,
        "get_pcode" | "get_pcode_function" | "get_high_ir" | "get_raw_ir"
    )
}

/// Map a `ghidra-compat` tool name to its [`ToolGroup`].
#[must_use]
pub fn ghidra_compat_group(name: &str) -> Option<ToolGroup> {
    match name {
        "get_program_info"
        | "get_current_program"
        | "open_program"
        | "load_program"
        | "list_programs"
        | "switch_program"
        | "close_program"
        | "list_methods"
        | "list_functions_by_name"
        | "get_function_by_address"
        | "search_functions_by_name"
        | "list_classes"
        | "list_namespaces"
        | "list_segments_compat"
        | "list_data_items"
        | "list_defined_data"
        | "list_defined_strings"
        | "search_strings"
        | "list_imports"
        | "list_exports"
        | "get_symbol_at"
        | "search_symbols"
        | "read_memory"
        | "get_bytes"
        | "get_xrefs_to"
        | "get_xrefs_from"
        | "rename_function"
        | "rename_function_by_address"
        | "rename_data"
        | "rename_variable"
        | "set_decompiler_comment"
        | "set_disassembly_comment"
        | "set_function_prototype"
        | "set_local_variable_type" => Some(ToolGroup::Core),
        "disassemble_function"
        | "disassemble_at"
        | "get_pcode"
        | "get_pcode_function"
        | "get_high_ir"
        | "get_raw_ir"
        | "export_sarif"
        | "diff_programs" => Some(ToolGroup::Static),
        "decompile_function"
        | "decompile_function_by_address"
        | "get_decompiled_c"
        | "export_decompiled_c"
        | "export_decompiled_rs" => Some(ToolGroup::Decomp),
        "run_query" | "scan_vulnerabilities" | "find_path_to_address" | "verify_project" => {
            Some(ToolGroup::Query)
        }
        "emulate_function" => Some(ToolGroup::Dynamic),
        _ => None,
    }
}

/// Classify [`ToolEffect`] for a `ghidra-compat` route.
#[must_use]
pub fn ghidra_compat_effect(name: &str) -> ToolEffect {
    match name {
        "open_program"
        | "load_program"
        | "switch_program"
        | "rename_function"
        | "rename_function_by_address"
        | "rename_data"
        | "rename_variable"
        | "set_decompiler_comment"
        | "set_disassembly_comment"
        | "set_function_prototype"
        | "set_local_variable_type"
        | "emulate_function" => ToolEffect::Mutating,
        "close_program" => ToolEffect::Destructive,
        _ => ToolEffect::ReadOnly,
    }
}

/// Build the `52` strongly-typed [`ToolDefinition`]s for `--profile=ghidra-compat`.
#[must_use]
pub fn ghidra_compat_llm_definitions() -> Vec<ToolDefinition> {
    GHIDRA_COMPAT_TOOL_NAMES
        .iter()
        .map(|&name| {
            let desc = format!("Ghidra-compatibility MCP route `{name}` delegated to Gondeli.");
            tool_def_from_schema::<GhidraCompatArgs>(
                name,
                &desc,
                ghidra_compat_effect(name),
                ToolProvenance::WorkspaceLocal,
            )
        })
        .collect()
}

/// Build the `52` JSON Schema tool definitions for `--profile=ghidra-compat`.
#[must_use]
// HYGIENE: compat projection over `llm_tool::ToolDefinition::parameter_schema`.
pub fn ghidra_compat_tool_definitions() -> Vec<serde_json::Value> {
    ghidra_compat_llm_definitions()
        .iter()
        .map(|def| McpToolDefDto::from(def).into_value())
        .collect()
}

/// Dispatch one of the `52` `ghidra-compat` routes into a budgeted, compacted, sanitized JSON
/// response string. Returns `None` if `name` is not a compat route.
pub(crate) fn dispatch_ghidra_compat_json(
    workspace: &mut AgentWorkspace,
    name: &str,
    args: &GhidraCompatArgs,
    ctx: crate::mcp_v2::ToolDispatchCtx,
) -> Option<Result<String, AgentError>> {
    let _group = ghidra_compat_group(name)?;
    Some(dispatch_ghidra_compat_inner(
        workspace,
        name,
        args,
        ctx.sandbox,
        ctx.max_bytes,
        ctx.compact,
        ctx.sanitization,
    ))
}

fn enc<T: Serialize>(
    val: Result<T, AgentError>,
    max_bytes: usize,
    compact: bool,
    sanitization: OutputSanitization,
) -> Result<String, AgentError> {
    let v = val?;
    crate::budget::encode_budgeted_typed(&v, max_bytes, compact, sanitization)
}

fn effective_addr(args: &GhidraCompatArgs) -> Option<HexAddr> {
    args.addr.clone().or_else(|| args.address.clone())
}

fn effective_func(args: &GhidraCompatArgs) -> Option<FuncSelector> {
    args.func
        .clone()
        .or_else(|| args.function_name.clone())
        .or_else(|| args.function_address.clone())
}

fn effective_filter(args: &GhidraCompatArgs) -> Option<String> {
    args.filter
        .clone()
        .or_else(|| args.query_filter.clone())
        .or_else(|| args.pattern.clone())
}

fn effective_target(args: &GhidraCompatArgs) -> Option<String> {
    args.target.clone().or_else(|| args.program.clone())
}

fn dispatch_ghidra_compat_inner(
    workspace: &mut AgentWorkspace,
    name: &str,
    args: &GhidraCompatArgs,
    sandbox: SandboxMode,
    budget_cap: usize,
    compact: bool,
    sanitization: crate::sanitize::OutputSanitization,
) -> Result<String, AgentError> {
    let sess = workspace.active_session();
    let max_b = ResponseBudget::new(budget_cap, budget_cap).resolve(args.budget.max_bytes);
    match name {
        "get_program_info" | "get_current_program" => enc(
            handle_project(
                workspace,
                &ProjectArgs {
                    action: ProjectAction::Info,
                    budget: args.budget,
                    ..ProjectArgs::default()
                },
                sandbox,
            ),
            max_b,
            compact,
            sanitization,
        ),
        "open_program" | "load_program" => enc(
            handle_project(
                workspace,
                &ProjectArgs {
                    action: ProjectAction::Load,
                    target: effective_target(args),
                    input: args.input.clone(),
                    base: args.base.clone(),
                    arch: args.arch.clone(),
                    endian: args.endian.clone(),
                    auto_isa: args.auto_isa,
                    budget: args.budget,
                    ..ProjectArgs::default()
                },
                sandbox,
            ),
            max_b,
            compact,
            sanitization,
        ),
        "list_programs" => enc(
            handle_project(
                workspace,
                &ProjectArgs {
                    action: ProjectAction::ListTargets,
                    budget: args.budget,
                    ..ProjectArgs::default()
                },
                sandbox,
            ),
            max_b,
            compact,
            sanitization,
        ),
        "switch_program" => enc(
            handle_project(
                workspace,
                &ProjectArgs {
                    action: ProjectAction::SwitchTarget,
                    target: effective_target(args),
                    budget: args.budget,
                    ..ProjectArgs::default()
                },
                sandbox,
            ),
            max_b,
            compact,
            sanitization,
        ),
        "close_program" => enc(
            handle_project(
                workspace,
                &ProjectArgs {
                    action: ProjectAction::RemoveTarget,
                    target: effective_target(args),
                    budget: args.budget,
                    ..ProjectArgs::default()
                },
                sandbox,
            ),
            max_b,
            compact,
            sanitization,
        ),
        "list_methods"
        | "list_functions_by_name"
        | "search_functions_by_name"
        | "get_function_by_address" => enc(
            tool_list_functions(
                &sess,
                &ListFunctionsArgs {
                    addr: effective_addr(args),
                    filter: effective_filter(args),
                    min_size: args.min_size,
                    cursor: args.cursor.clone(),
                    limit: args.limit,
                    budget: args.budget,
                },
            ),
            max_b,
            compact,
            sanitization,
        ),
        "list_classes" => enc(
            handle_list_scopes(&sess, args, true),
            max_b,
            compact,
            sanitization,
        ),
        "list_namespaces" => enc(
            handle_list_scopes(&sess, args, false),
            max_b,
            compact,
            sanitization,
        ),
        "list_segments_compat" => enc(
            tool_list_segments(
                &sess,
                &ListSegmentsArgs {
                    cursor: args.cursor.clone(),
                    limit: args.limit,
                    budget: args.budget,
                },
            ),
            max_b,
            compact,
            sanitization,
        ),
        "list_data_items" | "list_defined_data" => enc(
            tool_list_symbols(
                &sess,
                &ListSymbolsArgs {
                    addr: effective_addr(args),
                    kind: Some("data".to_string()),
                    filter: effective_filter(args),
                    cursor: args.cursor.clone(),
                    limit: args.limit,
                    budget: args.budget,
                },
            ),
            max_b,
            compact,
            sanitization,
        ),
        "list_defined_strings" | "search_strings" => enc(
            tool_list_strings(
                &sess,
                &ListStringsArgs {
                    min_len: args.min_len,
                    filter: effective_filter(args),
                    cursor: args.cursor.clone(),
                    limit: args.limit,
                    budget: args.budget,
                },
            ),
            max_b,
            compact,
            sanitization,
        ),
        "list_imports" => enc(
            tool_list_symbols(
                &sess,
                &ListSymbolsArgs {
                    addr: effective_addr(args),
                    kind: Some("import".to_string()),
                    filter: effective_filter(args),
                    cursor: args.cursor.clone(),
                    limit: args.limit,
                    budget: args.budget,
                },
            ),
            max_b,
            compact,
            sanitization,
        ),
        "list_exports" => enc(
            tool_list_symbols(
                &sess,
                &ListSymbolsArgs {
                    addr: effective_addr(args),
                    kind: Some("export".to_string()),
                    filter: effective_filter(args),
                    cursor: args.cursor.clone(),
                    limit: args.limit,
                    budget: args.budget,
                },
            ),
            max_b,
            compact,
            sanitization,
        ),
        "get_symbol_at" | "search_symbols" => enc(
            tool_list_symbols(
                &sess,
                &ListSymbolsArgs {
                    addr: effective_addr(args),
                    kind: args.kind.clone(),
                    filter: effective_filter(args),
                    cursor: args.cursor.clone(),
                    limit: args.limit,
                    budget: args.budget,
                },
            ),
            max_b,
            compact,
            sanitization,
        ),
        "read_memory" | "get_bytes" => {
            let addr = effective_addr(args).ok_or_else(|| {
                AgentError::InvalidArgument("missing required `addr`".to_string())
            })?;
            let size_as_usize = match args.size {
                Some(s) => Some(usize::try_from(s).map_err(|_ov| {
                    AgentError::InvalidArgument("`size` exceeds platform usize".to_string())
                })?),
                None => None,
            };
            let len =
                args.len.or(args.length).or(size_as_usize).ok_or_else(|| {
                    AgentError::InvalidArgument("missing required `len`".to_string())
                })?;
            enc(
                tool_read_bytes(
                    &sess,
                    &ReadBytesArgs {
                        addr,
                        len,
                        budget: args.budget,
                    },
                ),
                max_b,
                compact,
                sanitization,
            )
        }
        "get_xrefs_to" => enc(
            handle_xrefs(workspace, args, true),
            max_b,
            compact,
            sanitization,
        ),
        "get_xrefs_from" => enc(
            handle_xrefs(workspace, args, false),
            max_b,
            compact,
            sanitization,
        ),
        "disassemble_function" | "disassemble_at" => enc(
            tool_disasm(
                &sess,
                &DisasmArgs {
                    func: effective_func(args),
                    addr: effective_addr(args),
                    count: args.count,
                    budget: args.budget,
                    ..DisasmArgs::default()
                },
            ),
            max_b,
            compact,
            sanitization,
        ),
        "get_pcode" | "get_pcode_function" => enc(
            handle_disasm_ir(
                workspace,
                &DisasmArgs {
                    func: effective_func(args),
                    addr: effective_addr(args),
                    count: args.count,
                    budget: args.budget,
                    ..DisasmArgs::default()
                },
                IrOutputMode::Pcode,
            ),
            max_b,
            compact,
            sanitization,
        ),
        "get_high_ir" => enc(
            handle_disasm_ir(
                workspace,
                &DisasmArgs {
                    mode: Some("opt".to_string()),
                    func: effective_func(args),
                    addr: effective_addr(args),
                    count: args.count,
                    budget: args.budget,
                    ..DisasmArgs::default()
                },
                IrOutputMode::Opt,
            ),
            max_b,
            compact,
            sanitization,
        ),
        "get_raw_ir" => enc(
            handle_disasm_ir(
                workspace,
                &DisasmArgs {
                    mode: Some("raw".to_string()),
                    func: effective_func(args),
                    addr: effective_addr(args),
                    count: args.count,
                    budget: args.budget,
                    ..DisasmArgs::default()
                },
                IrOutputMode::Raw,
            ),
            max_b,
            compact,
            sanitization,
        ),
        "decompile_function" | "decompile_function_by_address" | "get_decompiled_c" => {
            let func = effective_func(args)
                .or_else(|| args.name.clone().map(FuncSelector))
                .or_else(|| args.address.clone().map(|a| FuncSelector(a.0)));
            let res: Result<DecompileToolResponse, AgentError> = tool_decompile(
                &sess,
                &DecompArgs {
                    func,
                    addr: effective_addr(args),
                    format: args.format.clone(),
                    budget: args.budget,
                    ..DecompArgs::default()
                },
                max_b,
            );
            enc(res, max_b, compact, sanitization)
        }
        "export_decompiled_c" => enc(
            tool_export_c(
                &sess,
                &ExportCArgs {
                    fn_prefix: args.fn_prefix.clone(),
                    include_header: args.include_header,
                    include_source: args.include_source,
                    budget: args.budget,
                },
            ),
            max_b,
            compact,
            sanitization,
        ),
        "export_decompiled_rs" => enc(
            tool_export_rs(
                &sess,
                &ExportRsArgs {
                    fn_prefix: args.fn_prefix.clone(),
                    emit_main_wrapper: args.emit_main_wrapper,
                    include_source: args.include_source,
                    budget: args.budget,
                },
            ),
            max_b,
            compact,
            sanitization,
        ),
        "rename_function" | "rename_function_by_address" => {
            let addr = if let Some(a) = effective_addr(args) {
                a
            } else {
                let sel = args
                    .func
                    .as_ref()
                    .or(args.function_name.as_ref())
                    .or(args.function_address.as_ref())
                    .map(|s| s.as_str())
                    .or(args.old_name.as_deref())
                    .or_else(|| args.new_name.as_ref().and(args.name.as_deref()))
                    .ok_or_else(|| {
                        AgentError::InvalidArgument(
                            "rename_function requires `addr` or `func`/`old_name`".to_string(),
                        )
                    })?;
                let frec = sess.resolve_function(sel)?;
                HexAddr(format_hex_addr(frec.entry.offset))
            };
            let new_name = args
                .new_name
                .clone()
                .or_else(|| args.name.clone())
                .ok_or_else(|| {
                    AgentError::InvalidArgument("missing string field `name`".to_string())
                })?;
            enc(
                handle_set_symbol(
                    &sess,
                    SetSymbolArgs {
                        addr,
                        name: new_name,
                        kind: Some(args.kind.clone().unwrap_or_else(|| "function".to_string())),
                        size: args.size,
                        budget: args.budget,
                    },
                ),
                max_b,
                compact,
                sanitization,
            )
        }
        // C2 fix: `rename_data` defaults `kind = "data"` when omitted.
        "rename_data" => {
            let addr = effective_addr(args).ok_or_else(|| {
                AgentError::InvalidArgument(
                    "rename_data requires `addr` (or `address`)".to_string(),
                )
            })?;
            let new_name = args
                .new_name
                .clone()
                .or_else(|| args.name.clone())
                .ok_or_else(|| {
                    AgentError::InvalidArgument(
                        "rename_data requires `new_name` (or `name`)".to_string(),
                    )
                })?;
            enc(
                handle_set_symbol(
                    &sess,
                    SetSymbolArgs {
                        addr,
                        name: new_name,
                        kind: Some(args.kind.clone().unwrap_or_else(|| "data".to_string())),
                        size: args.size,
                        budget: args.budget,
                    },
                ),
                max_b,
                compact,
                sanitization,
            )
        }
        "rename_variable" => enc(
            handle_rename_variable(&sess, args),
            max_b,
            compact,
            sanitization,
        ),
        "set_decompiler_comment" => {
            let addr = effective_addr(args).ok_or_else(|| {
                AgentError::InvalidArgument("set_decompiler_comment requires `addr`".to_string())
            })?;
            let text = args
                .text
                .clone()
                .or_else(|| args.comment.clone())
                .ok_or_else(|| {
                    AgentError::InvalidArgument("missing string field `text`".to_string())
                })?;
            enc(
                handle_set_comment(
                    &sess,
                    SetCommentArgs {
                        addr,
                        text,
                        key: Some("comment".to_string()),
                        budget: args.budget,
                    },
                ),
                max_b,
                compact,
                sanitization,
            )
        }
        "set_disassembly_comment" => {
            let addr = effective_addr(args).ok_or_else(|| {
                AgentError::InvalidArgument("set_disassembly_comment requires `addr`".to_string())
            })?;
            let text = args
                .text
                .clone()
                .or_else(|| args.comment.clone())
                .ok_or_else(|| {
                    AgentError::InvalidArgument("missing string field `text`".to_string())
                })?;
            enc(
                handle_set_comment(
                    &sess,
                    SetCommentArgs {
                        addr,
                        text,
                        key: Some("comment.disasm".to_string()),
                        budget: args.budget,
                    },
                ),
                max_b,
                compact,
                sanitization,
            )
        }
        // C2 fix: `set_function_prototype` parses Ghidra C-string `prototype` when `ret`/`params` omitted.
        "set_function_prototype" => enc(
            handle_ghidra_set_prototype(&sess, args),
            max_b,
            compact,
            sanitization,
        ),
        // C2 fix: `set_local_variable_type` maps `new_type` + `variable_name` cleanly.
        "set_local_variable_type" => enc(
            handle_ghidra_set_local_var_type(&sess, args),
            max_b,
            compact,
            sanitization,
        ),
        "run_query" => {
            let query = args.query.clone().ok_or_else(|| {
                AgentError::InvalidArgument("missing required `query`".to_string())
            })?;
            enc(
                tool_run_gndql(
                    &sess,
                    &RunGndqlArgs {
                        query,
                        limit: args.limit,
                        max_iterations: None,
                        max_facts: None,
                        budget: args.budget,
                    },
                ),
                max_b,
                compact,
                sanitization,
            )
        }
        "scan_vulnerabilities" => enc(
            tool_cwe_scan(
                &sess,
                &CweScanArgs {
                    promote_f3: args.promote_f3,
                    use_z3: args.use_z3,
                    z3: args.z3,
                    use_bitwuzla: args.use_bitwuzla,
                    bitwuzla: args.bitwuzla,
                    cursor: args.cursor.clone(),
                    limit: args.limit,
                    budget: args.budget,
                    ..CweScanArgs::default()
                },
            ),
            max_b,
            compact,
            sanitization,
        ),
        "export_sarif" => enc(
            handle_sarif_export(
                &sess,
                args.binary_uri.as_deref(),
                args.promote_f3,
                args.use_z3,
                args.z3,
                args.use_bitwuzla,
                args.bitwuzla,
            ),
            max_b,
            compact,
            sanitization,
        ),
        "find_path_to_address" => {
            let func = effective_func(args).ok_or_else(|| {
                AgentError::InvalidArgument("missing required `func`".to_string())
            })?;
            enc(
                tool_symbex_reach(
                    &sess,
                    &SymbexReachArgs {
                        func,
                        target_block: None,
                        addr: effective_addr(args),
                        use_z3: args.use_z3,
                        z3: args.z3,
                        use_bitwuzla: args.use_bitwuzla,
                        bitwuzla: args.bitwuzla,
                        max_paths: None,
                        max_depth: None,
                        timeout_ms: None,
                        budget: args.budget,
                    },
                ),
                max_b,
                compact,
                sanitization,
            )
        }
        "verify_project" => enc(
            tool_verify_rungs(
                &sess,
                &VerifyRungsArgs {
                    rungs: args.rungs.clone(),
                    func: effective_func(args),
                    cand_func: args.cand_func.clone(),
                    cand_spans: None,
                    use_z3: args.use_z3,
                    z3: args.z3,
                    budget: args.budget,
                    ..VerifyRungsArgs::default()
                },
            ),
            max_b,
            compact,
            sanitization,
        ),
        "diff_programs" => enc(
            handle_diff_tool(
                workspace,
                &DiffArgs {
                    action: DiffAction::Diff,
                    mode: args.mode.clone(),
                    target_a: args.target_a.clone(),
                    target_b: args.target_b.clone(),
                    input: args.input.clone(),
                    budget: args.budget,
                    ..DiffArgs::default()
                },
                sandbox,
            ),
            max_b,
            compact,
            sanitization,
        ),
        "emulate_function" => {
            let entry = if let Some(e) = args.entry.clone() {
                Some(e)
            } else if let Some(sel) = effective_func(args)
                .map(|s| s.0)
                .or_else(|| args.name.clone())
                .or_else(|| effective_addr(args).map(|a| a.0))
            {
                let resolved = match sess.resolve_function(&sel) {
                    Ok(frec) => format_hex_addr(frec.entry.offset),
                    Err(_unresolved) => sel,
                };
                Some(HexAddr(resolved))
            } else {
                None
            };
            enc(
                tool_emu_run(
                    &sess,
                    &EmuRunArgs {
                        hex: args.input.hex.clone(),
                        base: args.base.clone(),
                        arch: args.arch.clone(),
                        entry,
                        regs: args.regs.clone(),
                        max_insns: args.max_insns,
                        use_jit: args.use_jit,
                        jit: args.jit,
                        budget: args.budget,
                        ..EmuRunArgs::default()
                    },
                    sandbox,
                ),
                max_b,
                compact,
                sanitization,
            )
        }
        other => Err(AgentError::NotFound {
            kind: "tool",
            id: other.to_string(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn ghidra_compat_has_exact_52_unique_grouped_routes() {
        assert_eq!(GHIDRA_COMPAT_TOOL_NAMES.len(), 52);
        let uniq: BTreeSet<&str> = GHIDRA_COMPAT_TOOL_NAMES.iter().copied().collect();
        assert_eq!(uniq.len(), 52);
        for &name in GHIDRA_COMPAT_TOOL_NAMES {
            assert!(ghidra_compat_group(name).is_some(), "missing group: {name}");
        }
        assert_eq!(ghidra_compat_llm_definitions().len(), 52);
        assert_eq!(ghidra_compat_tool_definitions().len(), 52);
    }

    #[test]
    fn parse_c_prototype_handles_named_unnamed_void_and_variadic() {
        use crate::types_parse::TypeSpec;
        let first =
            helpers::parse_c_prototype_str("int foo(int count, char *buf, ...)").expect("parse");
        assert_eq!(first.ret, TypeSpec::Text("int".to_string()));
        assert_eq!(first.params.len(), 2);
        assert!(first.variadic);

        let second = helpers::parse_c_prototype_str("void bar(void)").expect("parse");
        assert_eq!(second.ret, TypeSpec::Text("void".to_string()));
        assert!(second.params.is_empty());
        assert!(!second.variadic);
    }
}
