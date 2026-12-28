// SPDX-License-Identifier: MIT OR Apache-2.0
//! Auto-derived `llm_tool::ToolDefinition` catalogs for `V2Compact`, `Full`, and `GhidraCompat`.

use std::collections::BTreeSet;

use gndli_core::AnalysisPolicy;
use llm_tool::{ToolDefinition, ToolEffect, ToolProvenance};

use super::{McpProfile, ToolGroup, tool_group_for_name};
use crate::mcp_patch::PatchToolArgs;
use crate::mcp_tools_args::{
    BatchMutateArgs, CweScanArgs, DeobfProbeArgs, EmuRunArgs, EmuSnapshotArgs, ExportCArgs,
    ExportRsArgs, ListFunctionsArgs, ListSegmentsArgs, ListStringsArgs, ListSymbolsArgs,
    LoadBinaryArgs, LoaderAgentAnalyzeArgs, ProjectInfoArgs, ReadBytesArgs, RunGndqlArgs,
    SetCommentArgs, SetPrototypeArgs, SetSymbolArgs, SetTypeArgs, SourceOverlayArgs,
    SpecSynthValidateArgs, SymbexReachArgs, SymbiosisCommitArgs, SysBootArgs, TtdSeekArgs,
    VerifyRungsArgs, WavefrontCompleteArgs, WavefrontNextArgs,
};
use crate::mcp_types::{McpToolDefDto, tool_def_from_schema};
use crate::mcp_v2_args::{
    AgentsArgs, DecompArgs, DiffArgs, DisasmArgs, DisasmAsmOnlyAction, DisasmNoDisasmAction,
    DisasmNoIrAction, DisasmPolicySchema, EmuArgs, ExportArgs, ExportNoDecompSchema, FuzzArgs,
    InspectArgs, MutateArgs, ProjectArgs, QueryArgs, SourceArgs, SourceNoDecompSchema, SysArgs,
    VerifyArgs, VerifyNoDecompSchema,
};
use crate::mcp_world::WorldArgs;

/// Build the auto-derived [`ToolDefinition`] list for the 16 `V2Compact` tools under `policy`.
#[must_use]
pub fn v2_llm_tool_definitions(policy: AnalysisPolicy, allow_decomp: bool) -> Vec<ToolDefinition> {
    let allow_disasm = policy.allow_disasm;
    let allow_ir = policy.allow_ir_output;
    let disasm_def = if !allow_disasm && !allow_ir {
        tool_def_from_schema::<DisasmPolicySchema<DisasmAsmOnlyAction>>(
            "disasm",
            "Assemble a single instruction (action=asm).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        )
    } else if !allow_ir {
        tool_def_from_schema::<DisasmPolicySchema<DisasmNoIrAction>>(
            "disasm",
            "Disassemble a function or address range, or assemble an instruction (action=asm).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        )
    } else if !allow_disasm {
        tool_def_from_schema::<DisasmPolicySchema<DisasmNoDisasmAction>>(
            "disasm",
            "Emit raw/opt Mid-IR or flat P-Code (action=ir|pcode), or assemble an instruction (action=asm).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        )
    } else {
        tool_def_from_schema::<DisasmArgs>(
            "disasm",
            "Disassemble a function or address range, emit raw/opt Mid-IR or flat P-Code (action=ir|pcode), or assemble a single instruction (action=asm).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        )
    };
    let verify_def = if allow_decomp {
        tool_def_from_schema::<VerifyArgs>(
            "verify",
            "Run F0 symbol accounting and F1/F2/F5 equivalence verification rungs (action=rungs), or sandboxed L0/L1/L2 recompilation verification (action=recomp).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        )
    } else {
        tool_def_from_schema::<VerifyNoDecompSchema>(
            "verify",
            "Run F0 symbol accounting and F1/F2/F5 equivalence verification rungs (action=rungs).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        )
    };
    let source_def = if allow_decomp {
        tool_def_from_schema::<SourceArgs>(
            "source",
            "Inspect bidirectional decompiled source overlays or reversible external SourceMount mappings/audits.",
            ToolEffect::Mutating,
            ToolProvenance::WorkspaceLocal,
        )
    } else {
        tool_def_from_schema::<SourceNoDecompSchema>(
            "source",
            "Inspect or manage reversible external SourceMount mappings, audits, and selector resolution.",
            ToolEffect::Mutating,
            ToolProvenance::WorkspaceLocal,
        )
    };
    let export_def = if allow_decomp {
        tool_def_from_schema::<ExportArgs>(
            "export",
            "Return read-only ISO C11, Rust Edition 2024, or SARIF 2.1.0 previews (never writes files).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        )
    } else {
        tool_def_from_schema::<ExportNoDecompSchema>(
            "export",
            "Return read-only OASIS SARIF 2.1.0 previews (never writes files).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        )
    };

    let mut defs = Vec::with_capacity(16);
    defs.push(tool_def_from_schema::<ProjectArgs>(
        "project",
        "Manage multi-binary workspace targets, first-turn dossier summary, type-archive imports, VCS operations, and project lifecycle.",
        ToolEffect::Mutating,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(tool_def_from_schema::<InspectArgs>(
        "inspect",
        "Read-only inspection of functions, symbols, strings, segments, or raw memory bytes.",
        ToolEffect::ReadOnly,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(disasm_def);
    if allow_decomp {
        defs.push(tool_def_from_schema::<DecompArgs>(
            "decomp",
            "Decompile a single function (func/addr) or a budgeted batch (funcs/addrs) to ISO C11 or Rust with metrics, optional source map, and optional slicing.",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ));
    }
    defs.push(tool_def_from_schema::<MutateArgs>(
        "mutate",
        "Transactionally apply symbol, comment, type, prototype, patch, indirect-edge, function, or atomic batch mutations.",
        ToolEffect::Mutating,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(tool_def_from_schema::<QueryArgs>(
        "query",
        "Run GNDQL queries, CWE security scans, SARIF 2.1.0 reports, API-hash lookup, bounded/snapshot-seeded symbex, taint-concolic, or fleet queries.",
        ToolEffect::ReadOnly,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(verify_def);
    defs.push(tool_def_from_schema::<EmuArgs>(
        "emu",
        "Run user-mode emulation, manage CoW snapshots, seek TTD, inspect DrCov blocks, or commit trace symbiosis.",
        ToolEffect::Mutating,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(tool_def_from_schema::<SysArgs>(
        "sys",
        "Boot a clean-room full-system board preset (or run multiple machines in WorldRuntime via action=world_run) and return UART output and fidelity report.",
        ToolEffect::Mutating,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(tool_def_from_schema::<WorldArgs>(
        "world",
        "Load, orchestrate, pause/resume, step, fault-inject, snapshot/restore, and access serial I/O on a deterministic multi-machine WorldRuntime.",
        ToolEffect::Mutating,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(tool_def_from_schema::<PatchToolArgs>(
        "patch",
        "Read-only assembly (decode-verified when ISA is loaded), code-cave discovery, detour/NOP emission, and in-memory patch/BPS/IPS/section-inject preview (never writes host files).",
        ToolEffect::ReadOnly,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(tool_def_from_schema::<DiffArgs>(
        "diff",
        "Deterministically diff two workspace targets (fast or BSim cascade + struct drift) or migrate annotations (action=migrate).",
        ToolEffect::Mutating,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(source_def);
    defs.push(tool_def_from_schema::<AgentsArgs>(
        "agents",
        "Invoke autonomous helper workflows (wavefront, loader_analyze, spec_synth, deobf_probe, fixup steward barrier, rehost).",
        ToolEffect::Mutating,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(export_def);
    defs.push(tool_def_from_schema::<FuzzArgs>(
        "fuzz",
        "Run a bounded deterministic coverage-guided fuzzing campaign on the active binary.",
        ToolEffect::Mutating,
        ToolProvenance::WorkspaceLocal,
    ));
    defs
}

/// Build the auto-derived [`ToolDefinition`] list for all 31 `McpProfile::Full` flat tools.
#[must_use]
pub fn full_llm_tool_definitions() -> Vec<ToolDefinition> {
    vec![
        tool_def_from_schema::<LoadBinaryArgs>(
            "load_binary",
            "Load an ELF/PE/Mach-O/Raw binary from path, hex, or base64 into the active session.",
            ToolEffect::Mutating,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<ProjectInfoArgs>(
            "project_info",
            "Return active project revision, architecture, format, counts, and fidelity summary.",
            ToolEffect::ReadOnly,
            ToolProvenance::Trusted,
        ),
        tool_def_from_schema::<ListFunctionsArgs>(
            "list_functions",
            "List functions in deterministic order with optional substring/min_size filters.",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<ListSymbolsArgs>(
            "list_symbols",
            "List symbols with optional kind and substring filters.",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<ListStringsArgs>(
            "list_strings",
            "Scan readable segments for printable ASCII strings (paginated).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<ListSegmentsArgs>(
            "list_segments",
            "List all memory segments in deterministic (space, start) order.",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<ReadBytesArgs>(
            "read_bytes",
            "Read up to 4096 bytes from the loaded image, returning hex and ASCII preview.",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<DisasmArgs>(
            "disasm",
            "Disassemble a function (by name or hex address) or linear sequence of instructions.",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<DecompArgs>(
            "decompile",
            "Decompile a single function (func/addr) or a budgeted batch (funcs/addrs) to ISO C11 or Rust with compact metrics, optional source map, and optional block-aligned slicing.",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<SourceOverlayArgs>(
            "source_overlay",
            "Build bidirectional line <-> address source overlay merging annotations, findings, and TTD hits.",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<SetSymbolArgs>(
            "set_symbol",
            "Transactionally create or rename a symbol (tagged ProvenanceKind::Agent).",
            ToolEffect::Mutating,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<SetCommentArgs>(
            "set_comment",
            "Transactionally attach or replace an annotation/comment at an address.",
            ToolEffect::Mutating,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<SetTypeArgs>(
            "set_type",
            "Transactionally define or attach a type (rejects synthetic void* dereferences).",
            ToolEffect::Mutating,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<SetPrototypeArgs>(
            "set_prototype",
            "Transactionally set a function prototype (rejects synthetic void* dereferences).",
            ToolEffect::Mutating,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<BatchMutateArgs>(
            "batch_mutate",
            "Atomically apply multiple mutations in one ProgramTx; rolls back completely on any error.",
            ToolEffect::Mutating,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<RunGndqlArgs>(
            "run_gndql",
            "Run a stratified-Datalog GNDQL query over extracted CPG facts with bounded resources.",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<CweScanArgs>(
            "cwe_scan",
            "Run the built-in CWE security query suite (F1 by default; optional F1->F3 concrete promotion via PltStubHandler + SinkOracle).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<SymbexReachArgs>(
            "symbex_reach",
            "Run bounded concolic symbolic execution seeking inputs reaching a block or address.",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<VerifyRungsArgs>(
            "verify_rungs",
            "Run F0 symbol accounting plus optional F1/F2/F5 equivalence checks (Pass/Fail/Inconclusive).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<EmuRunArgs>(
            "emu_run",
            "Run the emulator (Tier-0 or optional Tier-1/2 JIT) on the active program or raw hex bytes with optional TTD recording.",
            ToolEffect::Mutating,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<EmuSnapshotArgs>(
            "emu_snapshot",
            "Create, restore, or list named copy-on-write emulator snapshots.",
            ToolEffect::Mutating,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<TtdSeekArgs>(
            "ttd_seek",
            "Seek, reverse-step, or reverse-watchpoint on the active time-travel debugging session.",
            ToolEffect::Mutating,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<SymbiosisCommitArgs>(
            "symbiosis_commit",
            "Atomically commit dynamic trace SMC bytes and resolved indirect edges into ProgramDb.",
            ToolEffect::Mutating,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<SysBootArgs>(
            "sys_boot",
            "Boot a clean-room full-system board preset with a hex image and return UART + fidelity report.",
            ToolEffect::Mutating,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<ExportCArgs>(
            "export_c",
            "Return a read-only deterministic ISO C11 .h/.c preview and F0 accounting (never writes files).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<ExportRsArgs>(
            "export_rs",
            "Return a read-only deterministic Rust Edition 2024 preview and F0 accounting (never writes files).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<WavefrontNextArgs>(
            "wavefront_next",
            "Claim the next bottom-up Tarjan SCC affinity batch with a leased RAII claim token.",
            ToolEffect::Mutating,
            ToolProvenance::Trusted,
        ),
        tool_def_from_schema::<WavefrontCompleteArgs>(
            "wavefront_complete",
            "Complete (or release) a previously claimed wavefront batch token.",
            ToolEffect::Mutating,
            ToolProvenance::Trusted,
        ),
        tool_def_from_schema::<LoaderAgentAnalyzeArgs>(
            "loader_agent_analyze",
            "Analyze raw bytes or a file with LoaderAgent, returning ranked LoadRecipe candidates and O(N) page-remainder base_find hypotheses.",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<SpecSynthValidateArgs>(
            "spec_synth_validate",
            "Validate a declarative SpecModel JSON through the 6-rung clean-room validation ladder.",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ),
        tool_def_from_schema::<DeobfProbeArgs>(
            "deobf_probe",
            "Run the DeobfAgent telemetry gate and CFF unflattening on a function.",
            ToolEffect::Mutating,
            ToolProvenance::WorkspaceLocal,
        ),
    ]
}

/// Build the filtered [`ToolDefinition`] list for `profile`, `groups`, and `policy`.
#[must_use]
pub fn filtered_llm_tool_definitions(
    profile: McpProfile,
    groups: Option<&BTreeSet<ToolGroup>>,
    policy: AnalysisPolicy,
) -> Vec<ToolDefinition> {
    let allow_decomp = policy.allow_decompile()
        && groups.is_none_or(|allowed| allowed.contains(&ToolGroup::Decomp));
    let allow_disasm = policy.allow_disasm;
    let allow_ir = policy.allow_ir_output;
    let all = match profile {
        McpProfile::V2Compact => v2_llm_tool_definitions(policy, allow_decomp),
        McpProfile::Full => full_llm_tool_definitions(),
        McpProfile::GhidraCompat => crate::ghidra_compat::ghidra_compat_llm_definitions(),
    };
    all.into_iter()
        .filter(|def| {
            let name = def.name.as_str();
            if let Some(allowed) = groups
                && !tool_group_for_name(name).is_some_and(|g| allowed.contains(&g))
            {
                return false;
            }
            if !allow_decomp
                && (matches!(
                    name,
                    "decomp" | "decompile" | "export_c" | "export_rs" | "source_overlay"
                ) || crate::ghidra_compat::is_ghidra_compat_decomp_tool(name))
            {
                return false;
            }
            if !allow_disasm && crate::ghidra_compat::is_ghidra_compat_disasm_tool(name) {
                return false;
            }
            if !allow_ir && crate::ghidra_compat::is_ghidra_compat_ir_tool(name) {
                return false;
            }
            true
        })
        .collect()
}

/// Build the exact 16 compact `v2` tool definitions projected as JSON values.
#[must_use]
// HYGIENE: compat projection over `llm_tool::ToolDefinition::parameter_schema`.
pub fn v2_tool_definitions() -> Vec<serde_json::Value> {
    v2_llm_tool_definitions(AnalysisPolicy::default(), true)
        .iter()
        .map(|def| McpToolDefDto::from(def).into_value())
        .collect()
}

/// Build the deterministic 31 flat `McpProfile::Full` tool definitions projected as a JSON array.
#[must_use]
// HYGIENE: compat projection over `llm_tool::ToolDefinition::parameter_schema`.
pub fn tool_definitions() -> serde_json::Value {
    // HYGIENE: compat projection over `llm_tool::ToolDefinition::parameter_schema`.
    serde_json::Value::Array(
        full_llm_tool_definitions()
            .iter()
            .map(|def| McpToolDefDto::from(def).into_value())
            .collect(),
    )
}

/// Return the `tools/list` JSON array for `profile`, filtered by `groups` when `Some`.
#[must_use]
// HYGIENE: compat projection over `llm_tool::ToolDefinition::parameter_schema`.
pub fn filtered_tool_definitions(
    profile: McpProfile,
    groups: Option<&BTreeSet<ToolGroup>>,
    // HYGIENE: compat projection over `llm_tool::ToolDefinition::parameter_schema`.
) -> serde_json::Value {
    filtered_tool_definitions_with_policy(profile, groups, AnalysisPolicy::default())
}

/// Return the `tools/list` JSON array for `profile`, filtered by `groups` and `policy`.
#[must_use]
// HYGIENE: compat projection over `llm_tool::ToolDefinition::parameter_schema`.
pub fn filtered_tool_definitions_with_policy(
    profile: McpProfile,
    groups: Option<&BTreeSet<ToolGroup>>,
    policy: AnalysisPolicy,
    // HYGIENE: compat projection over `llm_tool::ToolDefinition::parameter_schema`.
) -> serde_json::Value {
    // HYGIENE: compat projection over `llm_tool::ToolDefinition::parameter_schema`.
    serde_json::Value::Array(
        filtered_llm_tool_definitions(profile, groups, policy)
            .iter()
            .map(|def| McpToolDefDto::from(def).into_value())
            .collect(),
    )
}
