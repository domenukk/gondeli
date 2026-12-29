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
            "Assemble instructions into verified machine code (action=asm, arch, insn).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        )
    } else if !allow_ir {
        tool_def_from_schema::<DisasmPolicySchema<DisasmNoIrAction>>(
            "disasm",
            "Disassemble functions/addresses or assemble instructions (action=disasm|asm, func/addr, insn).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        )
    } else if !allow_disasm {
        tool_def_from_schema::<DisasmPolicySchema<DisasmNoDisasmAction>>(
            "disasm",
            "Emit Mid-IR or P-Code, or assemble instructions (action=ir|pcode|asm, func/addr, mode, insn).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        )
    } else {
        tool_def_from_schema::<DisasmArgs>(
            "disasm",
            "Disassemble instructions, emit Mid-IR or P-Code, or assemble machine code (action=disasm|ir|pcode|asm, func/addr, mode, insn).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        )
    };
    let verify_def = if allow_decomp {
        tool_def_from_schema::<VerifyArgs>(
            "verify",
            "Evaluate F0..F5 equivalence rungs or sandboxed L0..L2 recompilation parity (action=rungs|recomp, rungs, func, cand_func).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        )
    } else {
        tool_def_from_schema::<VerifyNoDecompSchema>(
            "verify",
            "Evaluate F0 symbol accounting and F1..F5 equivalence rungs (action=rungs, rungs, func, cand_func).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        )
    };
    let source_def = if allow_decomp {
        tool_def_from_schema::<SourceArgs>(
            "source",
            "Manage external SourceMount mappings, source-to-binary audits, selector resolution, or source overlays (action=overlay|mount|list|audit|audit_tiers|resolve).",
            ToolEffect::Mutating,
            ToolProvenance::WorkspaceLocal,
        )
    } else {
        tool_def_from_schema::<SourceNoDecompSchema>(
            "source",
            "Manage external SourceMount mappings, source-to-binary audits, and selector resolution (action=mount|unmount|list|audit|audit_ext|audit_tiers|resolve).",
            ToolEffect::Mutating,
            ToolProvenance::WorkspaceLocal,
        )
    };
    let export_def = if allow_decomp {
        tool_def_from_schema::<ExportArgs>(
            "export",
            "Generate read-only ISO C11, Rust 2024, or OASIS SARIF 2.1.0 previews in memory (action=c|rs|sarif).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        )
    } else {
        tool_def_from_schema::<ExportNoDecompSchema>(
            "export",
            "Generate read-only OASIS SARIF 2.1.0 report in memory (action=sarif, promote_f3).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        )
    };

    let mut defs = Vec::with_capacity(16);
    defs.push(tool_def_from_schema::<ProjectArgs>(
        "project",
        "Manage workspace targets, load binaries, build first-turn dossier, import type archives, and run jj VCS operations (action=info|dossier|load|import_types|vcs_diff).",
        ToolEffect::Mutating,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(tool_def_from_schema::<InspectArgs>(
        "inspect",
        "Inspect functions, symbols, strings, segments, or raw memory bytes (action=functions|symbols|strings|segments|read_bytes, filter, addr, len).",
        ToolEffect::ReadOnly,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(disasm_def);
    if allow_decomp {
        defs.push(tool_def_from_schema::<DecompArgs>(
            "decomp",
            "Decompile single function or budgeted batch to ISO C11 or Rust with metrics and optional slicing (func/addr, funcs/addrs, format).",
            ToolEffect::ReadOnly,
            ToolProvenance::WorkspaceLocal,
        ));
    }
    defs.push(tool_def_from_schema::<MutateArgs>(
        "mutate",
        "Apply transactional symbol, comment, type, prototype, byte-patch, indirect-edge, function, or batch mutations (action, addr, ops).",
        ToolEffect::Mutating,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(tool_def_from_schema::<QueryArgs>(
        "query",
        "Run GNDQL queries, CWE scans (with F3 promotion), SARIF reports, symbol-hash lookup, ROP/crypto scans, CPG slices, concolic symbex, or fleet queries (action=gndql|cwe_scan|rop|crypto_scan|cpg_slice|symbex|taint_concolic|api_hash).",
        ToolEffect::ReadOnly,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(verify_def);
    defs.push(tool_def_from_schema::<EmuArgs>(
        "emu",
        "Run user-mode emulation with sanitizers/taint/TTD/Lua, manage CoW snapshots, seek TTD, export DrCov, or commit trace symbiosis (action=run|snapshot|ttd|symbiosis|drcov, sanitize, taint).",
        ToolEffect::Mutating,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(tool_def_from_schema::<SysArgs>(
        "sys",
        "Boot full-system board presets with optional kernel sanitizers (kasan/kmsan/ktsan/kmemleak) or run multi-node topologies (action=boot|world_run, board, hex, quanta).",
        ToolEffect::Mutating,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(tool_def_from_schema::<WorldArgs>(
        "world",
        "Orchestrate multi-machine WorldRuntime topologies: load, step, pause/resume, inject link faults, snapshot/restore, and access UART I/O (action, spec, machine, chip).",
        ToolEffect::Mutating,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(tool_def_from_schema::<PatchToolArgs>(
        "patch",
        "Assemble instructions, find code caves, emit detours/NOPs, rewrite ELF64 trampolines/guards, or preview/apply in-memory patches and BPS/IPS deltas (action=asm|caves|rewrite|preview|apply|inject|detour|nop; read-only).",
        ToolEffect::ReadOnly,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(tool_def_from_schema::<DiffArgs>(
        "diff",
        "Diff two targets (fast or BSim cascade + struct drift), diff function basic blocks, or migrate annotations (action=diff|diff_blocks|migrate, mode, target_a, target_b).",
        ToolEffect::Mutating,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(source_def);
    defs.push(tool_def_from_schema::<AgentsArgs>(
        "agents",
        "Run autonomous workflows: loader_analyze, loader_plan, spec_synth, fixup barrier, wavefront leases, deobf_probe/deobf_dyn, compile_repair, and firmware rehost (action, board, model).",
        ToolEffect::Mutating,
        ToolProvenance::WorkspaceLocal,
    ));
    defs.push(export_def);
    defs.push(tool_def_from_schema::<FuzzArgs>(
        "fuzz",
        "Run deterministic coverage-guided fuzzing with CmpLog and snapshot restore on the active binary (entry, input_at, max_iters, seed).",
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
            "Boot full-system board preset with optional kernel sanitizers (kasan/kmsan/ktsan/kmemleak) and return UART + fidelity report.",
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
            "Validate declarative SpecModel JSON across the 6-rung ISA validation ladder.",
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
