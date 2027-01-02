//! Layer 5 compact MCP v2 server, transactional session manager, source overlay, and
//! deterministic autonomous analysis agents.
//!
//! `gndli-agent` forbids `unsafe` code, uses strictly deterministic collections
//! (`FastMap`/`FastSet` for internal caches and `BTreeMap`/`BTreeSet` at ordered/serialized
//! boundaries), enforces anti-gaming invariants (no tool writes exported C
//! to disk; synthetic `void *` dereferences are rejected), and commits all `ProgramDb`
//! mutations atomically via `ProgramTx` tagged `ProvenanceKind::Agent`.

#![forbid(unsafe_code)]

pub mod agents;
pub mod budget;
pub mod cache_sf;
pub mod codec;
pub mod error;
pub mod external_peer;
pub mod fixup;
pub mod ghidra_compat;
pub mod ground;
#[cfg(feature = "lua")]
pub mod lua_bridge;
#[cfg(feature = "lua")]
mod lua_bridge_run;
pub mod mcp;
mod mcp_batch_decomp;
mod mcp_diff;
pub mod mcp_dispatch;
mod mcp_dossier;
pub mod mcp_mut;
mod mcp_patch;
pub mod mcp_prompts;
pub mod mcp_tools;
pub mod mcp_tools_args;
pub mod mcp_tools_dto;
mod mcp_tools_exec;
pub mod mcp_types;
pub mod mcp_v2;
pub mod mcp_v2_args;
mod mcp_v2_ext;
mod mcp_vcs;
mod mcp_world;
pub mod overlay;
pub mod payload_pipeline;
pub mod rehost;
mod rehost_codec;
mod rehost_run;
mod rehost_skeleton;
pub mod reix;
pub mod repair;
pub mod sandbox;
pub mod sanitize;
pub mod session;
pub mod session_cpg;
pub mod session_diff_fid;
pub mod session_emu;
mod session_emu_attack;
mod session_emu_obs;
pub mod session_fuzz;
pub mod session_gate;
pub mod session_ir;
pub mod session_mut;
pub mod session_ops;
pub mod session_overlay_ext;
pub mod session_reg;
pub mod session_source_tiers;
mod session_sys;
mod session_sys_interactive;
#[cfg(not(target_arch = "wasm32"))]
mod session_sys_mttcg;
pub mod session_sys_safe;
pub mod session_types;
pub mod session_verify_dyn;
pub mod session_workspace;
pub mod session_world;
mod session_ws;
pub mod spec_synth;
mod spec_synth_report;
pub mod types_parse;
#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
pub mod vcs;
pub mod void_check;
pub mod wavefront;
pub mod workspace;

pub use agents::{
    AutoLoadPlan, BaseFindCandidate, ClaimGuard, DEFAULT_LEASE_TIMEOUT_SECS,
    DEFAULT_MAX_BATCH_BYTES, DEFAULT_MAX_BATCH_FUNCS, DeobfAgent, DeobfReport, FrozenBaseSpec,
    LoadCandidate, LoaderAgent, OracleTierReport, OracleTierRequest, SpecOracleStatus,
    SpecProbeVector, SpecRungResult, SpecSynthAgent, SpecSynthProbe, SpecValidationReport,
    WavefrontBatch, WavefrontConfig, WavefrontItem, WavefrontScheduler, bump_spec_digest_guidance,
    check_frozen_base_compatibility,
};
pub use budget::{
    DEFAULT_MAX_BYTES, HARD_MAX_BYTES, Page, ResponseBudget, encode_budgeted_typed, paginate,
    parse_cursor, truncate_json_value, truncate_text_middle_out,
};
pub use cache_sf::SingleFlightDecompileCache;
pub use codec::{
    LanguageSelection, decode_base64, decode_hex, encode_base64, encode_hex, format_hex_addr,
    infer_language_id, infer_language_id_for_format, known_custom_language_id, parse_address,
    parse_arch, parse_endian, parse_qualified_address,
};
pub use error::AgentError;
#[cfg(unix)]
pub use external_peer::TapSocketServer;
pub use external_peer::{
    DEFAULT_PEER_TIMEOUT, ExternalPeer, MAX_PEER_FRAME_BYTES, PeerTier, validate_loopback_addr,
    validate_tap_socket_path,
};
pub use fixup::{FixupItem, FixupRecord, StewardBarrier};
pub use ghidra_compat::{
    GHIDRA_COMPAT_TOOL_NAMES, ghidra_compat_llm_definitions, ghidra_compat_tool_definitions,
};
pub use gndli_core::{AnalysisPolicy, DecompilePolicy, IsaFeatureProfile};
/// Re-exported Layer 2 structured C11/Rust decompiler and DWARF sidecar crate.
pub use gndli_decomp;
pub use gndli_decomp::StaticStdlibMode;
/// Re-exported Layer 3 P-Code emulator crate (for `gndli-ffi` / thin consumers).
pub use gndli_emu;
pub use gndli_ir::IrFormatOptions;
/// Re-exported Layer 3 JIT engine crate (for `gndli-ffi` / thin consumers).
pub use gndli_jit;
/// Re-exported Layer 1 CFG lifter crate (for `gndli-ffi` / thin consumers).
pub use gndli_lift;
/// Re-exported Layer 0 binary container loader crate (for `gndli-ffi` / thin consumers).
pub use gndli_loader;
/// Re-exported Layer 4 sandboxed Lua 5.4 scripting crate (when `feature = "lua"` is enabled).
#[cfg(feature = "lua")]
pub use gndli_lua;
pub use gndli_query::{
    BuildProfile, DiffInput, Finding, LiveConcolicReport, LiveSeedState, LiveSymbexConfig,
    PromotionConfig, PromotionResult, QemuOracleCase, SarifLog, SourceMountEntry,
    SourceMountRegistry, SupplyChainInput, SymbolicMemRange, TaintConcolicConfig, TtdParityRun,
};
/// Re-exported Layer 1 SLEIGH decoder/registry crate (for `gndli-ffi` / thin consumers).
pub use gndli_sleigh;
pub use gndli_sleigh::SpecModel;
/// Re-exported Layer 3 full-system emulation crate (for `gndli-ffi` / thin consumers).
pub use gndli_system;
pub use ground::{
    DEFAULT_FINDING_JACCARD_THRESHOLD, FindingDedupReport, deduplicate_findings, finding_tokens,
    ground_finding_identifiers, jaccard_similarity,
};
#[cfg(feature = "lua")]
pub use lua_bridge::{
    DEFAULT_LUA_FUEL, DEFAULT_SECURE_LUA_FUEL, DEFAULT_SECURE_LUA_MEMORY_BYTES, LoadedLuaScript,
    LuaEmuRunOutcome, LuaEngine, LuaGuestHookBridge, LuaHookRegistry, LuaHookStop,
    LuaPayloadTransform, LuaPeripheral, LuaRunReport, LuaSandbox, LuaSysBootOutcome,
    LuaUserOpHandler, MAX_LUA_SCRIPT_BYTES, MAX_SECURE_LUA_FUEL, MAX_SECURE_LUA_MEMORY_BYTES,
    check_lua_sandbox, configure_jit_for_lua_userops, read_lua_script_file,
};
#[cfg(not(target_arch = "wasm32"))]
pub use mcp::{BoundedLine, BoundedLineReader, McpServer};
pub use mcp::{MAX_LINE_BYTES, MCP_PROTOCOL_VERSION};
pub use mcp_batch_decomp::MAX_BATCH_DECOMPILE;
pub use mcp_dispatch::{McpRuntimeState, build_tool_registry};
pub use mcp_patch::{
    AssembledInsn, BLAKE3_DIGEST_BYTES, DeltaApplyOutcome, MCP_MAX_PATCH_BYTES, PageAlignArg,
    PatchAction, PatchRewriteHookArg, PatchRewriteStubArg, PatchRewriteStubKind, PatchToolArgs,
    apply_delta_patch, apply_patch_bytes_in_slice, assemble_insn, assemble_insn_verified,
    emit_detour_bytes, emit_nop_sled_bytes, parse_blake3_hex, parse_section_perms,
    resolve_patch_offset_strict, verify_expected_blake3,
};
pub use mcp_prompts::{build_prompt_registry, build_resource_registry};
pub use mcp_types::{
    BinaryInputArgs, BudgetArgs, ChipSelector, FuncSelector, HexAddr, McpToolDefDto,
    McpToolErrorDto, PathRemapEntry, PathRemapObject, tool_def_from_schema,
};
pub use mcp_v2::{
    McpProfile, ToolGroup, V2_TOOL_NAMES, filtered_llm_tool_definitions, filtered_tool_definitions,
    filtered_tool_definitions_with_policy, full_llm_tool_definitions, tool_definitions,
    tool_effect_for_name, tool_group_for_name, tool_provenance_for_name, v2_llm_tool_definitions,
    v2_tool_definitions,
};
pub use mcp_v2_ext::{
    MAX_PATH_REMAPS, findings_sarif, parse_path_remap_entry, parse_source_license,
    parse_source_role,
};
pub use mcp_world::{WorldAction, WorldArgs};
pub use overlay::{DiffMarker, OverlayComment, OverlayLine, SourceOverlay, WatchBadge};
#[cfg(feature = "lua")]
pub use payload_pipeline::LuaTransformConfig;
pub use payload_pipeline::{
    AgentTransformStage, DEFAULT_EMULATE_UNPACK_STEPS, EmulateUnpackConfig,
    MAX_EMULATE_UNPACK_STEPS, MAX_TRANSFORM_CHAIN_STAGES, TransformChainReport,
    apply_agent_transform_chain, parse_agent_transform, parse_transform_chain,
    parse_transform_spec,
};
pub use rehost::{
    BringupSkeletonDto, MmioModel, PollingLoopDetector, REHOST_PROFILE_VERSION, RehostAgent,
    RehostBoardRequest, RehostConfig, RehostFidelityReport, RehostFuzzSeedConfig, RehostOutcome,
    RehostProfile, RehostRegisterModel, RehostReport, RehostRoundLog, SkeletonMmioRegion,
    StubbedRegisterSummary,
};
pub use reix::{
    IndexedSymbol, REIX_LEGACY_MAGIC, REIX_LEGACY_VERSION, REIX_MAGIC, REIX_VERSION, ReixFuncInput,
    ReixFuncRecord, ReixHeader, ReixLocal, ReixWriteReport, ReixXref,
};
#[cfg(not(target_arch = "wasm32"))]
pub use reix::{ReixReader, ReixWriter};
pub use repair::{CompileDiagnostic, RepairPlan, parse_compiler_diagnostics};
pub use sandbox::{
    SandboxMode, SmtBackend, merge_decompile_policy, parse_no_decompile_flag, strict_meet_policy,
    strict_meet_sandbox,
};
pub use sanitize::{
    GONDELI_EXTRA_TAGS, OutputSanitization, ToolEffect, ToolProvenance, TruncationPolicy,
    encode_typed_json, fence_str, sanitize_json_str, sanitize_json_value, sanitize_str,
};
pub use session::{
    AgentWorkspace, BatchMutationOutcome, DEFAULT_LIFT_CACHE_CAP, DEFAULT_SESSION_ID,
    DecompileAllOptions, DisasmLine, MAX_LOAD_BYTES, MAX_READ_BYTES, MutationOp, MutationOutcome,
    OpSummary, ProjectSession, StringEntry, WorkspaceSession, default_xdg_specs_dir,
    discover_xdg_specs_dir,
};
pub use session_cpg::{
    CpgSliceDir, CpgSliceDto, CpgSliceEdgeDto, CpgSliceNodeDto, CpgSliceRequest,
};
pub use session_diff_fid::{
    DEFAULT_FID_MIN_CONFIDENCE_BPS, FidDemarcationDto, FidDiffSummaryDto, FidLoadSummaryDto,
    LiftedMigrationOutcome, MigrationBlockMapDto, MigrationBlockMappings, bsim_options_with_fid,
    diff_views_with_fid, fid_demarcate_view, fid_index_from_bytes, fid_seed_db,
    load_fid_index_checked, migration_block_mappings,
};
pub use session_emu::{
    EmuRunRequest, EmuRunSummary, GpuFrame, SysBootRequest, SysBootSummary, SysGpuSpec,
};
pub use session_emu_obs::TaintMemRange;
pub use session_fuzz::{FuzzCrashSample, FuzzRunRequest, FuzzRunSummary};
#[cfg(feature = "polyglot")]
pub use session_gate::inspect_polyglot_bytes;
pub use session_gate::parse_build_profile;
pub use session_ir::{FunctionIrOutput, IrOutputMode};
pub use session_overlay_ext::{
    EnrichedOverlayLineDto, OverlayEnrichDto, OverlayEnrichRequest, TtdRegSnapshotArg,
    WatchBadgeArg,
};
pub use session_reg::{
    ActiveProgramGuard, InFlightCounter, SessionRegistry, SessionRegistryEntry, TARGET_PORT_END,
    TARGET_PORT_SPAN, TARGET_PORT_START, allocate_unique_port, deterministic_target_port,
};
pub use session_source_tiers::{
    AlignmentReportDto, DexNativeArg, DwarfLineArg, GoPclnArg, JniLinkDto, JniLinkInput,
    LayoutReportDto, RegisteredNativeArg, SourceAlignArg, SourceAuditScope, SourceStructLayout,
    SourceTierAuditDto, SourceTierReportDto, SourceTierRequest, SourceTierStage, TierAInput,
    TierAReportDto, TierBEntryDto, TierBReportDto, TierBRequest,
};
pub use session_sys::{
    SysInputBatch, SysInteractiveConfig, SysInteractiveHooks, SysKeyEvent, SysPointerEvent,
    SysPointerKind, SysSanitizedBootOutcome, SysSliceStatus, WorldNodeRequest,
};
pub use session_sys_safe::{
    DEFAULT_SECURE_SYS_MAX_RAM_MB, DEFAULT_SECURE_SYS_MAX_STEPS, DEFAULT_SECURE_SYS_TIMEOUT_MS,
    MAX_SYS_RAM_MB,
};
pub use session_verify_dyn::{DynRungOptions, F4ParityPair, RecompOracleRequest};
pub use session_workspace::{
    GlobalAddrParts, SOC_WORKSPACE_UNSUPPORTED, SocAddTargetRequest, SocTargetSummaryDto,
    SocWorkspaceAddTargetDto, SocWorkspaceInitDto, SocWorkspaceResolveDto, parse_soc_target_role,
    soc_workspace_add_target, soc_workspace_init, soc_workspace_resolve, split_global_target_addr,
};
#[cfg(not(target_arch = "wasm32"))]
pub use session_world::write_world_file_atomic;
pub use session_world::{
    MAX_WORLD_BOOKMARKS_PER_KIND, MAX_WORLD_SERIAL_WRITE_BYTES, MAX_WORLD_SNAPSHOT_BYTES,
    MAX_WORLD_SPEC_BYTES, StoredChipSnapshot, StoredClusterSnapshot, StoredMachineSnapshot,
    WorldBookmarkStore, WorldIsaCache, load_world_from_spec_str, load_world_from_spec_with_cache,
    read_world_chip_frame, read_world_frame, resolve_chip_id,
};
pub use types_parse::{
    FieldSpec, ParamSpec, StructuredTypeSpec, TypeSpec, format_type_brief, intern_type_spec,
    is_void_pointer, lookup_named_type,
};
#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
pub use vcs::{
    AutoResolvedEntry, BookmarkInfo, CheckIssue, CheckSeverity, ConflictChoice, ConflictKind,
    IndexStats, JjProjectRepo, Layer1ShardDelta, Layer2SemanticDelta, Layer3IrDelta,
    Layer4DecompDelta, MergeOutcome, MergeResult, ProjectCheckReport, ProjectIndexCache,
    RecoveryReport, RevisionDiff, RevisionDiffOptions, RevisionSide, SemanticConflict,
    ShardKeyDelta, ShardTree, TargetManifest, TypeUidMap, VcsCommitInfo, VcsIdentity, VcsStatus,
};
pub use void_check::{
    check_global_void_ptr_deref, check_param_void_ptr_deref, check_slot_void_ptr_deref,
};
pub use workspace::SocWorkspace;

/// Architecture layer assigned to this crate (`0..=5`).
pub const LAYER: u8 = 5;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-agent";

/// Direct internal workspace dependencies of `gndli-agent`.
pub const DIRECT_DEPS: &[&str] = &[
    gndli_core::CRATE_NAME,
    gndli_loader::CRATE_NAME,
    gndli_sleigh::CRATE_NAME,
    gndli_lift::CRATE_NAME,
    gndli_ir::CRATE_NAME,
    gndli_decomp::CRATE_NAME,
    gndli_emu::CRATE_NAME,
    gndli_jit::CRATE_NAME,
    gndli_system::CRATE_NAME,
    gndli_query::CRATE_NAME,
];

/// Return the crate package version string.
#[must_use]
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_metadata_gndli_agent() {
        assert_eq!(CRATE_NAME, "gndli-agent");
        assert_eq!(LAYER, 5);
        assert!(!crate_version().is_empty());
        assert_eq!(DIRECT_DEPS.len(), 10);
        assert!(!gndli_core::CRATE_NAME.is_empty());
        assert!(!gndli_loader::CRATE_NAME.is_empty());
        assert!(!gndli_sleigh::CRATE_NAME.is_empty());
        assert!(!gndli_lift::CRATE_NAME.is_empty());
        assert!(!gndli_ir::CRATE_NAME.is_empty());
        assert!(!gndli_decomp::CRATE_NAME.is_empty());
        assert!(!gndli_emu::CRATE_NAME.is_empty());
        assert!(!gndli_jit::CRATE_NAME.is_empty());
        assert!(!gndli_system::CRATE_NAME.is_empty());
        assert!(!gndli_query::CRATE_NAME.is_empty());
    }
}
