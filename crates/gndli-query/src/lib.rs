//! Layer 4 `GNDQL` stratified-Datalog query engine, CPG fact extractor, built-in CWE security
//! query pack, bounded concolic symbolic execution + SMT-LIB2 `z3` solver bridge, and F0–F5
//! equivalence / anti-gaming verifier.
//!
//! `gndli-query` is 100% clean-room `MIT OR Apache-2.0`, forbids `unsafe` code, uses
//! deterministic internal `FastMap`/`FastSet` tables with `BTreeMap`/`BTreeSet` at `FactStore`,
//! output, and digest boundaries, and compiles cleanly on `wasm32-unknown-unknown` (the `z3`
//! subprocess bridge and optional `rayon` `parallel` feature are gated behind
//! `#[cfg(not(target_arch = "wasm32"))]`).

#![forbid(unsafe_code)]

pub mod ast;
pub mod cpg;
pub mod cwe;
pub mod datalog;
mod datalog_join;
pub mod deobf;
pub mod deobf_dyn;
mod deobf_table;
pub mod error;
pub mod facts;
mod facts_emit;
mod facts_flow;
mod facts_plt;
mod facts_uaf;
pub mod fleet;
mod lexer;
pub mod parser;
mod plt_fmt;
pub mod plt_stubs;
pub mod promote;
mod promote_probe;
pub mod sarif;
pub mod simprocs;
pub mod smt;
mod smt_blast;
mod smt_pure;
mod smt_sat;
#[cfg(not(target_arch = "wasm32"))]
mod smt_z3;
mod smt_z3_fmt;
pub mod source_mount;
mod source_mount_audit;
pub mod source_mount_bwrap;
mod source_mount_ext;
mod source_mount_spans;
pub mod source_mount_tier;
pub mod store_io;
pub mod symbex;
pub mod symbex_live;
mod symbex_live_io;
mod symbex_mem;
pub mod taint_concolic;
pub mod value;
pub mod verify;
mod verify_equiv;
pub mod verify_recomp;

pub use ast::{
    AggExpr, AggOp, AtomPred, BodyLiteral, BuiltinOp, CmpOp, FactStmt, HeadAtom, HeadTerm, OrderBy,
    Program, QueryStmt, RuleStmt, SortDir, Term,
};
pub use cpg::{
    CfgEdge, CfgEdgeKind, ControlDepEdge, ControlDepGraph, CpgEdge, CpgEdgeKind, CpgNode,
    CpgNodeId, CpgSlice, CpgSliceConfig, CpgSliceDirection, DEFAULT_CPG_MAX_EDGES,
    DEFAULT_CPG_MAX_HOPS, DEFAULT_CPG_MAX_NODES, LAZY_CPG_ARITY, PostDomTree, REL_CONTROLS,
    REL_POSTDOM, REL_UNGUARDED_BY, cpg_seeds_at_addr, extract_cpg_slice,
};
pub use cwe::{
    CweRule, Finding, FindingFidelity, Severity, builtin_cwe_rules, run_cwe_rules, run_cwe_suite,
};
pub use datalog::{
    DatalogEngine, EvalReport, FactStore, QueryBudget, QueryResult, eval_program, run_query,
};
pub use deobf::{
    ApiHashAlgo, ApiHashConfig, ApiHashEncoding, ApiHashHit, BranchIndSlice, COMMON_API_NAMES,
    EhFrameFde, ElfDeobfSections, ElfSectionSlice, InitArrayConfig, InitArrayEntryOutcome,
    InitArrayRunResult, MAX_EH_FRAME_FDES, MAX_PROBE_REGS, MAX_PROBE_SUBSET_SIZE, RegSubsetHit,
    RegSubsetProbeConfig, RegSubsetProbeReport, StubBlock, SuperCfgCluster, WxOepCandidate,
    WxOepConfig, WxOepReason, cluster_contiguous_stubs, cluster_eh_frame_fdes, cluster_mid_stubs,
    detect_wx_oep, extract_elf_deobf_sections, hash_api_bytes, hash_api_bytes_with_seed,
    hash_api_name, hash_api_name_with, murmur3_32_with_seed, parse_eh_frame_fdes,
    parse_init_array_pointers, parse_init_array_slice, probe_reg_subsets, resolve_api_hash,
    resolve_api_hash_with, run_init_array_overlay, scan_func_api_hashes, scan_func_api_hashes_with,
    slice_all_branchind, slice_backward_branchind, structuring_score, stub_blocks_from_mid,
};
pub use error::QueryError;
pub use facts::{
    TaintSpec, extract_facts, extract_facts_with_isa, format_perms, normalize_callee_name,
};
pub use fleet::{FleetQuery, fleet_cwe_suite, fleet_query};
pub use parser::parse_program;
pub use plt_stubs::{
    CmpEvent, OverflowEvent, PltCallEvent, PltStubHandler, PltTrace, StubAbi, format_arg_index,
};
pub use promote::{
    Cwe078Oracle, Cwe121Oracle, Cwe134Oracle, Cwe190Oracle, Cwe416Oracle, ProbeArg, ProbeInput,
    ProbeOutcome, PromotionConfig, PromotionResult, SinkOracle, contains_format_specifier,
    contains_shell_metachar, default_oracle_for_finding, evaluate_probe, promote_cwe_findings,
};
pub use sarif::{
    SARIF_SCHEMA_URL, SARIF_VERSION, SarifAddress, SarifAddressProperties, SarifArtifactLocation,
    SarifDriver, SarifLocation, SarifLog, SarifLogOptions, SarifMessage, SarifOptions,
    SarifPartialFingerprints, SarifPhysicalLocation, SarifPhysicalLocationProperties,
    SarifPhysicalRegion, SarifRegion, SarifResult, SarifResultProperties, SarifRule,
    SarifRuleConfiguration, SarifRuleProperties, SarifRun, SarifSourceRegion, SarifTool,
    SarifWitness, findings_to_sarif, findings_to_sarif_json, findings_to_sarif_json_with_options,
    findings_to_sarif_log, findings_to_sarif_log_with_options, findings_to_sarif_with_options,
};
pub use simprocs::{
    DEFAULT_SIMPROC_HEAP_ALIGN, DEFAULT_SIMPROC_HEAP_BASE, DEFAULT_SIMPROC_HEAP_BASE_32,
    DEFAULT_SIMPROC_HEAP_LIMIT, DEFAULT_SIMPROC_MAX_ALLOCS, DEFAULT_SIMPROC_MAX_COPY_BYTES,
    DEFAULT_SIMPROC_MAX_SCAN_BYTES, HeapAllocation, HeapFault, SimHeapState, SimProcConfig,
    SimProcContext, SimProcKind, SimProcOutcome, SimProcRegistry, SimProcedure,
    StandaloneSimProcParts, apply_builtin,
};
pub use smt::{
    ArrayModel, DEFAULT_MAX_EXPR_NODES, PureRustBvSolver, SatBudget, SolverBackend, SolverResult,
    SymArena, SymBinaryOp, SymExpr, SymExprId, SymSolver, SymUnaryOp, escape_smt_ident,
};
#[cfg(not(target_arch = "wasm32"))]
pub use smt::{BitwuzlaCliSolver, Z3CliSolver};
pub use smt_z3_fmt::encode_smtlib2;
pub use source_mount::{
    AlignmentOutcome, AlignmentStatus, AnalysisScope, BinaryFlagEvidence, BtfFieldRecord,
    BtfTypeRecord, CompileCommandEntry, ConfigFlagHint, ConfigFlagInferrer,
    DEFAULT_BWRAP_TIMEOUT_MS, DebugMacroRecord, DefaultTierAIngestor, DexNativeMethod,
    DwarfLineRecord, FieldDriftReport, GoPclnEntry, InferredFlagState, InferredFlagValue, JniLink,
    JniLinkKind, LayoutCheckReport, LayoutDrift, LayoutDriftChecker, MAX_COMPILE_COMMANDS,
    MAX_MACRO_ENTRIES, MAX_MAPPING_LINES, MAX_SOURCE_BYTES, MacroCatalog, MacroDef,
    MiscompileCheck, MiscompileKind, R8ClassMapping, R8Mapping, R8MemberMapping,
    RegisteredNativeBinding, SourceAuditInput, SourceAuditKind, SourceCheckHint, SourceFieldLayout,
    SourceMountEntry, SourceMountError, SourceMountRegistry, SourceScope, SourceSpan,
    SourceSpanChain, SourceSpanIndex, SourceStructLayout, SourceToBinaryAligner, SupplyChainInput,
    TierABundle, TierAIngestStats, TierASourceIngestor, audit_miscompile, audit_source_vs_binary,
    audit_supply_chain, callee_names_from_view, classify_source_line, encode_jni_mangled,
    ingest_tier_a_into, jni_long_symbol, jni_short_symbol, link_jni_natives,
    parse_compile_commands_json, parse_file_line_selector, parse_rust_dwarf_field_projection,
    parse_struct_field_selector,
};
#[cfg(not(target_arch = "wasm32"))]
pub use source_mount::{
    BwrapExecOutput, DEFAULT_BWRAP_PATH, TierBBwrapPlan, TierBRunner, TierBRunnerConfig, find_bwrap,
};
#[cfg(not(target_arch = "wasm32"))]
pub use store_io::FleetIndex;
pub use store_io::{
    DEFAULT_MAX_STORE_BYTES, FACT_STORE_MAGIC, FLEET_MANIFEST_MAGIC, FleetEntryMeta, FleetManifest,
    STORE_FORMAT_VERSION, compute_binary_digest, compute_binary_digest_with_spec,
};
pub use symbex::{
    ConcolicConfig, ConcolicEngine, ConcolicReport, MAX_INTERPROC_CALL_DEPTH, PathSummary,
    SolverStats, SymMem, SymTarget, Witness, promote_finding_with_emu,
};
pub use symbex_live::{
    DEFAULT_MAX_CODE_WINDOW, DEFAULT_MAX_REPLAY_INSNS, LiveConcolicReport, LiveMemSlice,
    LiveSeedState, LiveSymbexConfig, LiveWitness, MAX_SYMBOLIC_MEM_BYTES, ReplayVerification,
    SymbolicMemRange, concolic_from_emu, concolic_from_snapshot, concolic_from_snapshot_func,
};
pub use taint_concolic::{
    ConcretizedSite, DEFAULT_LUT_MIN_DISTINCT_BYTES, DEFAULT_MAX_CONCRETIZED_SITES,
    LutLoadCandidate, TaintConcolicConfig, TaintConcolicReport, TaintSeedSummary, detect_lut_loads,
    extract_taint_seed, taint_concolic_from_emu,
};
pub use value::{Atom, Tuple};
pub use verify::{
    BuildProfile, Counterexample, DiffCaseVerdict, DiffInput, DiffOracleCase, DiffTrace,
    ExternalOracle, GONDELI_ELF_NOTE_NAME, GONDELI_ELF_NOTE_TYPE, MAX_ELF_NOTE_BYTES,
    MAX_MMIO_EVENTS, MmioRecordEvent, MmioRecorder, PinnedSpan, QemuOracleCase, QemuOracleResult,
    RecompProvenance, RelinkPlan, Rung, RungOutcome, RungStatus, TtdParityRun, VerifyRecompReport,
    VerifyReport, decode_gondeli_elf_note, encode_gondeli_elf_note, fail_closed_if_unverified,
    verify_f0, verify_f1, verify_f1_with_threshold, verify_f2, verify_f2_auto,
    verify_f2_with_backend, verify_f3, verify_f4, verify_f4_replay, verify_f5,
};
#[cfg(not(target_arch = "wasm32"))]
pub use verify::{QemuCliOracle, VerifyRecompConfig, VerifyRecompEngine, VerifyRecompInputs};

/// Architecture layer assigned to this crate (`0..=5`).
pub const LAYER: u8 = 4;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-query";

/// Direct internal workspace dependencies of `gndli-query`.
pub const DIRECT_DEPS: &[&str] = &[
    gndli_core::CRATE_NAME,
    gndli_sleigh::CRATE_NAME,
    gndli_lift::CRATE_NAME,
    gndli_ir::CRATE_NAME,
    gndli_decomp::CRATE_NAME,
    gndli_emu::CRATE_NAME,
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
    fn smoke_metadata_gndli_query() {
        assert_eq!(CRATE_NAME, "gndli-query");
        assert_eq!(LAYER, 4);
        assert!(!crate_version().is_empty());
        assert_eq!(DIRECT_DEPS.len(), 6);
        assert!(!gndli_core::CRATE_NAME.is_empty());
        assert!(!gndli_sleigh::CRATE_NAME.is_empty());
        assert!(!gndli_lift::CRATE_NAME.is_empty());
        assert!(!gndli_ir::CRATE_NAME.is_empty());
        assert!(!gndli_decomp::CRATE_NAME.is_empty());
        assert!(!gndli_emu::CRATE_NAME.is_empty());
    }
}
