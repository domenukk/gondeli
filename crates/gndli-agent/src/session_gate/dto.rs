//! Strongly-typed DTO structs for [`crate::session_gate`].

use std::collections::BTreeMap;

use gndli_query::{
    BranchIndSlice, Finding, InferredFlagState, InitArrayRunResult, QueryResult,
    RegSubsetProbeReport, SuperCfgCluster, TaintConcolicReport, WxOepCandidate,
};
use serde::{Deserialize, Serialize};

/// Dynamic `W^X` OEP detection result inside [`DeobfDynProbeDto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WxOepDto {
    /// Candidate original entry points observed executing freshly written pages.
    pub candidates: Vec<WxOepCandidate>,
    /// Final emulator exit label (`EmuExit`).
    pub exit: String,
    /// Total instructions retired during the OEP probe.
    pub insns: u64,
}

/// Strongly-typed 7-stage dynamic/structural deobfuscation probe report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeobfDynProbeDto {
    /// Hex addresses of discovered `.init_array` constructor pointers.
    pub init_array_pointers: Vec<String>,
    /// Execution result from running `.init_array` constructors, if requested.
    pub init_array_overlay: Option<InitArrayRunResult>,
    /// Count of `.eh_frame` FDE entries parsed from ELF sections or segments.
    pub eh_frame_fde_count: usize,
    /// Clustered `.eh_frame` stub ranges.
    pub eh_frame_clusters: Vec<SuperCfgCluster>,
    /// `W^X` OEP detection result when an emulator could be snapped or spawned.
    pub wx_oep: Option<WxOepDto>,
    /// Backward SSA slices of `BRANCHIND` terminators when `func_selector` was provided.
    pub branchind_slices: Option<Vec<BranchIndSlice>>,
    /// Normalized AST/CFG structuring score for `func_selector`, when provided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structuring_score: Option<f64>,
    /// Concolic register-subset probe report (`|S| <= 3`) when `func_selector` was provided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reg_subset_probe: Option<RegSubsetProbeReport>,
    /// Hex address ranges committed back into `ProgramDb` when `commit_overlay` was `true`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub overlay_committed_ranges: Vec<String>,
}

/// Typed `Taint -> Concolic` exploration report with active shadow mode metadata.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaintConcolicDto {
    /// Underlying concolic report fields flattened for wire compatibility.
    #[serde(flatten)]
    pub report: TaintConcolicReport,
    /// Active shadow taint mode name (`"Off"` or `"BitExact"`).
    pub shadow_mode: String,
    /// Informational note when shadow taint mode is disabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Typed result for a fleet-wide CWE scan (`mode = "fleet_cwe_scan"`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FleetCweScanDto {
    /// Mode tag (`"fleet_cwe_scan"`).
    pub mode: String,
    /// Number of indexed targets queried.
    pub target_count: usize,
    /// Per-target CWE findings.
    pub results: BTreeMap<String, Vec<Finding>>,
}

/// Typed result for a fleet-wide GNDQL query (`mode = "fleet_query"`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FleetQueryDto {
    /// Mode tag (`"fleet_query"`).
    pub mode: String,
    /// Number of indexed targets queried.
    pub target_count: usize,
    /// Per-target evaluated relation rows.
    pub results: BTreeMap<String, Vec<QueryResult>>,
}

/// Polymorphic fleet query/scan DTO returned by [`crate::ProjectSession::fleet_query_dir_dto`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FleetDirResultDto {
    /// Fleet-wide CWE scan result.
    CweScan(FleetCweScanDto),
    /// Fleet-wide GNDQL query result.
    Query(FleetQueryDto),
}

/// Summary of a parsed R8/ProGuard mapping inside [`AuditSourcesExtDto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct R8MappingSummaryDto {
    /// Mapping file path.
    pub path: String,
    /// Number of parsed class mappings.
    pub classes: usize,
}

/// Typed result returned by [`crate::ProjectSession::audit_sources_ext_dto`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AuditSourcesExtDto {
    /// Number of mounted source entries in the session registry.
    pub mounted_sources: usize,
    /// Optional R8/ProGuard mapping summary.
    pub r8_mapping: Option<R8MappingSummaryDto>,
    /// Inferred build/config flag hypotheses.
    pub config_flags: BTreeMap<String, InferredFlagState>,
    /// Miscompile audit findings.
    pub miscompile_findings: Vec<Finding>,
    /// Supply-chain audit findings.
    pub supply_chain_findings: Vec<Finding>,
}
