// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strongly-typed `#[derive(Serialize)]` response DTOs for MCP tools.
//!
//! Eliminates all JSON-literal macros and untyped `serde_json::Value`/`Map` construction across
//! `mcp_tools.rs`, `mcp_tools_exec.rs`, `mcp_v2.rs`, and `mcp_v2_ext.rs`.

use std::collections::BTreeMap;

use gndli_decomp::TrivialKind;
use gndli_loader::{
    ArchiveImportStats, BlockDiffReport, MigrationApplyReport, MigrationPlan, PackerInfo,
    StructDriftEntry,
};
use gndli_query::{SolverStats, SourceMountEntry, Witness};
use serde::{Deserialize, Serialize};

use crate::agents::{BaseFindCandidate, LoadCandidate};
use crate::overlay::{DiffMarker, WatchBadge};
use crate::session::{DisasmLine, IsaFeaturesDto, OpSummary, ProjectInfoDto};

/// Response for `load_binary` and `project(action="load")`.
#[derive(Clone, Debug, Serialize)]
pub struct LoadBinaryResponse {
    /// Detected container format.
    pub format: String,
    /// Detected or overridden architecture.
    pub arch: String,
    /// Detected or overridden byte order.
    pub endian: String,
    /// Detected ISA feature profile.
    pub isa_features: IsaFeaturesDto,
    /// Hex base load address.
    pub base_addr: String,
    /// Hex entry-point addresses.
    pub entry_points: Vec<String>,
    /// Mapped segment count.
    pub segments: usize,
    /// Seeded symbol count.
    pub symbols: usize,
    /// Seeded function count.
    pub functions: usize,
    /// Relocation count.
    pub relocations: usize,
    /// Packer detection summary.
    pub packer: PackerInfo,
    /// Loader diagnostic count.
    pub diagnostics: usize,
    /// Committed revision sequence number.
    pub revision: u64,
    /// Lowercase hex 256-bit revision digest.
    pub digest: String,
    /// Whether a SLEIGH ISA was attached.
    pub isa_loaded: bool,
    /// Optional ISA resolution note.
    pub isa_note: Option<String>,
    /// Imported type archives when `type_archives` / `auto_types` ran.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub type_archives: Vec<ArchiveImportStats>,
}

/// Function list entry inside `list_functions`.
#[derive(Clone, Debug, Serialize)]
pub struct FunctionItemDto {
    /// Stable function ID.
    pub id: u64,
    /// Function name.
    pub name: String,
    /// Hex entry address.
    pub entry: String,
    /// Optional function byte size.
    pub size: Option<u64>,
    /// Whether the function is a thunk.
    pub is_thunk: bool,
    /// Whether the function is noreturn.
    pub is_noreturn: bool,
    /// Formatted brief signature, if typed.
    pub signature: Option<String>,
}

/// Symbol list entry inside `list_symbols`.
#[derive(Clone, Debug, Serialize)]
pub struct SymbolItemDto {
    /// Stable symbol ID.
    pub id: u64,
    /// Symbol name.
    pub name: String,
    /// Hex address.
    pub addr: String,
    /// Symbol byte size.
    pub size: u64,
    /// Symbol kind string.
    pub kind: String,
    /// Formatted brief type, if typed.
    #[serde(rename = "type")]
    pub ty: Option<String>,
    /// Provenance kind string.
    pub provenance: String,
}

/// Segment list entry inside `list_segments`.
#[derive(Clone, Debug, Serialize)]
pub struct SegmentItemDto {
    /// Segment name.
    pub name: String,
    /// Numeric address-space ID.
    pub space: u16,
    /// Hex start offset.
    pub start: String,
    /// Hex exclusive end offset.
    pub end: String,
    /// Segment byte length.
    pub size: u64,
    /// Initialized backing byte count.
    pub initialized_len: u64,
    /// Whether trailing bytes zero-fill.
    pub zero_fill: bool,
    /// Permission string (`rwx`).
    pub perms: String,
}

/// Response for `read_bytes`.
#[derive(Clone, Debug, Serialize)]
pub struct ReadBytesResponse {
    /// Hex address read from.
    pub addr: String,
    /// Number of bytes read.
    pub len: usize,
    /// Lowercase hex dump.
    pub hex: String,
    /// Printable ASCII preview.
    pub ascii: String,
}

/// Response for `disasm`.
#[derive(Clone, Debug, Serialize)]
pub struct DisasmResponse {
    /// Number of decoded instructions.
    pub count: usize,
    /// Ordered decoded instruction lines.
    pub instructions: Vec<DisasmLine>,
}

/// Compact decompiler quality metrics inside `decompile` responses.
#[derive(Clone, Debug, Serialize)]
pub struct DecompMetricsDto {
    /// Emitted line count.
    pub loc: u32,
    /// Emitted `goto` count.
    pub goto_count: u32,
    /// Cyclomatic complexity.
    pub cyclomatic_complexity: u32,
    /// Emitted cast count.
    pub cast_count: u32,
    /// Optional synthetic `void*` deref count (full single-fn mode).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub void_ptr_deref_count: Option<u32>,
    /// Optional spurious ABI temp ratio (full single-fn mode).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spurious_abi_temp_ratio: Option<f64>,
    /// Optional empty-collapse indicator (full single-fn mode).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub collapsed_empty: Option<bool>,
}

/// Slice metadata for block-aligned decompiler slicing.
#[derive(Clone, Debug, Serialize)]
pub struct DecompSliceMetaDto {
    /// 0-based slice index.
    pub index: usize,
    /// Hex starting block address.
    pub start_addr: String,
    /// Block IDs included in this slice.
    pub blocks: Vec<u64>,
    /// Total instruction bytes in this slice.
    pub total_bytes: u64,
    /// Total IR ops in this slice.
    pub total_ops: usize,
    /// External outgoing block IDs.
    pub external_out_edges: Vec<u64>,
    /// Whether a single block exceeded the slice budget.
    pub exceeds_single_block_budget: bool,
}

/// Compact `[line, hex_addr]` source-map span entry.
#[derive(Clone, Debug, Serialize)]
pub struct SourceMapPair(pub u32, pub String);

/// Single-function response for `decompile` / `decomp`.
#[derive(Clone, Debug, Serialize)]
pub struct DecompileSingleResponse {
    /// Function name.
    pub func: String,
    /// Hex entry address.
    pub entry: String,
    /// Output format (`"c"` or `"rs"`).
    pub format: String,
    /// Trivial-function classification.
    pub trivial_kind: TrivialKind,
    /// Decompiled source text.
    pub code: String,
    /// Quality metrics.
    pub metrics: DecompMetricsDto,
    /// Compact `[line, addr]` source map spans.
    pub source_map: Vec<SourceMapPair>,
    /// Total slice count when slicing was requested.
    pub slice_count: Option<usize>,
    /// Selected slice metadata when `slice_index` was requested.
    pub slice: Option<DecompSliceMetaDto>,
    /// Always `false` before budget truncation.
    pub truncated: bool,
}

/// Item inside `decompile(func="all")` wavefront response.
#[derive(Clone, Debug, Serialize)]
pub struct DecompileAllItemDto {
    /// Function name.
    pub func: String,
    /// Hex entry address.
    pub entry: String,
    /// Trivial-function classification.
    pub trivial_kind: TrivialKind,
    /// Decompiled source text.
    pub code: String,
    /// Compact quality metrics.
    pub metrics: DecompMetricsDto,
}

/// Response for `decompile(func="all")`.
#[derive(Clone, Debug, Serialize)]
pub struct DecompileAllResponse {
    /// Always `true`.
    pub batch: bool,
    /// Output format (`"c"` or `"rs"`).
    pub format: String,
    /// Whether CRT/thunk functions were included.
    pub include_crt: bool,
    /// Number of returned functions.
    pub returned: usize,
    /// Ordered function items.
    pub items: Vec<DecompileAllItemDto>,
    /// Always `false` before budget truncation.
    pub truncated: bool,
}

/// Comment entry inside [`OverlayLineDto`].
#[derive(Clone, Debug, Serialize)]
pub struct OverlayCommentDto {
    /// Hex address.
    pub addr: String,
    /// Annotation key.
    pub key: String,
    /// Annotation text.
    pub text: String,
    /// Provenance kind string.
    pub provenance: String,
}

/// Finding entry inside [`OverlayLineDto`].
#[derive(Clone, Debug, Serialize)]
pub struct OverlayFindingDto {
    /// Finding ID.
    pub id: String,
    /// Rule ID.
    pub rule_id: String,
    /// Optional CWE identifier.
    pub cwe: Option<String>,
    /// Severity label.
    pub severity: String,
    /// Fidelity tag.
    pub fidelity: String,
    /// Human-readable message.
    pub message: String,
}

/// Single line inside `source_overlay`.
#[derive(Clone, Debug, Serialize)]
pub struct OverlayLineDto {
    /// 1-based line number.
    pub line: u32,
    /// Source text on this line.
    pub text: String,
    /// Mapped hex addresses.
    pub addrs: Vec<String>,
    /// TTD hit counts on this line.
    pub ttd_hits: u64,
    /// Findings anchored on this line.
    pub findings: Vec<OverlayFindingDto>,
    /// Comments anchored on this line.
    pub comments: Vec<OverlayCommentDto>,
    /// Optional diff marker.
    pub diff_marker: Option<DiffMarker>,
    /// Attached watch badges.
    pub watch_badges: Vec<WatchBadge>,
    /// Attached TTD register snapshots.
    pub ttd_regs: BTreeMap<String, String>,
}

/// Line query echo inside [`SourceOverlayLineResponse`].
#[derive(Clone, Debug, Serialize)]
pub struct OverlayLineQueryDto {
    /// Queried 1-based line number.
    pub line: u32,
}

/// Address query echo inside [`SourceOverlayAddrResponse`].
#[derive(Clone, Debug, Serialize)]
pub struct OverlayAddrQueryDto {
    /// Queried hex address.
    pub addr: String,
}

/// Response for `source_overlay(line=...)`.
#[derive(Clone, Debug, Serialize)]
pub struct SourceOverlayLineResponse {
    /// Function name.
    pub func: String,
    /// Hex entry address.
    pub entry: String,
    /// Echoed query.
    pub query: OverlayLineQueryDto,
    /// Matched overlay line.
    pub line: OverlayLineDto,
}

/// Response for `source_overlay(addr=...)`.
#[derive(Clone, Debug, Serialize)]
pub struct SourceOverlayAddrResponse {
    /// Function name.
    pub func: String,
    /// Hex entry address.
    pub entry: String,
    /// Echoed query.
    pub query: OverlayAddrQueryDto,
    /// Matching 1-based line numbers.
    pub matching_lines: Vec<u32>,
    /// Matching overlay line entries.
    pub lines: Vec<OverlayLineDto>,
}

/// Full response for `source_overlay`.
#[derive(Clone, Debug, Serialize)]
pub struct SourceOverlayFullResponse {
    /// Function name.
    pub func: String,
    /// Hex entry address.
    pub entry: String,
    /// Total line count.
    pub line_count: usize,
    /// Ordered overlay lines.
    pub lines: Vec<OverlayLineDto>,
    /// Reverse hex-address -> line numbers map.
    pub addr_to_lines: BTreeMap<String, Vec<u32>>,
    /// Always `false` before budget truncation.
    pub truncated: bool,
}

/// Relation result block inside [`RunGndqlResponse`].
#[derive(Clone, Debug, Serialize)]
pub struct GndqlResultDto {
    /// Column names.
    pub columns: Vec<String>,
    /// Row count.
    pub row_count: usize,
    /// Stringified atom rows.
    pub rows: Vec<Vec<String>>,
}

/// Response for `run_gndql`.
#[derive(Clone, Debug, Serialize)]
pub struct RunGndqlResponse {
    /// Fixpoint iterations executed.
    pub iterations: usize,
    /// Total facts derived.
    pub facts_derived: usize,
    /// Evaluated strata count.
    pub strata: usize,
    /// Ordered query results.
    pub results: Vec<GndqlResultDto>,
    /// Always `false` before budget truncation.
    pub truncated: bool,
}

/// Single finding item inside [`CweScanResponse`].
#[derive(Clone, Debug, Serialize)]
pub struct CweFindingItemDto {
    /// Stable finding ID.
    pub id: String,
    /// Rule identifier.
    pub rule_id: String,
    /// Optional CWE identifier.
    pub cwe: Option<String>,
    /// Short title.
    pub title: String,
    /// Severity string.
    pub severity: String,
    /// Fidelity tag (`F0`..`F3`).
    pub fidelity: String,
    /// Hex function address.
    pub func_addr: String,
    /// Hex finding site address.
    pub site_addr: String,
    /// Human-readable message.
    pub message: String,
    /// Supporting evidence lines.
    pub evidence: Vec<String>,
    /// Concrete oracle promotion reason, when `promote_f3` ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oracle_reason: Option<String>,
    /// Number of dynamic probes executed for promotion.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probes_run: Option<usize>,
    /// Concrete promotion witness payload.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub witness: Option<Witness>,
    /// Ungrounded identifiers when `ground_identifiers` was enabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ungrounded_identifiers: Option<Vec<String>>,
}

/// Response for `cwe_scan`.
#[derive(Clone, Debug, Serialize)]
pub struct CweScanResponse {
    /// Whether F1->F3 promotion ran.
    pub promote_f3: bool,
    /// Whether Z3 was selected.
    pub use_z3: bool,
    /// Active SMT solver name (`"none"`, `"pure-rust"`, `"z3"`, `"bitwuzla"`).
    pub solver: &'static str,
    /// Whether deduplication ran.
    pub dedup: bool,
    /// Number of dropped duplicate findings.
    pub dedup_dropped: usize,
    /// Paginated finding items.
    pub items: Vec<CweFindingItemDto>,
    /// Total findings before pagination.
    pub total: usize,
    /// Next pagination cursor.
    pub next_cursor: Option<String>,
    /// Whether more pages remain.
    pub truncated: bool,
}

/// Witness item inside [`SymbexReachResponse`].
#[derive(Clone, Debug, Serialize)]
pub struct SymbexWitnessDto {
    /// Concrete model (`var -> 0x...`).
    pub model: BTreeMap<String, String>,
    /// Block IDs along the witness path.
    pub path_blocks: Vec<u64>,
    /// Number of path constraints collected.
    pub path_constraints: usize,
}

/// Response for `symbex_reach`.
#[derive(Clone, Debug, Serialize)]
pub struct SymbexReachResponse {
    /// Paths explored.
    pub paths_explored: usize,
    /// Whether exploration hit budget.
    pub budget_exhausted: bool,
    /// Optional exhaustion reason.
    pub exhausted_reason: Option<String>,
    /// Witness count.
    pub witness_count: usize,
    /// Concrete witnesses.
    pub witnesses: Vec<SymbexWitnessDto>,
    /// Solver telemetry.
    pub solver_stats: SolverStats,
}

/// Rung outcome item inside [`VerifyRungsResponse`].
#[derive(Clone, Debug, Serialize)]
pub struct VerifyRungOutcomeDto {
    /// Rung label (`F0`, `F1`, ...).
    pub rung: String,
    /// Status string (`Pass`, `Fail`, `Inconclusive`).
    pub status: &'static str,
    /// Whether verified.
    pub verified: bool,
    /// Detail or failure reason.
    pub detail: String,
    /// Optional score in basis points.
    pub score_bps: Option<u16>,
}

/// Response for `verify_rungs`.
#[derive(Clone, Debug, Serialize)]
pub struct VerifyRungsResponse {
    /// Program revision sequence.
    pub revision: u64,
    /// Verified subject label.
    pub subject: String,
    /// Highest passed rung, if any.
    pub highest_passed: Option<String>,
    /// Hex report digest.
    pub digest: String,
    /// Ordered rung outcomes.
    pub outcomes: Vec<VerifyRungOutcomeDto>,
}

/// Response for `symbiosis_commit`.
#[derive(Clone, Debug, Serialize)]
pub struct SymbiosisCommitResponse {
    /// Committed revision sequence.
    pub revision: u64,
    /// Hex revision digest.
    pub digest: String,
    /// SMC pages committed.
    pub smc_pages: usize,
    /// Indirect edges committed.
    pub indirect_edges: usize,
    /// Executed block ranges observed.
    pub executed_ranges: usize,
}

/// F0 accounting summary embedded in `export_c` and `export_rs`.
#[derive(Clone, Debug, Serialize)]
pub struct ExportF0SummaryDto {
    /// Total accounted entries.
    pub total: usize,
    /// Exported function count.
    pub exported: usize,
    /// Exempt CRT/thunk count.
    pub exempt: usize,
}

/// Response for read-only `export_c`.
#[derive(Clone, Debug, Serialize)]
pub struct ExportCResponse {
    /// Always `true` (anti-gaming invariant).
    pub read_only: bool,
    /// Header byte length.
    pub header_bytes: usize,
    /// Source byte length.
    pub source_bytes: usize,
    /// BLAKE3 digest of `.h` header.
    pub header_digest: String,
    /// BLAKE3 digest of `.c` source.
    pub source_digest: String,
    /// Optional `.h` text.
    pub header: Option<String>,
    /// Optional `.c` text.
    pub source: Option<String>,
    /// Honest F0 accounting summary.
    pub f0: ExportF0SummaryDto,
    /// Always `false` before budget truncation.
    pub truncated: bool,
}

/// Response for read-only `export_rs`.
#[derive(Clone, Debug, Serialize)]
pub struct ExportRsResponse {
    /// Always `true` (anti-gaming invariant).
    pub read_only: bool,
    /// Rust edition string (`"2024"`).
    pub edition: &'static str,
    /// Source byte length.
    pub source_bytes: usize,
    /// BLAKE3 digest of `.rs` source.
    pub source_digest: String,
    /// Optional `.rs` source text.
    pub source: Option<String>,
    /// Honest F0 accounting summary.
    pub f0: ExportF0SummaryDto,
    /// Always `false` before budget truncation.
    pub truncated: bool,
}

/// Function item inside [`WavefrontNextResponse`].
#[derive(Clone, Debug, Serialize)]
pub struct WavefrontItemDto {
    /// Function ID.
    pub func_id: u64,
    /// Hex entry address.
    pub entry: String,
    /// Function name.
    pub name: String,
    /// Estimated byte size.
    pub estimated_bytes: usize,
    /// Tarjan SCC index.
    pub scc_index: usize,
}

/// Response for `wavefront_next`.
#[derive(Clone, Debug, Serialize)]
pub struct WavefrontNextResponse {
    /// `true` when no pending functions remain.
    pub done: bool,
    /// Lease token when `done == false`.
    pub token: Option<String>,
    /// Claimed SCC indices.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub scc_indices: Vec<usize>,
    /// Estimated byte total.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_bytes: Option<usize>,
    /// Trivial functions skipped.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trivial_skipped: Option<usize>,
    /// Remaining pending function count.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remaining_pending: Option<usize>,
    /// Claimed function items.
    pub items: Vec<WavefrontItemDto>,
}

/// Response for `wavefront_complete`.
#[derive(Clone, Debug, Serialize)]
pub struct WavefrontCompleteResponse {
    /// Lease token completed/released.
    pub token: String,
    /// Whether lease was released without completion.
    pub released: bool,
    /// Number of functions updated.
    pub count: usize,
}

/// Response for `loader_agent_analyze`.
#[derive(Clone, Debug, Serialize)]
pub struct LoaderAgentResponse {
    /// Input payload byte length.
    pub input_bytes: usize,
    /// Ranked candidate count.
    pub count: usize,
    /// Ranked load candidates.
    pub candidates: Vec<LoadCandidate>,
    /// Page-remainder base-address hypotheses.
    pub base_find: Vec<BaseFindCandidate>,
}

/// Response for `batch_mutate` / `mutate(action="batch")`.
#[derive(Clone, Debug, Serialize)]
pub struct BatchMutateResponse {
    /// Committed revision sequence.
    pub revision: u64,
    /// Lowercase hex 256-bit revision digest.
    pub digest: String,
    /// Count of applied operations.
    pub applied: usize,
    /// Ordered per-operation summaries.
    pub summaries: Vec<OpSummary>,
}

/// Response for `project(action="info")` extending [`ProjectInfoDto`] with workspace metadata.
#[derive(Clone, Debug, Serialize)]
pub struct ProjectInfoWorkspaceResponse {
    /// Flattened core project info fields.
    #[serde(flatten)]
    pub info: ProjectInfoDto,
    /// Active workspace target session ID.
    pub active_target: String,
    /// Sorted list of all workspace target IDs.
    pub targets: Vec<String>,
    /// Present when packed lift cache is active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub packed_lift_cache: Option<bool>,
    /// Packed lift cache stats when active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lift_cache_stats: Option<gndli_lift::LiftStats>,
}

/// Response for `project(action="save_lift_cache")`.
#[derive(Clone, Debug, Serialize)]
pub struct SaveLiftCacheResponse {
    /// Number of dirty shards written.
    pub saved_shards: usize,
    /// Whether packed lift cache is active.
    pub active: bool,
}

/// Response for `project(action="list_targets"|"create_target"|"switch_target"|"remove_target")`.
#[derive(Clone, Debug, Serialize)]
pub struct ProjectTargetsResponse {
    /// Created target ID when `action="create_target"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created: Option<String>,
    /// Removed target ID when `action="remove_target"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub removed: Option<String>,
    /// Active target ID.
    pub active: String,
    /// Sorted workspace target IDs.
    pub targets: Vec<String>,
    /// Total target count when `action="list_targets"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub count: Option<usize>,
}

/// Response for `emu(action="drcov")`.
#[derive(Clone, Debug, Serialize)]
pub struct EmuDrcovResponse {
    /// Format identifier (`"drcov_v2"`).
    pub format: &'static str,
    /// Executed block count.
    pub block_count: usize,
    /// `[hex_start, byte_len]` pairs.
    pub blocks: Vec<DrcovBlockEntry>,
}

/// Single `[hex_start, len]` block entry inside [`EmuDrcovResponse`].
#[derive(Clone, Debug, Serialize)]
pub struct DrcovBlockEntry(pub String, pub u64);

/// Response for `source.mount`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceMountDto {
    /// Registered mount entry.
    pub mounted: SourceMountEntry,
    /// Total registered mount count.
    pub count: usize,
}

/// Response for `source.unmount`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceUnmountDto {
    /// Removed mount ID.
    pub unmounted: String,
    /// Remaining mount count.
    pub count: usize,
}

/// Response for `source.list`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceMountListDto {
    /// Active scope name (`"binary"`, `"source"`, `"both"`).
    pub scope: String,
    /// Visible mount count.
    pub count: usize,
    /// Visible mount entries.
    pub mounts: Vec<SourceMountEntry>,
}

/// Finding entry inside [`SourceAuditDto`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceAuditFindingDto {
    /// Finding ID.
    pub id: String,
    /// Rule ID.
    pub rule_id: String,
    /// Optional CWE identifier.
    pub cwe: Option<String>,
    /// Severity string.
    pub severity: String,
    /// Fidelity tag.
    pub fidelity: String,
    /// Hex site address.
    pub site_addr: String,
    /// Human-readable message.
    pub message: String,
}

/// Strongly-typed response for `ProjectSession::audit_sources_with_remap_dto` / `source.audit`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceAuditDto {
    /// Audited source root path.
    pub root: String,
    /// Source files scanned.
    pub files_scanned: usize,
    /// Source check hints collected.
    pub hints_collected: usize,
    /// Binary functions audited.
    pub functions_audited: usize,
    /// Total finding count.
    pub finding_count: usize,
    /// Audit findings.
    pub findings: Vec<SourceAuditFindingDto>,
}

/// Response for `diff(action="migrate")`.
#[derive(Clone, Debug, Serialize)]
pub struct DiffMigrateResponse {
    /// Always `"migrate"`.
    pub action: &'static str,
    /// Always `"bsim"`.
    pub mode: &'static str,
    /// Source target label.
    pub target_a: String,
    /// Destination target label.
    pub target_b: String,
    /// Whether executed as dry run.
    pub dry_run: bool,
    /// Overall similarity in basis points.
    pub similarity_bps: u16,
    /// Struct layout drift entries.
    pub struct_drifts: Vec<StructDriftEntry>,
    /// Invariant struct count.
    pub invariant_struct_count: usize,
    /// Migration plan.
    pub plan: MigrationPlan,
    /// Applied migration report (`None` when `dry_run == true`).
    pub applied: Option<MigrationApplyReport>,
    /// Lifted basic-block span mapping summary (`None` when `dry_run == true`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block_mapping: Option<crate::session_diff_fid::MigrationBlockMapDto>,
    /// FID library demarcation summary (present when `fid_db` was supplied).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fid: Option<crate::session_diff_fid::FidDiffSummaryDto>,
}

/// Response for `diff(action="diff_blocks")`.
#[derive(Clone, Debug, Serialize)]
pub struct DiffBlocksResponse {
    /// Always `"diff_blocks"`.
    pub action: &'static str,
    /// Target A label.
    pub target_a: String,
    /// Target B label.
    pub target_b: String,
    /// Function A selector.
    pub func_a: String,
    /// Function B selector.
    pub func_b: String,
    /// Block count in A.
    pub blocks_a: usize,
    /// Block count in B.
    pub blocks_b: usize,
    /// 18-stage basic-block diff report.
    pub report: BlockDiffReport,
}

/// Matched function entry inside [`DiffBsimResponse`].
#[derive(Clone, Debug, Serialize)]
pub struct DiffBsimMatchDto {
    /// Hex address in A.
    pub addr_a: String,
    /// Function name in A.
    pub name_a: String,
    /// Hex address in B.
    pub addr_b: String,
    /// Function name in B.
    pub name_b: String,
    /// Cascade stage label.
    pub stage: String,
    /// Match confidence in basis points.
    pub confidence_bps: u16,
}

/// Response for `diff(mode="bsim")`.
#[derive(Clone, Debug, Serialize)]
pub struct DiffBsimResponse {
    /// Always `"bsim"`.
    pub mode: &'static str,
    /// Target A label.
    pub target_a: String,
    /// Target B label.
    pub target_b: String,
    /// Overall similarity in basis points.
    pub similarity_bps: u16,
    /// Matched function count.
    pub matched_count: usize,
    /// Unmatched count in A.
    pub unmatched_a_count: usize,
    /// Unmatched count in B.
    pub unmatched_b_count: usize,
    /// Invariant struct count.
    pub invariant_struct_count: usize,
    /// Drifted structs.
    pub struct_drifts: Vec<StructDriftEntry>,
    /// Matched function pairs.
    pub matched: Vec<DiffBsimMatchDto>,
    /// FID library demarcation summary (present when `fid_db` was supplied).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fid: Option<crate::session_diff_fid::FidDiffSummaryDto>,
}

/// Matched function entry inside [`DiffFastResponse`].
#[derive(Clone, Debug, Serialize)]
pub struct DiffFastMatchDto {
    /// Hex address in A.
    pub addr_a: String,
    /// Function name in A.
    pub name_a: String,
    /// Hex address in B.
    pub addr_b: String,
    /// Function name in B.
    pub name_b: String,
    /// Match kind label.
    pub kind: String,
    /// Match confidence in basis points.
    pub confidence_bps: u16,
}

/// Response for `diff(mode="fast")`.
#[derive(Clone, Debug, Serialize)]
pub struct DiffFastResponse {
    /// Always `"fast"`.
    pub mode: &'static str,
    /// Target A label.
    pub target_a: String,
    /// Target B label.
    pub target_b: String,
    /// Overall similarity in basis points.
    pub similarity_bps: u16,
    /// Matched function count.
    pub matched_count: usize,
    /// Unmatched count in A.
    pub unmatched_a_count: usize,
    /// Unmatched count in B.
    pub unmatched_b_count: usize,
    /// Matched function pairs.
    pub matched: Vec<DiffFastMatchDto>,
    /// FID library demarcation summary (present when `fid_db` was supplied).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fid: Option<crate::session_diff_fid::FidDiffSummaryDto>,
}

/// Response for `query(action="api_hash")`.
#[derive(Clone, Debug, Serialize)]
pub struct ApiHashResponse {
    /// Algorithm string.
    pub algo: String,
    /// Hex 32-bit hash value.
    pub hash: String,
    /// Resolved API symbol matches.
    pub matches: Vec<&'static str>,
}

/// Single control-flow tail sequence item inside [`RopScanResponse`].
#[derive(Clone, Debug, Serialize)]
pub struct RopGadgetItemDto {
    /// Hex virtual address of the gadget start.
    pub addr: String,
    /// Terminator classification (`rop`, `jop`, or `syscall`).
    pub kind: gndli_loader::GadgetKind,
    /// Short mnemonic for the terminating tail instruction.
    pub tail_mnemonic: String,
    /// Lowercase hex encoding of the gadget bytes.
    pub bytes_hex: String,
    /// Byte offset inside the gadget where the terminating tail begins.
    pub tail_offset: usize,
    /// Lightweight human-readable summary of prefix + tail bytes.
    pub disassembly_hint: String,
}

/// Response for `query(action="rop")`.
#[derive(Clone, Debug, Serialize)]
pub struct RopScanResponse {
    /// Canonical scanned architecture name (`x86_64`, `aarch64`, `riscv32`, or `riscv64`).
    pub arch: &'static str,
    /// Whether scanning was restricted to `EXECUTE` segments.
    pub executable_only: bool,
    /// Prefix byte window scanned ahead of each tail instruction.
    pub max_prefix_bytes: usize,
    /// Number of gadgets returned.
    pub count: usize,
    /// Discovered gadgets in deterministic order.
    pub gadgets: Vec<RopGadgetItemDto>,
}

/// Single cryptographic constant signature match inside [`CryptoScanResponse`].
#[derive(Clone, Debug, Serialize)]
pub struct CryptoHitItemDto {
    /// Hex virtual address of the matched constant.
    pub addr: String,
    /// Matched cryptographic primitive.
    pub algo: gndli_loader::CryptoAlgo,
    /// Human-readable constant label.
    pub name: String,
    /// Matched byte order (`little` or `big`).
    pub endian: String,
    /// Matched signature byte length.
    pub len: usize,
}

/// Response for `query(action="crypto_scan")`.
#[derive(Clone, Debug, Serialize)]
pub struct CryptoScanResponse {
    /// Whether scanning was restricted to `EXECUTE` segments.
    pub executable_only: bool,
    /// Number of constant signatures matched.
    pub count: usize,
    /// Matched cryptographic constants in deterministic order.
    pub hits: Vec<CryptoHitItemDto>,
}
