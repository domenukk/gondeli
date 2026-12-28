// SPDX-License-Identifier: MIT OR Apache-2.0
//! Typed request/response DTOs for scoped `G30` source audits (`--scope binary|source|both`)
//! with Tier-A debug-info ingestion, opt-in Tier-B hermetic builds, source-to-binary alignment,
//! struct layout drift checks, and JNI native linking.

use std::path::PathBuf;

use gndli_core::SourceRole;
use gndli_query::{
    AlignmentStatus, BtfTypeRecord, DebugMacroRecord, JniLinkKind, LayoutCheckReport, SourceScope,
    SourceStructLayout, TierAIngestStats,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::AgentError;
use crate::mcp_tools_dto::SourceAuditDto;
use crate::mcp_types::SchemaObject;

/// Visibility scope of a scoped source audit (`--scope binary|source|both`).
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    JsonSchema,
)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum SourceAuditScope {
    /// Binary IR only: the source tree is never read and every source stage is skipped.
    Binary,
    /// Source-mounted entities only: walks sources and ingests Tier-A/Tier-B, skipping every
    /// stage that consults lifted binary IR, `TypeStore`, or binary symbols.
    Source,
    /// Both binary IR and source-mounted overlays (default; preserves legacy behavior).
    #[default]
    Both,
}

impl SourceAuditScope {
    /// Parse a CLI/MCP scope name (`binary`, `source`, or `both`).
    pub fn parse(raw: &str) -> Result<Self, AgentError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "binary" => Ok(Self::Binary),
            "source" => Ok(Self::Source),
            "both" => Ok(Self::Both),
            other => Err(AgentError::InvalidArgument(format!(
                "unknown source audit scope `{other}` (expected binary|source|both)"
            ))),
        }
    }

    /// Map onto the `gndli-query` [`SourceScope`] consulted by registry-aware passes.
    #[must_use]
    pub const fn to_source_scope(self) -> SourceScope {
        match self {
            Self::Binary => SourceScope::Binary,
            Self::Source => SourceScope::Source,
            Self::Both => SourceScope::Both,
        }
    }

    /// Return the canonical lowercase scope name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Binary => "binary",
            Self::Source => "source",
            Self::Both => "both",
        }
    }

    /// Return `true` when source-side stages run (`source` or `both`).
    #[must_use]
    pub const fn includes_source(self) -> bool {
        matches!(self, Self::Source | Self::Both)
    }

    /// Return `true` when binary-dependent stages run (`both` only, since every binary-side
    /// stage of a source audit compares against source-derived inputs).
    #[must_use]
    pub const fn includes_binary_comparison(self) -> bool {
        matches!(self, Self::Both)
    }
}

/// Supplied Go `.gopclntab` record (hex `pc`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GoPclnArg {
    /// Hex (or space-qualified) program counter.
    pub pc: String,
    /// Function name.
    #[serde(default)]
    pub name: String,
    /// Compile-time source file path (resolved through the audit mount's `path_remap`).
    pub file: String,
    /// 1-based source line.
    pub line: u32,
}

/// Supplied DWARF line record (hex `pc`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DwarfLineArg {
    /// Hex (or space-qualified) program counter.
    pub pc: String,
    /// Compile-time source file path (resolved through the audit mount's `path_remap`).
    pub file: String,
    /// 1-based source line.
    pub line: u32,
    /// 1-based source column (`0` when unknown).
    #[serde(default)]
    pub col: u32,
}

/// Supplied Tier-A debug-info bundle merged with DWARF line annotations from the binary.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct TierAInput {
    /// Go `.gopclntab` entries.
    pub go_pclntab: Vec<GoPclnArg>,
    /// DWARF line records.
    pub dwarf_lines: Vec<DwarfLineArg>,
    /// `.debug_macro` records (`name`, `params`, `value`, `file`, `line`).
    #[schemars(with = "Vec<SchemaObject>")]
    pub debug_macros: Vec<DebugMacroRecord>,
    /// Linux `BTF` aggregate records (`id`, `name`, `size_bytes`, `fields`, `is_union`).
    #[schemars(with = "Vec<SchemaObject>")]
    pub btf_types: Vec<BtfTypeRecord>,
    /// `true` when the supplied records were not compiled against the target binary.
    pub unverified_source: bool,
}

impl TierAInput {
    /// Total number of supplied records across all Tier-A categories.
    #[must_use]
    pub fn record_count(&self) -> usize {
        self.go_pclntab
            .len()
            .saturating_add(self.dwarf_lines.len())
            .saturating_add(self.debug_macros.len())
            .saturating_add(self.btf_types.len())
    }
}

/// Java/DEX `native` method declaration for JNI linking.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DexNativeArg {
    /// Fully qualified class name (dot- or slash-separated).
    pub class_name: String,
    /// Java method name.
    pub method_name: String,
    /// JVM method descriptor (e.g. `([BI)Z`).
    pub descriptor: String,
    /// Optional source file label.
    #[serde(default)]
    pub file: Option<String>,
    /// 1-based source line (`0` when unknown).
    #[serde(default)]
    pub line: u32,
    /// Optional provenance role (defaults to the audit role).
    #[serde(default)]
    pub role: Option<String>,
}

/// Dynamic `RegisterNatives` binding (hex `fn_ptr`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RegisteredNativeArg {
    /// Fully qualified class name.
    pub class_name: String,
    /// Java method name.
    pub method_name: String,
    /// JVM method descriptor.
    pub descriptor: String,
    /// Hex (or space-qualified) native entry address.
    pub fn_ptr: String,
}

/// JNI linking inputs (`--jni FILE` / MCP `jni`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct JniLinkInput {
    /// DEX `native` method declarations.
    pub dex_methods: Vec<DexNativeArg>,
    /// `RegisterNatives` bindings discovered in the native library.
    pub registered: Vec<RegisteredNativeArg>,
}

/// Explicit `(file, line) -> function` alignment request (`--align FILE:LINE=FUNC`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SourceAlignArg {
    /// Source file path (resolved through the audit mount's `path_remap`).
    pub file: String,
    /// 1-based source line.
    pub line: u32,
    /// Binary function selector (name or hex address).
    pub func: String,
    /// Force a fail-closed `Inconclusive` verdict for unverified source.
    #[serde(default)]
    pub unverified_source: bool,
}

impl SourceAlignArg {
    /// Parse a CLI `FILE:LINE=FUNC` alignment specification.
    pub fn parse_cli(raw: &str) -> Result<Self, AgentError> {
        let Some((loc, func)) = raw.rsplit_once('=') else {
            return Err(AgentError::InvalidArgument(format!(
                "invalid --align `{raw}` (expected FILE:LINE=FUNC)"
            )));
        };
        let Some((file, line_raw)) = loc.rsplit_once(':') else {
            return Err(AgentError::InvalidArgument(format!(
                "invalid --align `{raw}` (expected FILE:LINE=FUNC)"
            )));
        };
        let line = line_raw.trim().parse::<u32>().map_err(|err| {
            AgentError::InvalidArgument(format!("invalid --align line `{line_raw}`: {err}"))
        })?;
        if file.trim().is_empty() || func.trim().is_empty() || line == 0 {
            return Err(AgentError::InvalidArgument(format!(
                "invalid --align `{raw}` (FILE and FUNC must be non-empty and LINE >= 1)"
            )));
        }
        Ok(Self {
            file: file.trim().to_string(),
            line,
            func: func.trim().to_string(),
            unverified_source: false,
        })
    }
}

/// Opt-in Tier-B hermetic `compile_commands.json` build request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TierBRequest {
    /// Path to the `compile_commands.json` compilation database.
    pub compile_commands: PathBuf,
    /// Explicit opt-in (`--allow-tier-b`); `false` fails closed.
    pub allow_untrusted_build: bool,
}

/// Full request for [`crate::ProjectSession::source_audit_tiers_dto`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceTierRequest {
    /// External source tree root directory.
    pub root: PathBuf,
    /// Provenance role assigned to the audited tree.
    pub role: SourceRole,
    /// Optional single function selector.
    pub func: Option<String>,
    /// Source roles excluded from every stage.
    pub exclude_roles: Vec<SourceRole>,
    /// Ordered `FROM=TO` compile-path remap pairs applied via `SourceMountRegistry::resolve_path`.
    pub path_remap: Vec<(String, String)>,
    /// Visibility scope.
    pub scope: SourceAuditScope,
    /// Optional supplied Tier-A bundle (binary DWARF line annotations are always ingested).
    pub tier_a: Option<TierAInput>,
    /// Supplied source-side struct layouts checked against the binary `TypeStore`.
    pub layouts: Vec<SourceStructLayout>,
    /// Explicit source-to-binary alignment requests.
    pub align: Vec<SourceAlignArg>,
    /// Optional JNI linking inputs.
    pub jni: Option<JniLinkInput>,
    /// Optional opt-in Tier-B build request (denied under `--secure`).
    pub tier_b: Option<TierBRequest>,
}

impl SourceTierRequest {
    /// Construct a default `both`-scoped request auditing `root` as `role`.
    #[must_use]
    pub fn new(root: impl Into<PathBuf>, role: SourceRole) -> Self {
        Self {
            root: root.into(),
            role,
            func: None,
            exclude_roles: Vec::new(),
            path_remap: Vec::new(),
            scope: SourceAuditScope::Both,
            tier_a: None,
            layouts: Vec::new(),
            align: Vec::new(),
            jni: None,
            tier_b: None,
        }
    }
}

/// Pipeline stage of a scoped source audit (reported when skipped by scope).
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SourceTierStage {
    /// Source tree walk and check-hint classification.
    SourceWalk,
    /// Lifted `MidFunc` UB-elision / dead-zeroize / constant-time audit.
    BinaryAudit,
    /// Tier-A debug-info ingestion.
    TierA,
    /// Tier-B hermetic compile.
    TierB,
    /// `SourceToBinaryAligner` alignment.
    Alignment,
    /// `LayoutDriftChecker` struct layout checks.
    LayoutDrift,
    /// JNI native linking.
    JniLink,
}

/// Tier-A ingestion summary.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierAReportDto {
    /// Combined ingestion counters (binary-derived + supplied bundles).
    pub stats: TierAIngestStats,
    /// DWARF line annotations harvested from the loaded binary.
    pub binary_dwarf_records: usize,
    /// Records supplied via `--tier-a` / MCP `tier_a`.
    pub supplied_records: usize,
    /// Distinct program counters indexed in the resulting `SourceSpanIndex`.
    pub indexed_pcs: usize,
    /// Macro definitions in the resulting `MacroCatalog`.
    pub macros: usize,
}

/// Per-entry Tier-B compile outcome.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierBEntryDto {
    /// Translation unit file from `compile_commands.json`.
    pub file: String,
    /// `true` when the sandboxed compile exited `0` without timing out.
    pub ok: bool,
    /// Process exit code (absent when the sandbox could not be started).
    pub exit_code: Option<i32>,
    /// `true` when the compile exceeded its wall-clock budget.
    pub timed_out: bool,
    /// Bounded UTF-8-lossy stderr excerpt.
    pub stderr_excerpt: String,
    /// Fail-closed sandbox/argv error (e.g. missing `bwrap`).
    pub error: Option<String>,
}

/// Tier-B hermetic build summary.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierBReportDto {
    /// Compilation database path.
    pub compile_commands: String,
    /// Total entries parsed from the database.
    pub entries_total: usize,
    /// Entries executed (bounded).
    pub entries_run: usize,
    /// Entries that compiled successfully.
    pub succeeded: usize,
    /// Per-entry outcomes.
    pub entries: Vec<TierBEntryDto>,
    /// Scratch work-directory cleanup failure, if any.
    pub cleanup_error: Option<String>,
}

/// Fail-closed `SourceToBinaryAligner` verdict for one request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlignmentReportDto {
    /// Resolved source file path.
    pub file: String,
    /// 1-based source line.
    pub line: u32,
    /// Requested function selector.
    pub func: String,
    /// Hex function entry address.
    pub entry: String,
    /// Fail-closed alignment status.
    pub status: AlignmentStatus,
    /// Hex matched program counter when verified.
    pub matched_pc: Option<String>,
    /// Human-readable decision reason.
    pub reason: String,
}

/// `LayoutDriftChecker::check_struct` verdict for one source struct.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayoutReportDto {
    /// Struct or typedef name.
    pub name: String,
    /// Fail-closed comparison report.
    #[serde(flatten)]
    pub report: LayoutCheckReport,
}

/// Resolved JNI link (hex `native_addr`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JniLinkDto {
    /// DEX class name.
    pub class_name: String,
    /// DEX method name.
    pub method_name: String,
    /// JVM method descriptor.
    pub descriptor: String,
    /// Hex native entry address.
    pub native_addr: String,
    /// Matching `Java_*` export symbol, if resolved statically.
    pub native_symbol: Option<String>,
    /// Resolution mechanism.
    pub kind: JniLinkKind,
    /// `true` when matched via an ambiguous short export across overloads.
    pub unverified_source: bool,
}

/// Tier/alignment/layout/JNI results of a scoped source audit.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceTierReportDto {
    /// Tier-A ingestion summary (absent when skipped).
    pub tier_a: Option<TierAReportDto>,
    /// Tier-B hermetic build summary (absent unless `--allow-tier-b`).
    pub tier_b: Option<TierBReportDto>,
    /// Alignment verdicts.
    pub alignments: Vec<AlignmentReportDto>,
    /// Layout drift verdicts.
    pub layouts: Vec<LayoutReportDto>,
    /// JNI native links.
    pub jni_links: Vec<JniLinkDto>,
    /// Stages skipped because the active scope excludes them.
    pub skipped_stages: Vec<SourceTierStage>,
}

/// Typed result of [`crate::ProjectSession::source_audit_tiers_dto`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceTierAuditDto {
    /// Active visibility scope.
    pub scope: SourceAuditScope,
    /// Legacy-compatible base audit fields (`root`, `files_scanned`, `findings`, ...).
    #[serde(flatten)]
    pub audit: SourceAuditDto,
    /// Check hints whose source line was linked to a binary PC via (remapped) DWARF lines.
    pub hints_verified: usize,
    /// Tier/alignment/layout/JNI results.
    pub tiers: SourceTierReportDto,
}
