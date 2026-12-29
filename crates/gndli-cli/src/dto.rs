// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strongly-typed JSON response envelopes for `gndli-cli` subcommands.

#![forbid(unsafe_code)]

#[cfg(feature = "lua")]
use gndli_agent::LuaRunReport;
use gndli_agent::gndli_sleigh::{DisasmDetail, PcodeInst};
use gndli_agent::gndli_system::sys_sanitizers::SysSanitizerReport;
use gndli_agent::{
    DisasmLine, EmuRunSummary, SourceMountEntry, SysBootSummary, session_gate::AuditSourcesExtDto,
    session_ir::LtraceEntryDto,
};
use gndli_loader::StructDriftEntry;
use serde::{Deserialize, Serialize};

/// Pattern match entry reported by `gndli info --scan-pattern`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatternMatchDto {
    /// Zero-based index into `--scan-pattern` arguments.
    pub pattern_index: usize,
    /// Original pattern specification string.
    pub pattern: String,
    /// Matched address or file offset in hex (`0x...`).
    pub addr: String,
    /// Matched byte length.
    pub len: usize,
}

/// Typed BSim function match record for `gndli diff --mode bsim --json`.
#[derive(Clone, Debug, Serialize)]
pub struct BsimDiffMatchDto {
    pub addr_a: String,
    pub name_a: String,
    pub addr_b: String,
    pub name_b: String,
    pub stage: String,
    pub confidence_bps: u16,
}

/// Typed JSON output for `gndli diff --mode bsim --json`.
#[derive(Clone, Debug, Serialize)]
pub struct BsimDiffOutput<'a> {
    pub mode: &'static str,
    pub bin_a: String,
    pub bin_b: String,
    pub similarity_bps: u16,
    pub matched_count: usize,
    pub unmatched_a_count: usize,
    pub unmatched_b_count: usize,
    pub invariant_struct_count: usize,
    pub struct_drifts: &'a [StructDriftEntry],
    pub matched: Vec<BsimDiffMatchDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fid: Option<gndli_agent::FidDiffSummaryDto>,
}

/// Typed JSON output for `gndli disasm` over a loaded binary.
#[derive(Clone, Debug, Serialize)]
pub struct DisasmBinaryOutput<'a> {
    pub binary: String,
    pub count: usize,
    pub instructions: &'a [DisasmLine],
}

/// Single instruction entry returned by `gndli disasm --hex` / `--stdin` via `Disassembler`.
#[derive(Clone, Debug, Serialize)]
pub struct DisasmRawInsnDto {
    pub addr: String,
    pub bytes: String,
    pub len: u8,
    pub mnemonic: String,
    pub operands: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<DisasmDetail>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pcode: Option<Vec<PcodeInst>>,
}

/// Typed JSON output for `gndli disasm --hex` / `--stdin`.
#[derive(Clone, Debug, Serialize)]
pub struct DisasmHexOutput {
    pub arch: String,
    pub addr: String,
    pub hex: String,
    pub syntax: &'static str,
    pub count: usize,
    pub instructions: Vec<DisasmRawInsnDto>,
}

/// Typed decompiler metrics block inside [`DecompileFuncOutput`].
#[derive(Clone, Copy, Debug, Serialize)]
pub struct DecompileMetricsDto {
    pub loc: u32,
    pub goto_count: u32,
    pub cyclomatic_complexity: u32,
    pub cast_count: u32,
    pub void_ptr_deref_count: u32,
    pub spurious_abi_temp_ratio: f64,
    pub collapsed_empty: bool,
}

/// Line-to-address span serialized as `[line, "0x..."]` for wire compatibility.
#[derive(Clone, Debug, Serialize)]
pub struct SourceMapEntryDto(pub u32, pub String);

/// Typed JSON output for a single decompiled function.
#[derive(Clone, Debug, Serialize)]
pub struct DecompileFuncOutput<'a, T: Serialize> {
    pub func: &'a str,
    pub entry: String,
    pub format: &'static str,
    pub trivial_kind: T,
    pub code: &'a str,
    pub metrics: DecompileMetricsDto,
    pub source_map: Vec<SourceMapEntryDto>,
}

/// Typed JSON entry for a decompiled function owned inside a batch array.
#[derive(Clone, Debug, Serialize)]
pub struct DecompileFuncOwnedDto<T: Serialize> {
    pub func: String,
    pub entry: String,
    pub format: &'static str,
    pub trivial_kind: T,
    pub code: String,
    pub metrics: DecompileMetricsDto,
    pub source_map: Vec<SourceMapEntryDto>,
}

/// Per-function error record for `decompile --func all` and `ir --func all`.
#[derive(Clone, Debug, Serialize)]
pub struct FuncErrorDto {
    pub func: String,
    pub entry: String,
    pub error: String,
}

/// Typed JSON output for `gndli decompile --func all`.
#[derive(Clone, Debug, Serialize)]
pub struct DecompileAllOutput<T: Serialize> {
    pub binary: String,
    pub format: &'static str,
    pub functions: Vec<DecompileFuncOwnedDto<T>>,
    pub errors: Vec<FuncErrorDto>,
}

/// F0 accounting summary embedded in C/Rust export responses.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct ExportF0Dto {
    pub total: usize,
    pub exported: usize,
    pub exempt: usize,
}

/// Typed JSON output for `gndli decompile --format export-c --out DIR`.
#[derive(Clone, Debug, Serialize)]
pub struct ExportCFilesOutput {
    pub header_path: String,
    pub source_path: String,
    pub header_bytes: usize,
    pub source_bytes: usize,
    pub header_digest: String,
    pub source_digest: String,
    pub f0: ExportF0Dto,
}

/// Typed JSON output for `gndli decompile --format export-c` (inline preview).
#[derive(Clone, Debug, Serialize)]
pub struct ExportCInlineOutput<'a> {
    pub header_bytes: usize,
    pub source_bytes: usize,
    pub header_digest: String,
    pub source_digest: String,
    pub header: &'a str,
    pub source: &'a str,
    pub f0: ExportF0Dto,
}

/// Typed JSON output for `gndli decompile --format export-rs --out DIR`.
#[derive(Clone, Debug, Serialize)]
pub struct ExportRsFilesOutput {
    pub edition: &'static str,
    pub source_path: String,
    pub source_bytes: usize,
    pub source_digest: String,
    pub f0: ExportF0Dto,
}

/// Typed JSON output for `gndli decompile --format export-rs` (inline preview).
#[derive(Clone, Debug, Serialize)]
pub struct ExportRsInlineOutput<'a> {
    pub edition: &'static str,
    pub source_bytes: usize,
    pub source_digest: String,
    pub source: &'a str,
    pub f0: ExportF0Dto,
}

/// Half-open basic-block range serialized as `["0xstart", "0xend"]`.
#[derive(Clone, Debug, Serialize)]
pub struct HexRangePairDto(pub String, pub String);

/// Typed JSON output for `gndli emu --json`.
#[derive(Clone, Debug, Serialize)]
pub struct EmuJsonOutput<'a> {
    #[serde(flatten)]
    pub summary: &'a EmuRunSummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drcov_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drcov_blocks: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub executed_blocks: Option<Vec<HexRangePairDto>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ltrace: Option<Vec<LtraceEntryDto>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frontiers: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attack_mode: Option<&'a str>,
    #[cfg(feature = "lua")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lua: Option<&'a LuaRunReport>,
}

/// Typed JSON output for `gndli sys --json`.
#[derive(Clone, Debug, Serialize)]
pub struct SysJsonOutput<'a> {
    #[serde(flatten)]
    pub summary: &'a SysBootSummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workbench_ws: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workbench_ui: Option<&'a str>,
    #[cfg(feature = "lua")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lua: Option<&'a LuaRunReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sanitizers: Option<&'a SysSanitizerReport>,
}

/// Typed stderr startup message for `gndli sys --workbench-ws --json`.
#[derive(Clone, Debug, Serialize)]
pub struct WorkbenchListeningDto<'a> {
    pub status: &'static str,
    pub workbench_ws: &'a str,
    pub workbench_ui: &'a str,
}

/// Typed JSON output for GDB RSP server startup.
#[derive(Clone, Debug, Serialize)]
pub struct GdbListeningDto {
    pub status: &'static str,
    pub protocol: &'static str,
    pub bind: String,
    pub loopback: bool,
}

/// Typed finding item emitted by `gndli query --cwe-scan --json`.
#[derive(Clone, Debug, Serialize)]
pub struct QueryFindingDto<R: Serialize, W: Serialize> {
    pub id: String,
    pub rule_id: String,
    pub cwe: Option<String>,
    pub title: String,
    pub severity: String,
    pub fidelity: String,
    pub func_addr: String,
    pub site_addr: String,
    pub message: String,
    pub evidence: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oracle_reason: Option<R>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probes_run: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub witness: Option<W>,
}

/// Typed JSON output for `gndli query --cwe-scan --json`.
#[derive(Clone, Debug, Serialize)]
pub struct CweScanOutput<R: Serialize, W: Serialize> {
    pub binary: String,
    pub promote_f3: bool,
    pub z3_requested: bool,
    pub total: usize,
    pub findings: Vec<QueryFindingDto<R, W>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z3_used: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z3_note: Option<&'static str>,
}

/// Typed JSON output for `gndli query --symbex-target --json`.
#[derive(Clone, Debug, Serialize)]
pub struct SymbexTargetOutput<'a, S: Serialize, W: Serialize> {
    pub binary: String,
    pub mode: &'static str,
    pub func: &'a str,
    pub target_addr: Option<&'a str>,
    pub solver: &'static str,
    pub z3_requested: bool,
    pub z3_used: bool,
    pub bitwuzla_requested: bool,
    pub bitwuzla_used: bool,
    pub paths_explored: usize,
    pub budget_exhausted: bool,
    pub exhausted_reason: Option<&'a str>,
    pub solver_stats: &'a S,
    pub witnesses: &'a [W],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z3_note: Option<&'static str>,
}

/// Typed GNDQL result relation table.
#[derive(Clone, Debug, Serialize)]
pub struct GndqlRelationDto<'a> {
    pub columns: &'a [String],
    pub row_count: usize,
    pub rows: Vec<Vec<String>>,
}

/// Typed JSON output for `gndli query --expr` / `--file`.
#[derive(Clone, Debug, Serialize)]
pub struct GndqlOutput<'a> {
    pub binary: String,
    pub z3_requested: bool,
    pub iterations: usize,
    pub facts_derived: usize,
    pub strata: usize,
    pub results: Vec<GndqlRelationDto<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z3_used: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z3_note: Option<&'static str>,
}

/// Typed JSON output for `gndli ir` (single function).
#[derive(Clone, Debug, Serialize)]
pub struct IrSingleOutput<S: Serialize> {
    pub binary: String,
    pub func: String,
    pub entry: String,
    pub mode: String,
    pub text: String,
    pub structured: S,
}

/// Typed JSON entry for `gndli ir --func all`.
#[derive(Clone, Debug, Serialize)]
pub struct IrFuncEntryDto<S: Serialize> {
    pub func: String,
    pub entry: String,
    pub mode: String,
    pub text: String,
    pub structured: S,
}

/// Typed JSON output for `gndli ir --func all`.
#[derive(Clone, Debug, Serialize)]
pub struct IrAllOutput<S: Serialize> {
    pub binary: String,
    pub mode: &'static str,
    pub functions: Vec<IrFuncEntryDto<S>>,
    pub errors: Vec<FuncErrorDto>,
}

/// Typed JSON output for `gndli query --symbex-snapshot`.
#[derive(Clone, Debug, Serialize)]
pub struct SymbexSnapshotOutput<'a, W: Serialize> {
    pub binary: String,
    pub mode: &'static str,
    pub seed: String,
    pub target_addr: Option<&'a str>,
    pub entry_pc: String,
    pub lifted_blocks: usize,
    pub paths_explored: usize,
    pub witness_count: usize,
    pub witnesses: &'a [W],
}

/// Typed JSON output for `gndli rehost --profile <file>` replay mode.
#[derive(Clone, Debug, Serialize)]
pub struct RehostReplayOutput {
    pub mode: &'static str,
    pub profile_path: String,
    pub profile_version: u32,
    pub board: String,
    pub arch: String,
    pub entry: String,
    pub load_addr: String,
    pub registers_applied: usize,
    pub quanta_executed: u64,
    pub exit: String,
    pub uart: String,
}

/// Typed JSON output for `gndli project check-docs --json`.
#[derive(Clone, Debug, Serialize)]
pub struct CheckDocsOutput {
    pub path: String,
    pub ok: bool,
    pub updated: bool,
    pub added: usize,
    pub missing: Vec<String>,
}

/// Typed source-audit finding item returned by `ProjectSession::audit_sources_with_remap`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceAuditFindingDto {
    pub id: String,
    pub rule_id: String,
    pub cwe: Option<String>,
    pub severity: String,
    pub fidelity: String,
    pub site_addr: String,
    pub message: String,
}

/// Typed response matching `ProjectSession::audit_sources_with_remap` plus optional `ext` fields.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceAuditOutput {
    pub root: String,
    pub files_scanned: usize,
    pub hints_collected: usize,
    pub functions_audited: usize,
    pub finding_count: usize,
    pub findings: Vec<SourceAuditFindingDto>,
    #[serde(default, flatten, skip_serializing_if = "Option::is_none")]
    pub ext: Option<AuditSourcesExtDto>,
}

/// Typed JSON output for `gndli project source-mount`.
#[derive(Clone, Debug, Serialize)]
pub struct SourceMountOutput {
    pub mounted: SourceMountEntry,
    pub count: usize,
    pub persisted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store_path: Option<String>,
}

/// Typed JSON output for `gndli project source-list`.
#[derive(Clone, Debug, Serialize)]
pub struct SourceListOutput<'a> {
    pub project: String,
    pub store_path: String,
    pub count: usize,
    pub mounts: Vec<&'a SourceMountEntry>,
}

/// Typed JSON output for `gndli project source-unmount`.
#[derive(Clone, Debug, Serialize)]
pub struct SourceUnmountOutput {
    pub unmounted: String,
    pub count: usize,
    pub persisted: bool,
    pub store_path: String,
}

/// Typed JSON envelopes for `gndli project vcs ...`.
#[derive(Clone, Debug, Serialize)]
pub struct VcsBookmarkSetOutput<'a> {
    pub ok: bool,
    pub bookmark: &'a str,
    pub rev: &'a str,
}

#[derive(Clone, Debug, Serialize)]
pub struct VcsBookmarkDeleteOutput<'a> {
    pub ok: bool,
    pub deleted: &'a str,
}

#[derive(Clone, Debug, Serialize)]
pub struct VcsAbandonOutput<'a> {
    pub ok: bool,
    pub abandoned: &'a str,
}

#[derive(Clone, Debug, Serialize)]
pub struct VcsResolveOutput {
    pub ok: bool,
    pub remaining_conflicts: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct VcsMergeDriverOutput<'a, C: Serialize> {
    pub ok: bool,
    pub conflicts: &'a [C],
}

#[derive(Clone, Debug, Serialize)]
pub struct VcsUndoOutput {
    pub ok: bool,
    pub head_commit: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct VcsRemoteAddOutput<'a> {
    pub ok: bool,
    pub remote: &'a str,
    pub url: &'a str,
}

#[derive(Clone, Debug, Serialize)]
pub struct VcsPushOutput<'a> {
    pub ok: bool,
    pub remote: &'a str,
    pub bookmark: &'a str,
}

#[derive(Clone, Debug, Serialize)]
pub struct VcsFetchOutput<'a> {
    pub ok: bool,
    pub remote: &'a str,
    pub updated_bookmarks: usize,
}

/// Typed JSON outputs for `gndli patch` and `gndli asm`.
#[derive(Clone, Debug, Serialize)]
pub struct CodeCaveDto {
    pub addr: String,
    pub file_offset: Option<String>,
    pub len: u64,
    pub fill_byte: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct PatchCavesOutput {
    pub input: String,
    pub min_len: usize,
    pub count: usize,
    pub caves: Vec<CodeCaveDto>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PatchApplyOutput<'a> {
    pub action: &'static str,
    pub delta_format: &'a str,
    pub patch_file: String,
    pub input: String,
    pub output: Option<String>,
    pub dry_run: bool,
    pub backup: Option<String>,
    pub bytes_written: u64,
    pub output_len: u64,
    pub blake3: String,
    pub readback_verified: bool,
    pub bps_out: Option<String>,
    pub bps_bytes: Option<usize>,
    pub ips_out: Option<String>,
    pub ips_bytes: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PatchInjectOutput<'a> {
    pub action: &'static str,
    pub format: String,
    pub section_name: &'a str,
    pub input: String,
    pub output: Option<String>,
    pub dry_run: bool,
    pub backup: Option<String>,
    pub file_offset: String,
    pub vaddr: String,
    pub payload_len: u64,
    pub bytes_written: u64,
    pub output_len: u64,
    pub blake3: String,
    pub readback_verified: bool,
    pub warnings: Vec<String>,
    pub bps_out: Option<String>,
    pub bps_bytes: Option<usize>,
    pub ips_out: Option<String>,
    pub ips_bytes: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PatchSpanOutput<'a> {
    pub input: String,
    pub output: Option<String>,
    pub patch_mode: &'static str,
    pub dry_run: bool,
    pub backup: Option<String>,
    pub at: String,
    pub file_offset: String,
    pub fat_slice: Option<usize>,
    pub patched_bytes: usize,
    pub bytes_hex: String,
    pub bytes_written: u64,
    pub output_len: u64,
    pub blake3: &'a str,
    pub readback_verified: bool,
    pub spans_verified: usize,
    pub warnings: &'a [String],
    pub bps_out: Option<String>,
    pub bps_bytes: Option<usize>,
    pub ips_out: Option<String>,
    pub ips_bytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asm_verified: Option<bool>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AsmOutput {
    pub arch: String,
    pub addr: String,
    pub insn: String,
    pub len: usize,
    pub hex: String,
    pub verified: bool,
    pub statements: usize,
}

/// Typed JSON outputs for `gndli debug rca`, `spec`, `project annotate`, and `serve daemon`.
#[derive(Clone, Debug, Serialize)]
pub struct RcaDynamicDto {
    pub exit: String,
    pub pc: String,
    pub icount: u64,
    pub exit_code: Option<i32>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RcaSegmentDto {
    pub name: String,
    pub start: String,
    pub end: String,
    pub perms: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct RcaFuncDto {
    pub name: String,
    pub entry: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct DebugRcaOutput {
    pub binary: String,
    pub arch: String,
    pub fault_addr: String,
    pub classification: &'static str,
    pub exploitability_hint: &'static str,
    pub dynamic: Option<RcaDynamicDto>,
    pub segment: Option<RcaSegmentDto>,
    pub enclosing_func: Option<RcaFuncDto>,
    pub notes: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SpecFrozenOkOutput {
    pub compatible: bool,
    pub version: u32,
    pub base_version: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct SpecFrozenErrOutput<'a> {
    pub compatible: bool,
    pub reason: &'a str,
}

#[derive(Clone, Debug, Serialize)]
pub struct SpecRenderOutput {
    pub out: String,
    pub bytes: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct SpecInstallOutput {
    pub src: String,
    pub dest: String,
    pub files_installed: usize,
    pub bytes_installed: u64,
    pub blake3: String,
    pub verified: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct InstalledBinEntryDto {
    pub name: &'static str,
    pub subcommand: String,
    pub path: String,
    pub status: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct SpecInstallBinsOutput {
    pub dest: String,
    pub target_exe: String,
    pub mode: &'static str,
    pub dry_run: bool,
    pub force: bool,
    pub total: usize,
    pub installed: usize,
    pub unchanged: usize,
    pub skipped: usize,
    pub applets: Vec<InstalledBinEntryDto>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AnnotateOutput<'a> {
    pub binary: String,
    pub addr: String,
    pub key: &'a str,
    pub text: &'a str,
    pub wal: Option<String>,
    pub revision: u64,
    pub digest: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct DaemonDryRunOutput<'a> {
    pub status: &'static str,
    pub registered: bool,
    pub target: &'a str,
    pub bind: String,
    pub port: u16,
    pub registry: Option<String>,
    pub tap_socket: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_audit_output_accepts_null_cwe() {
        let raw = r#"{
            "root": "/tmp/src",
            "files_scanned": 1,
            "hints_collected": 1,
            "functions_audited": 1,
            "finding_count": 1,
            "findings": [{
                "id": "f1",
                "rule_id": "src.missing_check",
                "cwe": null,
                "severity": "medium",
                "fidelity": "F1",
                "site_addr": "0x1000",
                "message": "missing guard"
            }]
        }"#;
        let parsed: SourceAuditOutput = serde_json::from_str(raw).unwrap();
        assert_eq!(parsed.finding_count, 1);
        assert_eq!(parsed.findings[0].cwe, None);
    }
}
