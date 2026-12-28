// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strongly-typed argument and response DTOs for the read-only MCP v2 `patch` tool.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::AgentError;
use crate::mcp_types::{BudgetArgs, HexAddr};

/// Host-path keys flagged with an explicit read-only message when rejected by `deny_unknown_fields`.
const FORBIDDEN_HOST_PATH_KEYS: &[&str] = &[
    "out",
    "output",
    "out_path",
    "output_path",
    "path",
    "file",
    "input",
    "input_path",
    "patch_file",
    "delta_file",
    "payload_file",
    "apply",
    "bps_out",
    "ips_out",
    "backup",
    "backup_path",
    "sleigh_dir",
    "cache",
    "cache_dir",
    "dest",
    "dir",
];

/// Action selector for the strictly read-only MCP v2 `patch` composite tool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum PatchAction {
    /// Assemble instructions via Tier-1/Tier-2 assembler with optional decode-back verification.
    Asm,
    /// Discover zero/NOP/INT3 code caves in executable segments.
    #[default]
    Caves,
    /// Preview an in-memory binary patch + BPS1/IPS delta and container fixups.
    Preview,
    /// Apply a BPS1 or IPS delta patch in memory.
    Apply,
    /// Inject a new section/segment payload in memory and emit a BPS1 delta.
    Inject,
    /// Emit a control-flow detour trampoline from `from_va` to `to_va`.
    Detour,
    /// Emit an architectural NOP sled of length `nop_len`.
    Nop,
}

/// Delta patch container format selector for `patch(action="apply")`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum DeltaFormatArg {
    /// Auto-detect BPS1 vs IPS header magic.
    Auto,
    /// BPS1 delta format.
    Bps,
    /// IPS delta format.
    Ips,
}

/// Section permission selector for `patch(action="inject")`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum SectionPermsArg {
    /// Read-only.
    R,
    /// Read-write.
    Rw,
    /// Read-execute.
    Rx,
    /// Read-write-execute.
    Rwx,
}

/// Container patch mode selector for `patch(action="preview")`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
#[schemars(inline)]
pub enum PatchModeArg {
    /// Modify existing bytes in place.
    InPlace,
    /// Grow the enclosing segment/section to accommodate trailing bytes.
    GrowSegment,
}

/// Strongly-typed parameters for the strictly read-only MCP v2 `patch` composite tool.
///
/// Anti-gaming invariant: `#[serde(deny_unknown_fields)]` ensures host file-path/output keys
/// (`path`, `out`, `output`, `bps_out`, etc.) are absent from the schema and rejected at
/// deserialization time.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct PatchToolArgs {
    /// Read-only patch action (`asm|caves|preview|apply|inject|detour|nop`).
    pub action: PatchAction,
    /// Target architecture (`x86_64`, `aarch64`, `arm`, `thumb`, `riscv64`, etc.).
    pub arch: Option<String>,
    /// Instruction PC address for `asm` or source address fallback for `detour`.
    pub addr: Option<HexAddr>,
    /// Assembly source text for `asm`.
    pub insn: Option<String>,
    /// Toggle SLEIGH decode-back verification for `asm`.
    pub verify: Option<bool>,
    /// Minimum cave byte length for `caves` (`1..=65536`).
    #[schemars(range(min = 1, max = 65_536))]
    pub min_len: Option<usize>,
    /// Hex-encoded original binary image (max `2 MiB` decoded).
    pub orig_hex: Option<String>,
    /// Hex-encoded replacement bytes (or fallback delta/payload hex).
    pub patch_hex: Option<String>,
    /// Hex-encoded BPS1 or IPS delta bytes.
    pub delta_hex: Option<String>,
    /// Delta container format (`auto|bps|ips`).
    #[schemars(with = "Option<DeltaFormatArg>")]
    pub delta_format: Option<String>,
    /// Hex-encoded section payload bytes for `inject`.
    pub payload_hex: Option<String>,
    /// New section name for `inject`.
    pub section_name: Option<String>,
    /// Section permissions for `inject` (`r|rw|rx|rwx`).
    #[schemars(with = "Option<SectionPermsArg>")]
    pub perms: Option<String>,
    /// Raw file offset for `preview`.
    pub offset: Option<u64>,
    /// Virtual address for `preview` (mutually exclusive with `offset`).
    pub va: Option<HexAddr>,
    /// Detour origin virtual address.
    pub from_va: Option<HexAddr>,
    /// Detour target virtual address.
    pub to_va: Option<HexAddr>,
    /// NOP sled byte length (`1..=65536`).
    #[schemars(range(min = 1, max = 65_536))]
    pub nop_len: Option<usize>,
    /// Patch mode (`in-place|grow-segment`).
    #[schemars(with = "Option<PatchModeArg>")]
    pub patch_mode: Option<String>,
    /// Optional 0-based Fat Mach-O slice index.
    pub fat_slice: Option<usize>,
    /// Expected 64-char hex BLAKE3 digest of `orig_hex`.
    pub expected_blake3: Option<String>,
    /// Also include IPS delta hex in `preview`.
    pub include_ips: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Improve serde `deny_unknown_fields` errors on `PatchToolArgs` when a caller passes a
/// forbidden host file/output key (`out`, `path`, `bps_out`, etc.).
pub(crate) fn format_patch_deser_error(err: &serde_json::Error) -> AgentError {
    let raw = err.to_string();
    for &key in FORBIDDEN_HOST_PATH_KEYS {
        let needle = format!("unknown field `{key}`");
        if raw.contains(&needle) {
            return AgentError::InvalidArgument(format!(
                "MCP `patch` is strictly read-only; field `{key}` is forbidden (use `gndli patch --out`)"
            ));
        }
    }
    AgentError::InvalidArgument(format!("invalid `patch` arguments: {raw}"))
}

/// Output of assembling an instruction sequence with optional SLEIGH decode-back verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssembledInsn {
    /// Encoded machine-code bytes.
    pub bytes: Vec<u8>,
    /// `true` when every statement was decoded back and verified via [`gndli_sleigh::MiniAssembler::assemble_verified`].
    pub verified: bool,
}

/// Output of applying a BPS1 or IPS delta patch in memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaApplyOutcome {
    /// Resulting patched image bytes.
    pub bytes: Vec<u8>,
    /// Canonical detected/selected delta format (`"bps"` or `"ips"`).
    pub format: &'static str,
}

/// Typed response for `patch(action="asm")`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct PatchAsmResponse {
    pub read_only: bool,
    pub arch: String,
    pub addr: String,
    pub insn: String,
    pub len: usize,
    pub hex: String,
    pub verified: bool,
}

/// Code cave item inside [`PatchCavesResponse`].
#[derive(Clone, Debug, Serialize)]
pub(crate) struct CodeCaveDto {
    pub addr: String,
    pub file_offset: Option<String>,
    pub len: u64,
    pub fill_byte: String,
}

/// Typed response for `patch(action="caves")`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct PatchCavesResponse {
    pub read_only: bool,
    pub min_len: usize,
    pub count: usize,
    pub total_count: usize,
    pub truncated: bool,
    pub caves: Vec<CodeCaveDto>,
}

/// Typed response for `patch(action="preview")`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct PatchPreviewResponse {
    pub read_only: bool,
    pub format: String,
    pub patch_mode: &'static str,
    pub offset: u64,
    pub total_len: usize,
    pub blake3: String,
    pub hex: String,
    pub bps_hex: String,
    pub ips_hex: Option<String>,
    pub pe_checksum_updated: bool,
    pub macho_adhoc_status: Option<String>,
    pub warnings: Vec<String>,
}

/// Typed response for `patch(action="apply")`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct PatchApplyResponse {
    pub read_only: bool,
    pub delta_format: &'static str,
    pub total_len: usize,
    pub blake3: String,
    pub hex: String,
}

/// Typed response for `patch(action="inject")`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct PatchInjectResponse {
    pub read_only: bool,
    pub format: String,
    pub section_name: String,
    pub file_offset: String,
    pub vaddr: String,
    pub payload_len: u64,
    pub total_len: usize,
    pub blake3: String,
    pub hex: String,
    pub bps_hex: String,
    pub warnings: Vec<String>,
}

/// Typed response for `patch(action="detour")`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct PatchDetourResponse {
    pub read_only: bool,
    pub arch: String,
    pub from_va: String,
    pub to_va: String,
    pub len: usize,
    pub hex: String,
}

/// Typed response for `patch(action="nop")`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct PatchNopResponse {
    pub read_only: bool,
    pub arch: String,
    pub len: usize,
    pub hex: String,
}

/// Polymorphic strongly-typed response for `patch` tool actions.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum PatchToolResponse {
    Asm(PatchAsmResponse),
    Caves(PatchCavesResponse),
    Preview(PatchPreviewResponse),
    Apply(PatchApplyResponse),
    Inject(PatchInjectResponse),
    Detour(PatchDetourResponse),
    Nop(PatchNopResponse),
}
