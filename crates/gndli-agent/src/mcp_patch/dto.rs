// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strongly-typed argument and response DTOs for the read-only MCP v2 `patch` tool.

use std::borrow::Cow;
use std::fmt;

use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::de::{self, Deserializer, Visitor};
use serde::{Deserialize, Serialize};

use crate::codec::parse_address;
use crate::mcp_types::{BudgetArgs, HexAddr};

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
    /// Rewrite an ELF64 (`x86_64`/`aarch64`) image in memory with `PT_LOAD` trampoline hooks.
    Rewrite,
}

/// Strongly-typed page alignment input accepting an integer (`4096`) or hex string (`"0x1000"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct PageAlignArg(pub u64);

impl<'de> Deserialize<'de> for PageAlignArg {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PageAlignVisitor;
        impl Visitor<'_> for PageAlignVisitor {
            type Value = PageAlignArg;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a page alignment integer or hex string (e.g. 4096 or \"0x1000\")")
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(PageAlignArg(v))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                parse_address(v).map(PageAlignArg).map_err(E::custom)
            }
        }
        deserializer.deserialize_any(PageAlignVisitor)
    }
}

impl JsonSchema for PageAlignArg {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("PageAlignArg")
    }

    fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
        json_schema!({ "type": ["integer", "string"] })
    }
}

/// Instrumentation stub kind selector for `patch(action="rewrite")`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum PatchRewriteStubKind {
    /// Pass-through trampoline (displaced prologue + jump back).
    #[default]
    None,
    /// Stack-canary integrity check (`canary_value`).
    StackCanary,
    /// Return-address bounds guard (`allowed_low`..`allowed_high`).
    ReturnAddressGuard,
    /// Caller-supplied position-independent machine-code bytes (`bytes_hex`).
    CustomMachineCode,
}

/// Nested instrumentation stub payload for [`PatchRewriteHookArg`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[schemars(inline)]
pub enum PatchRewriteStubArg {
    /// Pass-through trampoline (displaced prologue + jump back).
    None,
    /// Stack-canary integrity check.
    StackCanary {
        /// Expected 64-bit canary value (defaults to `0xd6ca_4a79_5afe_c0de` when omitted).
        #[serde(default)]
        canary_value: Option<HexAddr>,
    },
    /// Return-address bounds guard (`allowed_low <= ret_addr < allowed_high`).
    ReturnAddressGuard {
        /// Inclusive lower bound of valid return addresses.
        allowed_low: HexAddr,
        /// Exclusive upper bound of valid return addresses.
        allowed_high: HexAddr,
    },
    /// Position-independent machine-code stub bytes.
    CustomMachineCode {
        /// Hex-encoded machine-code bytes (`<= 64 KiB`, 4-byte aligned on `aarch64`).
        #[serde(alias = "hex", alias = "custom_hex")]
        bytes_hex: String,
    },
}

/// Single trampoline hook specification for `patch(action="rewrite")`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PatchRewriteHookArg {
    /// Virtual address of the instruction boundary to overwrite with a detour.
    #[serde(alias = "va", alias = "addr")]
    pub target_va: HexAddr,
    /// Displaced prologue byte length (`>= 5` on `x86_64`; `>= 16` and multiple of 4 on `aarch64`).
    #[serde(alias = "len")]
    #[schemars(range(min = 4, max = 4096))]
    pub displaced_len: usize,
    /// Flat stub kind selector (`none|stack_canary|return_address_guard|custom_machine_code`).
    #[serde(default)]
    pub kind: Option<PatchRewriteStubKind>,
    /// Nested stub specification object (alternative to flat `kind`).
    #[serde(default)]
    pub stub: Option<PatchRewriteStubArg>,
    /// Expected 64-bit canary constant for `stack_canary`.
    #[serde(default)]
    pub canary_value: Option<HexAddr>,
    /// Inclusive lower return-address bound for `return_address_guard`.
    #[serde(default)]
    pub allowed_low: Option<HexAddr>,
    /// Exclusive upper return-address bound for `return_address_guard`.
    #[serde(default)]
    pub allowed_high: Option<HexAddr>,
    /// Hex-encoded machine-code bytes for `custom_machine_code`.
    #[serde(default, alias = "hex", alias = "custom_hex")]
    pub bytes_hex: Option<String>,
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
/// `#[serde(deny_unknown_fields)]` enforces an in-memory-only parameter schema allowlist with no
/// host filesystem path fields.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct PatchToolArgs {
    /// Read-only patch action (`asm|caves|preview|apply|inject|detour|nop|rewrite`).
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
    /// Trampoline hook specifications for `rewrite`.
    pub hooks: Option<Vec<PatchRewriteHookArg>>,
    /// Page alignment for the appended `PT_LOAD` trampoline cave in `rewrite` (`0x1000`).
    pub page_align: Option<PageAlignArg>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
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

/// Installed trampoline metadata entry inside [`PatchRewriteResponse`].
#[derive(Clone, Debug, Serialize)]
pub(crate) struct PatchRewriteTrampolineDto {
    pub target_va: String,
    pub target_file_offset: String,
    pub displaced_len: usize,
    pub trampoline_va: String,
    pub resume_va: String,
    pub trampoline_len: usize,
}

/// Typed response for `patch(action="rewrite")`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct PatchRewriteResponse {
    pub read_only: bool,
    pub arch: String,
    pub cave_vaddr: String,
    pub cave_file_offset: String,
    pub cave_len: u64,
    pub hooks_applied: usize,
    pub trampolines: Vec<PatchRewriteTrampolineDto>,
    pub orig_blake3: String,
    pub patched_blake3: String,
    pub bps_hex: String,
    pub rewritten_hex: String,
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
    Rewrite(PatchRewriteResponse),
}
