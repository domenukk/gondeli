// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strongly-typed argument structs for dynamic, diff, source, agents, export, and fuzz MCP v2 tools.

use std::collections::BTreeMap;

use gndli_core::{DecodeProblemReport, FixupStatus, LoaderFixupRequest, SpecFixupRequest};
use gndli_loader::MigrationOptions;
use gndli_query::SupplyChainInput;
use gndli_sleigh::SpecModel;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::TaintMemRangeInput;
use crate::agents::SpecSynthProbe;
use crate::mcp_types::{
    BinaryInputArgs, BudgetArgs, FuncSelector, HexAddr, PathRemapEntry, SchemaArray, SchemaObject,
};
use crate::rehost::RehostConfig;
pub use crate::session_source_tiers::mcp_args::{SourceEnrichArgs, SourceTierArgs};

/// Action selector for the MCP v2 `emu` composite tool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum EmuAction {
    /// Run user-mode emulator.
    #[default]
    Run,
    /// Create, restore, or list CoW snapshots.
    Snapshot,
    /// Seek or reverse-step TTD history.
    Ttd,
    /// Commit dynamic SMC bytes and indirect edges to `ProgramDb`.
    Symbiosis,
    /// Export executed block ranges in DrCov v2 format.
    Drcov,
}

/// Strongly-typed parameters for the MCP v2 `emu` composite tool.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct EmuArgs {
    /// Emulation action (`run|snapshot|ttd|symbiosis|drcov`).
    pub action: EmuAction,
    /// Sub-action for `snapshot` (`create|restore|list`) or `ttd` (`seek|reverse_step|reverse_watchpoint`).
    pub sub_action: Option<String>,
    /// Raw machine-code hex bytes.
    pub hex: Option<String>,
    /// Base load address.
    pub base: Option<HexAddr>,
    /// Architecture override.
    pub arch: Option<String>,
    /// Entry-point address.
    pub entry: Option<HexAddr>,
    /// Initial register map (`name -> hex/u64`).
    pub regs: Option<BTreeMap<String, HexAddr>>,
    /// Maximum instructions (`1..=10000000`).
    #[schemars(range(min = 1, max = 10_000_000))]
    pub max_insns: Option<u64>,
    /// Enable TTD recording.
    pub record_ttd: Option<bool>,
    /// Enable Tier-1/2 JIT (forbidden under `--secure`).
    pub use_jit: Option<bool>,
    /// Alias for `use_jit`.
    pub jit: Option<bool>,
    /// Keep Tier-0 trace collector enabled.
    pub trace_enabled: Option<bool>,
    /// Reset emulator state before execution.
    pub reset: Option<bool>,
    /// Enable Linux user-mode syscall emulation.
    pub linux_user: Option<bool>,
    /// Hex-encoded mock `stdin` payload.
    pub stdin_hex: Option<String>,
    /// Guest `argv` entries.
    pub argv: Option<Vec<String>>,
    /// Guest `envp` (`KEY=VAL`) entries.
    pub envp: Option<Vec<String>>,
    /// Comma-separated dynamic sanitizer modes.
    pub sanitize: Option<String>,
    /// Drop-in allocator policy (`native|redzone|guard|guard-underflow`).
    pub alloc_mode: Option<String>,
    /// Enable stripped-binary allocator heuristic discovery.
    pub deep_alloc_detect: Option<bool>,
    /// Explicit allocator overrides (`<sym|0xaddr>=<kind>[:<family>]`).
    pub alloc_fns: Option<Vec<String>>,
    /// Enable UBSan alignment checks.
    pub ubsan_align: Option<bool>,
    /// Trap synchronously on first UBSan violation.
    pub ubsan_trap: Option<bool>,
    /// Enable `BitExact` taint tracking.
    pub taint: Option<bool>,
    /// Taint source register names.
    pub taint_regs: Option<Vec<String>>,
    /// Taint source memory ranges.
    #[schemars(with = "Option<SchemaArray>")]
    pub taint_mem: Option<Vec<TaintMemRangeInput>>,
    /// Taint sink register names.
    pub taint_sink_regs: Option<Vec<String>>,
    /// Taint sink memory ranges.
    #[schemars(with = "Option<SchemaArray>")]
    pub taint_sink_mem: Option<Vec<TaintMemRangeInput>>,
    /// Syscall trace mode (`raw|decode|summary`).
    pub strace: Option<String>,
    /// Hardware fault-tolerance and timing/speculation verification mode (glitch, rowhammer, weakmem, spectre, dma-toctou, stale-iotlb, revizor, ct).
    pub attack: Option<String>,
    /// Include JIT counters in response.
    pub jit_stats: Option<bool>,
    /// Address for `ttd` watchpoint.
    pub addr: Option<HexAddr>,
    /// Byte size for `ttd` watchpoint.
    #[schemars(range(min = 1))]
    pub size: Option<u64>,
    /// Watchpoint write/read selector.
    pub is_write: Option<bool>,
    /// Clear trace after `symbiosis`.
    pub clear_trace: Option<bool>,
    /// Inline sandboxed Lua 5.4 hook script (allowed in `--secure` under non-JIT `--features lua`).
    pub lua_script: Option<String>,
    /// Path to sandboxed Lua 5.4 hook script (forbidden under `--secure` over MCP).
    pub lua_path: Option<String>,
    /// Lua instruction fuel cap (`>= 1`).
    #[schemars(range(min = 1))]
    pub lua_fuel: Option<u64>,
    /// Enable pure in-memory virtual filesystem and `coroutine` for Lua (zero host disk access; allowed in `--secure`).
    pub lua_memfs: Option<bool>,
    /// Named snapshot identifier.
    pub name: Option<String>,
    /// Target instruction count for `ttd.seek`.
    pub icount: Option<u64>,
    /// Reverse step count for `ttd.reverse_step`.
    #[schemars(range(min = 1))]
    pub count: Option<u64>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Action selector for the MCP v2 `sys` composite tool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum SysAction {
    /// Boot a single full-system board preset.
    #[default]
    Boot,
    /// Boot and orchestrate multiple board nodes in `WorldRuntime`.
    WorldRun,
}

/// Supported full-system board preset names for JSON Schema advertisement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum SysBoardPreset {
    /// AArch64 virt (EL1).
    Aarch64Virt,
    /// AArch64 virt (EL2 hypervisor).
    Aarch64VirtEl2,
    /// ARMv7-A virt.
    ArmVirt,
    /// RISC-V 64 virt.
    Riscv64Virt,
    /// ARMv8-M Cortex-M33 TrustZone.
    CortexM33Tz,
    /// Dual-chip SoC preset.
    DualChipSoc,
    /// x86_64 PC preset.
    X86_64Pc,
}

/// Strongly-typed node specification for `sys(action="world_run")`.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct WorldRunNodeArg {
    /// Node name.
    pub name: String,
    /// Board preset name (`aarch64_virt`, `aarch64_virt_el2`, `arm_virt`, `riscv64_virt`, `cortex_m33_tz`, `dual_chip_soc`, `x86_64_pc`).
    #[schemars(with = "SysBoardPreset")]
    pub board: String,
    /// Primary chip raw hex image.
    #[serde(default)]
    pub hex: Option<String>,
    /// Secondary coprocessor hex image.
    #[serde(default)]
    pub coproc_hex: Option<String>,
    /// Load address override.
    #[serde(default)]
    pub load_addr: Option<HexAddr>,
    /// Entry-point override.
    #[serde(default)]
    pub entry: Option<HexAddr>,
    /// Enable JIT (forbidden under `--secure`).
    #[serde(default)]
    pub use_jit: bool,
}

/// Strongly-typed parameters for the MCP v2 `sys` composite tool.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct SysArgs {
    /// Action (`boot|world_run`).
    pub action: SysAction,
    /// Board preset name.
    #[schemars(with = "Option<SysBoardPreset>")]
    pub board: Option<String>,
    /// Multi-machine node specs for `world_run`.
    pub nodes: Option<Vec<WorldRunNodeArg>>,
    /// Primary chip hex image.
    pub hex: Option<String>,
    /// Coprocessor hex image.
    pub coproc_hex: Option<String>,
    /// Entry-point override.
    pub entry: Option<HexAddr>,
    /// Load address override.
    pub load_addr: Option<HexAddr>,
    /// Scheduling quanta (`1..=10000`).
    #[schemars(range(min = 1, max = 10_000))]
    pub quanta: Option<u64>,
    /// Enable Tier-1/2 JIT (forbidden under `--secure`).
    pub use_jit: Option<bool>,
    /// Alias for `use_jit`.
    pub jit: Option<bool>,
    /// Single dynamic plugin path (forbidden under `--secure`).
    pub plugin: Option<String>,
    /// List of dynamic plugin paths (forbidden under `--secure`).
    #[schemars(length(max = 16))]
    pub plugins: Option<Vec<String>>,
    /// Hardware fault-tolerance and timing/speculation verification mode (glitch, rowhammer, weakmem, spectre, dma-toctou, stale-iotlb, revizor, ct).
    pub attack: Option<String>,
    /// SLEIGH processors directory (rejected under `--secure`).
    pub sleigh_dir: Option<String>,
    /// `.gisa` cache directory (rejected under `--secure`).
    pub cache_dir: Option<String>,
    /// Inline Lua 5.4 script (allowed in `--secure` under non-JIT `--features lua`).
    pub lua_script: Option<String>,
    /// Path to Lua 5.4 script (forbidden under `--secure` over MCP).
    pub lua_path: Option<String>,
    /// Lua fuel cap (`>= 1`).
    #[schemars(range(min = 1))]
    pub lua_fuel: Option<u64>,
    /// Enable pure in-memory virtual filesystem and `coroutine` for Lua (zero host disk access; allowed in `--secure`).
    pub lua_memfs: Option<bool>,
    /// Optional Linux kernel hex bytes.
    pub kernel_hex: Option<String>,
    /// Optional initrd hex bytes.
    pub initrd_hex: Option<String>,
    /// Optional kernel command line.
    pub cmdline: Option<String>,
    /// Optional DTB hex bytes.
    pub dtb_hex: Option<String>,
    /// Optional SMP vCPU count (`1..=64`).
    pub num_cpus: Option<u32>,
    /// Optional execution mode (`"el1"`, `"el2"`, `"mttcg"`).
    pub exec_mode: Option<String>,
    /// Optional target chip ID for Lua/peripheral attachment.
    pub chip_id: Option<u16>,
    /// Enable Kernel Address Sanitizer (KASAN) shadow-memory checks.
    pub kasan: Option<bool>,
    /// Enable Kernel Memory Sanitizer (KMSAN) uninitialized-read checks.
    pub kmsan: Option<bool>,
    /// Enable Kernel Thread Sanitizer (KTSAN) data-race checks.
    pub ktsan: Option<bool>,
    /// Enable kernel memory-leak scanner (kmemleak) sweep at exit.
    pub kmemleak: Option<bool>,
    /// Optional total instruction step budget across all board chips.
    #[schemars(range(min = 1))]
    pub max_steps: Option<u64>,
    /// Optional wall-clock execution timeout in milliseconds.
    #[schemars(range(min = 1))]
    pub timeout_ms: Option<u64>,
    /// Optional guest RAM ceiling in MiB (capped at 256 MiB under `--secure`).
    #[schemars(range(min = 1, max = 4096))]
    pub max_ram_mb: Option<u64>,
    /// Enable deterministic in-memory multi-chip TTD checkpoint recording.
    pub record_ttd: Option<bool>,
    /// Optional host TAP interface name (forbidden under `--secure`).
    pub tap: Option<String>,
    /// Enable host SLIRP network egress (forbidden under `--secure`).
    pub slirp: Option<bool>,
    /// Optional host 9p share spec `DIR[:ro|:rw]` (forbidden under `--secure`).
    pub share_9p: Option<String>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Action selector for the MCP v2 `diff` composite tool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum DiffAction {
    /// Diff two targets.
    #[default]
    #[serde(alias = "programs", alias = "diff_programs")]
    Diff,
    /// Migrate annotations, names, types, and signatures from `target_a` to `target_b`.
    Migrate,
    /// Diff basic blocks between two matched functions.
    DiffBlocks,
}

/// Diff algorithm mode selector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum DiffModeArg {
    /// Fast 4-pass matcher.
    #[default]
    Fast,
    /// 17-stage BinDiff/BSim cascade + struct drift.
    Bsim,
}

/// Strongly-typed parameters for the MCP v2 `diff` composite tool.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct DiffArgs {
    /// Action (`diff|migrate|diff_blocks`).
    pub action: DiffAction,
    /// Matching engine (`fast|bsim`).
    #[schemars(with = "Option<DiffModeArg>")]
    pub mode: Option<String>,
    /// Enrich BSim with lifted CFG/P-Code features.
    pub use_lifted: Option<bool>,
    /// Function selector in target A (for `diff_blocks`).
    pub func_a: Option<FuncSelector>,
    /// Alias for `func_a`.
    pub func: Option<FuncSelector>,
    /// Function selector in target B (for `diff_blocks`).
    pub func_b: Option<FuncSelector>,
    /// Alias for `func_b`.
    pub cand_func: Option<FuncSelector>,
    /// Preview migration without mutating `target_b`.
    pub dry_run: Option<bool>,
    /// Optional migration options.
    #[schemars(with = "Option<SchemaObject>")]
    pub options: Option<MigrationOptions>,
    /// Source target session ID.
    pub target_a: Option<String>,
    /// Destination target session ID.
    pub target_b: Option<String>,
    /// Optional FID database path (JSON `FidIndex` or reference binary) used for `LIB:*`
    /// demarcation and the `BSim` `FidMatch` stage.
    pub fid_db: Option<String>,
    /// Inline binary input when `target_b` is omitted.
    #[serde(flatten)]
    pub input: BinaryInputArgs,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Action selector for the MCP v2 `source` composite tool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum SourceAction {
    /// Build bidirectional decompiled source overlay.
    #[default]
    Overlay,
    /// Register an external reversible source mount.
    Mount,
    /// Unmount an external source mount.
    Unmount,
    /// List registered external source mounts.
    List,
    /// Audit source lines against lifted binary IR.
    Audit,
    /// Extended source audit with R8 mapping and supply-chain checks.
    AuditExt,
    /// Resolve `@file:line` or `@Struct.field` selector.
    Resolve,
    /// Scoped audit with Tier-A/Tier-B ingestion, alignment, layout drift, and JNI linking.
    AuditTiers,
    /// Decompiled overlay enriched with diff markers, watch badges, and TTD registers.
    OverlayEnrich,
}

/// Policy-narrowed `source` action enum under `--no-decompile` (excludes `overlay`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum SourceNoDecompAction {
    /// Register an external source mount.
    #[default]
    Mount,
    /// Unmount an external source mount.
    Unmount,
    /// List registered source mounts.
    List,
    /// Audit source lines against lifted binary IR.
    Audit,
    /// Extended source audit.
    AuditExt,
    /// Resolve `@file:line` or `@Struct.field`.
    Resolve,
    /// Scoped Tier-A/Tier-B/alignment/layout/JNI audit.
    AuditTiers,
}

/// License-family selector for `source.mount`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum SourceLicenseArg {
    /// Permissive license.
    Permissive,
    /// Weak copyleft license.
    WeakCopyleft,
    /// Strong copyleft license.
    StrongCopyleft,
    /// Proprietary source.
    Proprietary,
    /// Unknown license.
    Unknown,
}

/// Strongly-typed parameters for the MCP v2 `source` composite tool.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct SourceArgs {
    /// Action (`overlay|mount|unmount|list|audit|audit_ext|resolve`).
    pub action: SourceAction,
    /// Selector (`@file:line` or `@Struct.field`) for `resolve`.
    pub selector: Option<String>,
    /// Target function selector.
    pub func: Option<FuncSelector>,
    /// 1-based line number for `overlay`.
    #[schemars(range(min = 1))]
    pub line: Option<u32>,
    /// Address query for `overlay`.
    pub addr: Option<HexAddr>,
    /// Mount identifier.
    pub id: Option<String>,
    /// Source root directory path.
    pub root: Option<String>,
    /// Optional R8/ProGuard mapping file path.
    pub r8_mapping: Option<String>,
    /// Optional supply-chain metadata payload.
    #[schemars(with = "Option<SchemaObject>")]
    pub supply_chain: Option<SupplyChainInput>,
    /// Provenance role (`first_party|third_party|generated|leak|unknown`).
    pub role: Option<String>,
    /// License classification.
    #[schemars(with = "Option<SourceLicenseArg>")]
    pub license: Option<String>,
    /// Single excluded provenance role.
    pub exclude_role: Option<String>,
    /// List of excluded provenance roles.
    pub exclude_roles: Option<Vec<String>>,
    /// Ordered compile-path remap rules (`[from, to]` or `{"from", "to"}`).
    #[schemars(length(max = 256))]
    pub path_remap: Option<Vec<PathRemapEntry>>,
    /// Optional directory override.
    pub dir: Option<String>,
    /// Scoped-audit options for `audit_tiers`.
    #[serde(flatten)]
    pub tiers: SourceTierArgs,
    /// Enrichment options for `overlay_enrich`.
    #[serde(flatten)]
    pub enrich: SourceEnrichArgs,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Policy-narrowed schema projection of [`SourceArgs`] under `--no-decompile`.
#[derive(Clone, Debug, JsonSchema)]
pub struct SourceNoDecompSchema {
    /// Allowed actions (`mount|unmount|list|audit|audit_ext|resolve`).
    pub action: SourceNoDecompAction,
    /// Selector (`@file:line` or `@Struct.field`).
    pub selector: Option<String>,
    /// Target function selector.
    pub func: Option<FuncSelector>,
    /// Mount identifier.
    pub id: Option<String>,
    /// Source root directory path.
    pub root: Option<String>,
    /// R8 mapping file path.
    pub r8_mapping: Option<String>,
    /// Supply-chain payload.
    pub supply_chain: Option<SchemaObject>,
    /// Provenance role.
    pub role: Option<String>,
    /// License classification.
    pub license: Option<SourceLicenseArg>,
    /// Single excluded role.
    pub exclude_role: Option<String>,
    /// Excluded role list.
    pub exclude_roles: Option<Vec<String>>,
    /// Compile-path remap rules.
    #[schemars(length(max = 256))]
    pub path_remap: Option<Vec<PathRemapEntry>>,
    /// Scoped-audit options for `audit_tiers`.
    #[serde(flatten)]
    pub tiers: SourceTierArgs,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Action selector for the MCP v2 `agents` composite tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum AgentsAction {
    /// Claim next bottom-up Tarjan SCC wavefront batch.
    WavefrontNext,
    /// Complete or release a wavefront lease token.
    WavefrontComplete,
    /// Analyze raw bytes with `LoaderAgent`.
    #[serde(alias = "loader_agent_analyze")]
    LoaderAnalyze,
    /// Recommend a full load plan (ISA + type archives).
    LoaderPlan,
    /// Validate a declarative `SpecModel`.
    #[serde(alias = "spec_synth_validate")]
    SpecSynth,
    /// Run `DeobfAgent` CFF/telemetry probe.
    DeobfProbe,
    /// Run 7-stage dynamic deobfuscation probe.
    DeobfDyn,
    /// Report a decode/lifting defect to the StewardBarrier.
    ReportDecodeProblem,
    /// Submit a `LoaderFixupRequest`.
    SubmitLoaderFixup,
    /// Submit a `SpecFixupRequest`.
    SubmitSpecFixup,
    /// List pending/applied fixups.
    ListFixups,
    /// Atomically apply a queued fixup and reload.
    ApplyFixupAndReload,
    /// Parse compiler diagnostics and plan/apply repair mutations.
    CompileRepair,
    /// Run autonomous `RehostAgent` loop on a board preset.
    Rehost,
}

/// Polymorphic typed request payload for `agents.submit_loader_fixup` / `submit_spec_fixup`.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum AgentsFixupRequestArg {
    /// Loader fixup request payload.
    Loader(LoaderFixupRequest),
    /// Spec fixup request payload.
    Spec(SpecFixupRequest),
}

/// Strongly-typed parameters for the MCP v2 `agents` composite tool.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct AgentsArgs {
    /// Autonomous workflow action.
    pub action: AgentsAction,
    /// Fixup ID for `apply_fixup_and_reload`.
    #[serde(default)]
    #[schemars(range(min = 1))]
    pub id: Option<u64>,
    /// Optional status filter for `list_fixups`.
    #[serde(default)]
    #[schemars(with = "Option<String>")]
    pub status: Option<FixupStatus>,
    /// Nested loader or spec fixup request object.
    #[serde(default)]
    #[schemars(with = "Option<SchemaObject>")]
    pub request: Option<AgentsFixupRequestArg>,
    /// Nested decode-problem report object.
    #[serde(default)]
    #[schemars(with = "Option<SchemaObject>")]
    pub report: Option<DecodeProblemReport>,
    /// Board preset name for `rehost` (`aarch64_virt`, `aarch64_virt_el2`, `arm_virt`, `riscv64_virt`, `cortex_m33_tz`, `dual_chip_soc`, `x86_64_pc`).
    #[serde(default)]
    #[schemars(with = "Option<SysBoardPreset>")]
    pub board: Option<String>,
    /// Rehost configuration overrides.
    #[serde(default)]
    #[schemars(with = "Option<SchemaObject>")]
    pub config: Option<RehostConfig>,
    /// Target UART output substring for `rehost`.
    #[serde(default)]
    pub target_output: Option<String>,
    /// Wavefront claim lease token.
    #[serde(default)]
    pub token: Option<String>,
    /// Release lease instead of completing.
    #[serde(default)]
    pub release: Option<bool>,
    /// Reset wavefront scheduler before claiming.
    #[serde(default)]
    pub reset: Option<bool>,
    /// Maximum batch bytes for `wavefront_next`.
    #[serde(default)]
    pub max_batch_bytes: Option<usize>,
    /// Maximum functions per batch for `wavefront_next`.
    #[serde(default)]
    pub max_batch_funcs: Option<usize>,
    /// Target function selector.
    #[serde(default)]
    pub func: Option<FuncSelector>,
    /// Binary input selector (`path`, `hex`, `base64`).
    #[serde(flatten)]
    pub input: BinaryInputArgs,
    /// Optional architecture hint for `loader_analyze`.
    #[serde(default)]
    pub arch: Option<String>,
    /// Optional endianness hint for `loader_analyze`.
    #[serde(default)]
    pub endian: Option<String>,
    /// Optional SLEIGH processors directory.
    #[serde(default)]
    pub sleigh_dir: Option<String>,
    /// Optional type-archive search directory.
    #[serde(default)]
    pub type_archive_dir: Option<String>,
    /// Maximum rehosting rounds (`>= 1`).
    #[serde(default)]
    #[schemars(range(min = 1))]
    pub max_rounds: Option<usize>,
    /// Emulation steps per rehosting round (`>= 1`).
    #[serde(default)]
    #[schemars(range(min = 1))]
    pub steps_per_round: Option<u64>,
    /// Optional UART base override for `rehost`.
    #[serde(default)]
    pub uart_base: Option<HexAddr>,
    /// Optional load address override for `rehost`.
    #[serde(default)]
    pub load_addr: Option<HexAddr>,
    /// Optional entry-point override for `rehost`.
    #[serde(default)]
    pub entry: Option<HexAddr>,
    /// Compiler `stderr` output for `compile_repair`.
    #[serde(default)]
    pub stderr: Option<String>,
    /// Reopen affected functions in wavefront after `compile_repair`.
    #[serde(default)]
    pub reopen_wavefront: Option<bool>,
    /// `file:line -> hex_addr` mapping for `compile_repair`.
    #[serde(default)]
    pub line_map: Option<BTreeMap<String, String>>,
    /// Declarative `SpecModel` for `spec_synth` / `apply_fixup_and_reload`.
    #[serde(default)]
    #[schemars(with = "Option<SchemaObject>")]
    pub model: Option<SpecModel>,
    /// Optional probe vectors for `spec_synth` / `apply_fixup_and_reload`.
    #[serde(default)]
    #[schemars(with = "Option<SchemaObject>")]
    pub probe: Option<SpecSynthProbe>,
    /// When `true` on `spec_synth`, install and persist the validated `SpecModel` as the active ISA.
    #[serde(default)]
    pub apply: Option<bool>,
    /// When `true` on `rehost`, emit a deterministic `cit-lua` + `.slaspec` bring-up skeleton.
    #[serde(default)]
    pub export_skeleton: Option<bool>,
    /// Execute `.init_array` overlay in `deobf_dyn`.
    #[serde(default)]
    pub run_init_array: Option<bool>,
    /// Commit dirty overlay/OEP pages back into `ProgramDb` in `deobf_dyn`.
    #[serde(default)]
    pub commit_overlay: Option<bool>,
    /// Maximum stub byte size scanned from `.eh_frame` (`>= 16`).
    #[serde(default)]
    #[schemars(range(min = 16))]
    pub eh_frame_max_stub: Option<u64>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Action selector for the read-only MCP v2 `export` composite tool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum ExportAction {
    /// Read-only ISO C11 `.h`/`.c` preview.
    #[default]
    #[serde(alias = "export_c")]
    C,
    /// Read-only Rust Edition 2024 preview.
    #[serde(alias = "export_rs")]
    Rs,
    /// OASIS SARIF 2.1.0 security report.
    Sarif,
}

/// Policy-narrowed `export` action enum under `--no-decompile` (SARIF only).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum ExportSarifOnlyAction {
    /// OASIS SARIF 2.1.0 security report only.
    #[default]
    Sarif,
}

/// Strongly-typed parameters for the read-only MCP v2 `export` tool.
///
/// Anti-gaming invariant: `#[serde(deny_unknown_fields)]` guarantees host file-write fields
/// (`path`, `out`, `output`) are rejected at deserialization time and absent from the schema.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct ExportArgs {
    /// Export format (`c|rs|sarif`).
    pub action: ExportAction,
    /// Optional function name prefix.
    pub fn_prefix: Option<String>,
    /// Emit `fn main()` wrapper in Rust preview.
    pub emit_main_wrapper: Option<bool>,
    /// Include `.h` header text in C preview.
    pub include_header: Option<bool>,
    /// Include `.c`/`.rs` source text in preview.
    pub include_source: Option<bool>,
    /// Artifact URI for SARIF output.
    pub binary_uri: Option<String>,
    /// Run F1->F3 concrete promotion before SARIF export.
    pub promote_f3: Option<bool>,
    /// Enable Z3 solver for F3 promotion (forbidden under `--secure`).
    pub use_z3: Option<bool>,
    /// Alias for `use_z3`.
    pub z3: Option<bool>,
    /// Enable Bitwuzla solver for F3 promotion (forbidden under `--secure`).
    pub use_bitwuzla: Option<bool>,
    /// Alias for `use_bitwuzla`.
    pub bitwuzla: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Policy-narrowed schema projection of [`ExportArgs`] under `--no-decompile` (`action: ["sarif"]`).
#[derive(Clone, Debug, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportNoDecompSchema {
    /// Allowed export action under `--no-decompile` (`"sarif"` only).
    pub action: ExportSarifOnlyAction,
    /// Artifact URI for SARIF output.
    pub binary_uri: Option<String>,
    /// Run F1->F3 promotion before SARIF export.
    pub promote_f3: Option<bool>,
    /// Enable Z3 solver.
    pub use_z3: Option<bool>,
    /// Enable Bitwuzla solver.
    pub use_bitwuzla: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Strongly-typed parameters for the MCP v2 `fuzz` tool.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct FuzzArgs {
    /// Entry-point address.
    pub entry: Option<HexAddr>,
    /// Snapshot-restore address.
    pub at: Option<HexAddr>,
    /// Stop address for initial run-to-snapshot phase.
    pub run_until: Option<HexAddr>,
    /// Path to initial emulator snapshot.
    pub from_snapshot: Option<String>,
    /// Register receiving mutated input byte length.
    pub input_len_reg: Option<String>,
    /// Stop addresses terminating each fuzz iteration.
    pub stop_at: Option<Vec<HexAddr>>,
    /// Guest address receiving mutated input buffer.
    pub input_at: Option<HexAddr>,
    /// Maximum mutated input byte length (`1..=65536`).
    #[schemars(range(min = 1, max = 65_536))]
    pub input_max_len: Option<usize>,
    /// Maximum fuzzing iterations (`1..=100000`).
    #[schemars(range(min = 1, max = 100_000))]
    pub max_iters: Option<u64>,
    /// Maximum instructions per iteration (`1..=1000000`).
    #[schemars(range(min = 1, max = 1_000_000))]
    pub max_insns_per_iter: Option<u64>,
    /// Deterministic PRNG seed.
    pub seed: Option<u64>,
    /// Enable Tier-1/2 JIT (forbidden under `--secure`).
    pub use_jit: Option<bool>,
    /// Alias for `use_jit`.
    pub jit: Option<bool>,
    /// Enable CmpLog dictionary feedback.
    pub enable_cmplog: Option<bool>,
    /// Enable corpus splicing.
    pub enable_splice: Option<bool>,
    /// Stop campaign immediately after the first crash.
    pub stop_on_first_crash: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}
