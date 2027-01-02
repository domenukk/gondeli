// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strongly-typed argument structs for all 31 flat legacy (`McpProfile::Full`) MCP tools.
//!
//! Replaces the hand-written JSON-literal schemas formerly in `mcp_schemas.rs` with auto-derived
//! `schemars::JsonSchema` + `serde::Deserialize` types.

use std::collections::BTreeMap;

use gndli_query::{DiffInput, PinnedSpan};
use gndli_sleigh::SpecModel;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::agents::SpecSynthProbe;
use crate::mcp_types::{
    BinaryInputArgs, BudgetArgs, FuncSelector, HexAddr, SchemaAny, SchemaArray, SchemaObject,
};
use crate::mcp_v2_args::{
    BatchOpInput, EndianArg, ProtoParamInput, RungsInput, SysBoardPreset, TaintMemRangeInput,
};
use crate::session_verify_dyn::F4ParityPair;
use crate::types_parse::TypeSpec;

/// Parameters for `load_binary`.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct LoadBinaryArgs {
    /// Binary input source (`path`, `hex`, or `base64`).
    #[serde(flatten)]
    pub input: BinaryInputArgs,
    /// Base load address override.
    pub base: Option<HexAddr>,
    /// Architecture override.
    pub arch: Option<String>,
    /// Endianness override (`little|big|le|be`).
    #[schemars(with = "Option<EndianArg>")]
    pub endian: Option<String>,
    /// SLEIGH processors directory (rejected under `--secure`).
    pub sleigh_dir: Option<String>,
    /// `.gisa` cache directory (rejected under `--secure`).
    pub cache_dir: Option<String>,
    /// Packed lift-cache directory.
    pub lift_cache_dir: Option<String>,
    /// Type-archive search directory.
    pub type_archive_dir: Option<String>,
    /// Explicit `.h`/`.gdt` type-archive paths.
    pub type_archives: Option<Vec<String>>,
    /// Optional PDB file path for PE binaries.
    pub pdb_path: Option<String>,
    /// Auto-load matching `.gdt` archives after load.
    pub auto_types: Option<bool>,
    /// Alias for `auto_types`.
    pub auto: Option<bool>,
    /// Apply imported prototypes to matching functions.
    pub apply_to_functions: Option<bool>,
    /// Maximum types imported from archives.
    #[schemars(range(min = 1))]
    pub max_types: Option<usize>,
    /// Load DWARF debug info and line tables.
    pub load_dwarf: Option<bool>,
    /// Automatically resolve and attach a matching SLEIGH ISA.
    pub auto_isa: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `project_info`.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ProjectInfoArgs {
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `list_functions`.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ListFunctionsArgs {
    /// Filter by exact entry address.
    pub addr: Option<HexAddr>,
    /// Case-insensitive name substring filter.
    pub filter: Option<String>,
    /// Minimum function byte size.
    pub min_size: Option<u64>,
    /// Opaque pagination cursor.
    pub cursor: Option<String>,
    /// Maximum items per page (`1..=500`).
    #[schemars(range(min = 1, max = 500))]
    pub limit: Option<usize>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `list_symbols`.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ListSymbolsArgs {
    /// Filter by exact symbol address.
    pub addr: Option<HexAddr>,
    /// Filter by symbol kind (`function|data|import|export|label|unknown`).
    pub kind: Option<String>,
    /// Case-insensitive name substring filter.
    pub filter: Option<String>,
    /// Opaque pagination cursor.
    pub cursor: Option<String>,
    /// Maximum items per page (`1..=500`).
    #[schemars(range(min = 1, max = 500))]
    pub limit: Option<usize>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `list_strings`.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ListStringsArgs {
    /// Minimum printable ASCII string length (`2..=1024`).
    #[schemars(range(min = 2, max = 1024))]
    pub min_len: Option<usize>,
    /// Optional substring filter.
    pub filter: Option<String>,
    /// Opaque pagination cursor.
    pub cursor: Option<String>,
    /// Maximum items per page (`1..=500`).
    #[schemars(range(min = 1, max = 500))]
    pub limit: Option<usize>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `list_segments`.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ListSegmentsArgs {
    /// Opaque pagination cursor.
    pub cursor: Option<String>,
    /// Maximum items per page (`1..=500`).
    #[schemars(range(min = 1, max = 500))]
    pub limit: Option<usize>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `read_bytes`.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct ReadBytesArgs {
    /// Starting virtual address.
    pub addr: HexAddr,
    /// Number of bytes to read (`1..=4096`).
    #[schemars(range(min = 1, max = 4096))]
    pub len: usize,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `source_overlay`.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct SourceOverlayArgs {
    /// Target function name or address.
    pub func: Option<FuncSelector>,
    /// Optional 1-based line number query.
    #[schemars(range(min = 1))]
    pub line: Option<u32>,
    /// Optional address query.
    pub addr: Option<HexAddr>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `set_symbol`.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct SetSymbolArgs {
    /// Target symbol address.
    pub addr: HexAddr,
    /// New symbol name.
    pub name: String,
    /// Optional symbol kind.
    #[serde(default)]
    pub kind: Option<String>,
    /// Optional byte size.
    #[serde(default)]
    pub size: Option<u64>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `set_comment`.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct SetCommentArgs {
    /// Target address.
    pub addr: HexAddr,
    /// Comment text.
    pub text: String,
    /// Optional annotation key (default `"comment"`).
    #[serde(default)]
    pub key: Option<String>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `set_type`.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct SetTypeArgs {
    /// Type specification (C-like string or structured object).
    #[serde(rename = "type")]
    #[schemars(with = "SchemaAny")]
    pub ty: TypeSpec,
    /// Optional target function selector.
    #[serde(default)]
    pub func: Option<FuncSelector>,
    /// Alias for `func`.
    #[serde(default)]
    pub target: Option<FuncSelector>,
    /// Optional target address.
    #[serde(default)]
    pub addr: Option<HexAddr>,
    /// Optional target symbol name.
    #[serde(default)]
    pub symbol: Option<String>,
    /// Optional 0-based parameter index.
    #[serde(default)]
    pub param_index: Option<usize>,
    /// Optional 0-based stack-slot index.
    #[serde(default)]
    pub slot_index: Option<usize>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `set_prototype`.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct SetPrototypeArgs {
    /// Optional target function selector.
    #[serde(default)]
    pub func: Option<FuncSelector>,
    /// Alias for `func`.
    #[serde(default)]
    pub target: Option<FuncSelector>,
    /// Optional target entry address.
    #[serde(default)]
    pub addr: Option<HexAddr>,
    /// Return type specification.
    #[schemars(with = "SchemaAny")]
    pub ret: TypeSpec,
    /// Ordered parameter specifications.
    #[schemars(with = "SchemaArray")]
    pub params: Vec<ProtoParamInput>,
    /// Whether the function is variadic.
    #[serde(default)]
    pub variadic: bool,
    /// Optional calling convention override.
    #[serde(default)]
    pub calling_conv: Option<String>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `batch_mutate`.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct BatchMutateArgs {
    /// Ordered atomic list of mutation operations.
    #[schemars(with = "SchemaArray")]
    pub ops: Vec<BatchOpInput>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `run_gndql`.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct RunGndqlArgs {
    /// Stratified-Datalog GNDQL query string.
    pub query: String,
    /// Maximum result rows (`1..=10000`).
    #[serde(default)]
    #[schemars(range(min = 1, max = 10_000))]
    pub limit: Option<usize>,
    /// Maximum fixpoint iterations (`1..=10000`).
    #[serde(default)]
    #[schemars(range(min = 1, max = 10_000))]
    pub max_iterations: Option<usize>,
    /// Maximum derived facts (`1..=1000000`).
    #[serde(default)]
    #[schemars(range(min = 1, max = 1_000_000))]
    pub max_facts: Option<usize>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `cwe_scan`.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct CweScanArgs {
    /// Run F1->F3 concrete promotion.
    pub promote_f3: Option<bool>,
    /// Enable Z3 solver (forbidden under `--secure`).
    pub use_z3: Option<bool>,
    /// Alias for `use_z3`.
    pub z3: Option<bool>,
    /// Enable Bitwuzla solver (forbidden under `--secure`).
    pub use_bitwuzla: Option<bool>,
    /// Alias for `use_bitwuzla`.
    pub bitwuzla: Option<bool>,
    /// Deduplicate findings by Jaccard similarity.
    pub dedup: Option<bool>,
    /// Jaccard similarity threshold (`0.0..=1.0`).
    pub dedup_threshold: Option<f64>,
    /// Ground backticked finding identifiers against function symbols, disassembly/Mid-IR, or decompiled output (when allowed).
    pub ground_identifiers: Option<bool>,
    /// Pagination cursor.
    pub cursor: Option<String>,
    /// Maximum items per page (`1..=500`).
    #[schemars(range(min = 1, max = 500))]
    pub limit: Option<usize>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `symbex_reach`.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct SymbexReachArgs {
    /// Target function selector.
    pub func: FuncSelector,
    /// Target CFG block ID.
    #[serde(default)]
    pub target_block: Option<u64>,
    /// Target virtual address.
    #[serde(default)]
    pub addr: Option<HexAddr>,
    /// Enable Z3 solver (forbidden under `--secure`).
    #[serde(default)]
    pub use_z3: Option<bool>,
    /// Alias for `use_z3`.
    #[serde(default)]
    pub z3: Option<bool>,
    /// Enable Bitwuzla solver (forbidden under `--secure`).
    #[serde(default)]
    pub use_bitwuzla: Option<bool>,
    /// Alias for `use_bitwuzla`.
    #[serde(default)]
    pub bitwuzla: Option<bool>,
    /// Maximum paths (`1..=4096`).
    #[serde(default)]
    #[schemars(range(min = 1, max = 4096))]
    pub max_paths: Option<usize>,
    /// Maximum path depth (`1..=512`).
    #[serde(default)]
    #[schemars(range(min = 1, max = 512))]
    pub max_depth: Option<usize>,
    /// Solver timeout in milliseconds (`1..=30000`).
    #[serde(default)]
    #[schemars(range(min = 1, max = 30_000))]
    pub timeout_ms: Option<u64>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `verify_rungs`.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct VerifyRungsArgs {
    /// Rung names (`["f0", ...]` or `"f0,f1"`).
    #[schemars(with = "Option<Vec<String>>")]
    pub rungs: Option<RungsInput>,
    /// Target function selector.
    pub func: Option<FuncSelector>,
    /// Candidate function selector.
    pub cand_func: Option<FuncSelector>,
    /// Optional pinned spans.
    #[schemars(with = "Option<SchemaArray>")]
    pub cand_spans: Option<Vec<PinnedSpan>>,
    /// Enable Z3 solver (forbidden under `--secure`).
    pub use_z3: Option<bool>,
    /// Alias for `use_z3`.
    pub z3: Option<bool>,
    /// `F3` differential input vectors (`{"args": {"arg0": 1}}`); defaults are used when empty.
    #[schemars(with = "Option<SchemaArray>")]
    pub f3_inputs: Option<Vec<DiffInput>>,
    /// Per-run instruction budget for `F3`/`F4` (`1..=50000000`).
    pub max_insns: Option<u64>,
    /// `F4` TTD checkpoint interval (instructions).
    pub f4_checkpoint_interval: Option<u64>,
    /// Pre-recorded `F4` TTD parity runs (`{"orig": {...}, "cand": {...}}`).
    #[schemars(with = "Option<SchemaObject>")]
    pub f4_parity: Option<F4ParityPair>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `emu_run`.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct EmuRunArgs {
    /// Optional raw code hex bytes.
    pub hex: Option<String>,
    /// Base load address.
    pub base: Option<HexAddr>,
    /// Architecture override.
    pub arch: Option<String>,
    /// Entry-point address.
    pub entry: Option<HexAddr>,
    /// Initial register overrides.
    pub regs: Option<BTreeMap<String, HexAddr>>,
    /// Maximum instructions (`1..=10000000`).
    #[schemars(range(min = 1, max = 10_000_000))]
    pub max_insns: Option<u64>,
    /// Record TTD history.
    pub record_ttd: Option<bool>,
    /// Enable Tier-1/2 JIT (forbidden under `--secure`).
    pub use_jit: Option<bool>,
    /// Alias for `use_jit`.
    pub jit: Option<bool>,
    /// Keep Tier-0 trace collector active.
    pub trace_enabled: Option<bool>,
    /// Reset emulator before running.
    pub reset: Option<bool>,
    /// Attach Linux user-mode syscall environment.
    pub linux_user: Option<bool>,
    /// Hex-encoded mock `stdin`.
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
    /// Explicit allocator overrides.
    pub alloc_fns: Option<Vec<String>>,
    /// Enable UBSan alignment checks.
    pub ubsan_align: Option<bool>,
    /// Trap on first UBSan violation.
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
    /// Include JIT counters in summary.
    pub jit_stats: Option<bool>,
    /// Inline sandboxed Lua 5.4 hook script (allowed in `--secure` under non-JIT `--features lua`).
    pub lua_script: Option<String>,
    /// Path to sandboxed Lua 5.4 hook script (forbidden under `--secure` over MCP).
    pub lua_path: Option<String>,
    /// Lua fuel limit (`>= 1`).
    #[schemars(range(min = 1))]
    pub lua_fuel: Option<u64>,
    /// Enable pure in-memory virtual filesystem and `coroutine` for Lua (zero host disk access; allowed in `--secure`).
    #[serde(default)]
    pub lua_memfs: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `emu_snapshot`.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct EmuSnapshotArgs {
    /// Snapshot action (`create|restore|list`).
    pub action: String,
    /// Optional snapshot name.
    #[serde(default)]
    pub name: Option<String>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `ttd_seek`.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct TtdSeekArgs {
    /// TTD action (`seek|reverse_step|reverse_watchpoint`).
    pub action: String,
    /// Target instruction count for `seek`.
    #[serde(default)]
    pub icount: Option<u64>,
    /// Reverse step count for `reverse_step`.
    #[serde(default)]
    #[schemars(range(min = 1))]
    pub count: Option<u64>,
    /// Watchpoint address.
    #[serde(default)]
    pub addr: Option<HexAddr>,
    /// Watchpoint byte size.
    #[serde(default)]
    #[schemars(range(min = 1))]
    pub size: Option<u64>,
    /// Watchpoint write (`true`) vs read (`false`).
    #[serde(default)]
    pub is_write: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `symbiosis_commit`.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct SymbiosisCommitArgs {
    /// Clear dynamic trace after committing (`true` by default).
    pub clear_trace: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `sys_boot`.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct SysBootArgs {
    /// Board preset name.
    #[schemars(with = "SysBoardPreset")]
    pub board: String,
    /// Primary chip raw hex image.
    #[serde(default)]
    pub hex: Option<String>,
    /// Secondary coprocessor hex image.
    #[serde(default)]
    pub coproc_hex: Option<String>,
    /// Entry-point override.
    #[serde(default)]
    pub entry: Option<HexAddr>,
    /// Load address override.
    #[serde(default)]
    pub load_addr: Option<HexAddr>,
    /// Scheduling quanta (`1..=10000`).
    #[serde(default)]
    #[schemars(range(min = 1, max = 10_000))]
    pub quanta: Option<u64>,
    /// Enable Tier-1/2 JIT (forbidden under `--secure`).
    #[serde(default)]
    pub use_jit: Option<bool>,
    /// Alias for `use_jit`.
    #[serde(default)]
    pub jit: Option<bool>,
    /// Single dynamic plugin path (forbidden under `--secure`).
    #[serde(default)]
    pub plugin: Option<String>,
    /// List of dynamic plugin paths (forbidden under `--secure`).
    #[serde(default)]
    #[schemars(length(max = 16))]
    pub plugins: Option<Vec<String>>,
    /// Hardware fault-tolerance and timing/speculation verification mode (glitch, rowhammer, weakmem, spectre, dma-toctou, stale-iotlb, revizor, ct).
    #[serde(default)]
    pub attack: Option<String>,
    /// Inline Lua 5.4 script (allowed in `--secure` under non-JIT `--features lua`).
    #[serde(default)]
    pub lua_script: Option<String>,
    /// Path to Lua 5.4 script (forbidden under `--secure` over MCP).
    #[serde(default)]
    pub lua_path: Option<String>,
    /// Lua fuel limit (`>= 1`).
    #[serde(default)]
    #[schemars(range(min = 1))]
    pub lua_fuel: Option<u64>,
    /// Enable pure in-memory virtual filesystem and `coroutine` for Lua (zero host disk access; allowed in `--secure`).
    #[serde(default)]
    pub lua_memfs: Option<bool>,
    /// SLEIGH processors directory (rejected under `--secure`).
    #[serde(default)]
    pub sleigh_dir: Option<String>,
    /// `.gisa` cache directory (rejected under `--secure`).
    #[serde(default)]
    pub cache_dir: Option<String>,
    /// Optional Linux kernel hex bytes.
    #[serde(default)]
    pub kernel_hex: Option<String>,
    /// Optional initrd hex bytes.
    #[serde(default)]
    pub initrd_hex: Option<String>,
    /// Optional kernel command line.
    #[serde(default)]
    pub cmdline: Option<String>,
    /// Optional DTB hex bytes.
    #[serde(default)]
    pub dtb_hex: Option<String>,
    /// Optional SMP vCPU count (`1..=64`).
    #[serde(default)]
    pub num_cpus: Option<u32>,
    /// Optional execution mode (`"el1"`, `"el2"`, `"mttcg"`).
    #[serde(default)]
    pub exec_mode: Option<String>,
    /// Optional target chip ID for Lua/peripheral attachment.
    #[serde(default)]
    pub chip_id: Option<u16>,
    /// Enable Kernel Address Sanitizer (KASAN) shadow-memory checks.
    #[serde(default)]
    pub kasan: Option<bool>,
    /// Enable Kernel Memory Sanitizer (KMSAN) uninitialized-read checks.
    #[serde(default)]
    pub kmsan: Option<bool>,
    /// Enable Kernel Thread Sanitizer (KTSAN) data-race checks.
    #[serde(default)]
    pub ktsan: Option<bool>,
    /// Enable kernel memory-leak scanner (kmemleak) sweep at exit.
    #[serde(default)]
    pub kmemleak: Option<bool>,
    /// Optional total instruction step budget across all board chips.
    #[serde(default)]
    #[schemars(range(min = 1))]
    pub max_steps: Option<u64>,
    /// Optional wall-clock execution timeout in milliseconds.
    #[serde(default)]
    #[schemars(range(min = 1))]
    pub timeout_ms: Option<u64>,
    /// Optional guest RAM ceiling in MiB (capped at 256 MiB under `--secure`).
    #[serde(default)]
    #[schemars(range(min = 1, max = 4096))]
    pub max_ram_mb: Option<u64>,
    /// Enable deterministic in-memory multi-chip TTD checkpoint recording.
    #[serde(default)]
    pub record_ttd: Option<bool>,
    /// Optional host TAP interface name (forbidden under `--secure`).
    #[serde(default)]
    pub tap: Option<String>,
    /// Enable host SLIRP network egress (forbidden under `--secure`).
    #[serde(default)]
    pub slirp: Option<bool>,
    /// Optional host 9p share spec `DIR[:ro|:rw]` (forbidden under `--secure`).
    #[serde(default)]
    pub share_9p: Option<String>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for read-only `export_c` (anti-gaming: rejects host path/out keys).
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct ExportCArgs {
    /// Optional function name prefix.
    pub fn_prefix: Option<String>,
    /// Include `.h` header text (`true` by default).
    pub include_header: Option<bool>,
    /// Include `.c` source text (`true` by default).
    pub include_source: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for read-only `export_rs` (anti-gaming: rejects host path/out keys).
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct ExportRsArgs {
    /// Optional function name prefix.
    pub fn_prefix: Option<String>,
    /// Emit `fn main()` wrapper.
    pub emit_main_wrapper: Option<bool>,
    /// Include `.rs` source text (`true` by default).
    pub include_source: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `wavefront_next`.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct WavefrontNextArgs {
    /// Maximum batch byte estimate (`>= 64`).
    #[schemars(range(min = 64))]
    pub max_batch_bytes: Option<usize>,
    /// Maximum functions per batch (`1..=256`).
    #[schemars(range(min = 1, max = 256))]
    pub max_batch_funcs: Option<usize>,
    /// Reset wavefront scheduler before claiming.
    pub reset: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `wavefront_complete`.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct WavefrontCompleteArgs {
    /// Lease token returned by `wavefront_next`.
    pub token: String,
    /// Release lease without marking complete.
    #[serde(default)]
    pub release: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `loader_agent_analyze`.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct LoaderAgentAnalyzeArgs {
    /// Binary input source (`path`, `hex`, or `base64`).
    #[serde(flatten)]
    pub input: BinaryInputArgs,
    /// Optional architecture hint.
    pub arch: Option<String>,
    /// Optional endianness hint (`little|big|le|be`).
    #[schemars(with = "Option<EndianArg>")]
    pub endian: Option<String>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `spec_synth_validate`.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct SpecSynthValidateArgs {
    /// Declarative `SpecModel` JSON object.
    #[schemars(with = "SchemaObject")]
    pub model: SpecModel,
    /// Optional probe vectors.
    #[serde(default)]
    #[schemars(with = "Option<SchemaObject>")]
    pub probe: Option<SpecSynthProbe>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Parameters for `deobf_probe`.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct DeobfProbeArgs {
    /// Target function selector.
    pub func: FuncSelector,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}
