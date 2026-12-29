//! Zero-dependency command-line argument parser for `gndli`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use gndli_agent::gndli_sleigh::{DisasmMode, DisasmSyntax};
use gndli_agent::{
    DecompilePolicy, IrOutputMode, McpProfile, SandboxMode, StaticStdlibMode, ToolGroup,
};
use gndli_core::ArchId;
use gndli_loader::DiffMode;

pub use crate::args_patch::{AsmArgs, AsmOutputFormat, InjectPayload, PatchAction, PatchArgs};
use crate::args_patch::{parse_asm, parse_patch};
use crate::args_srv::{parse_collab, parse_mcp, parse_sys, parse_web};
use crate::args_sub::{
    GlobalPolicy, parse_decompile, parse_diff, parse_disasm, parse_emu, parse_info, parse_ir,
    parse_load, parse_query, parse_unpack, parse_verify,
};
pub use crate::args_v2::{
    FuzzArgs, FuzzEngine, ProjectAction, QueryFormat, RehostArgs, RehostProfileFormat, ServeTarget,
};
use crate::args_v2::{parse_fuzz, parse_project, parse_rehost, parse_serve};
pub use crate::args_world::{
    DEFAULT_WORLD_BIND, DEFAULT_WORLD_QUANTA, WorldCommand, WorldInspectSnapshotArgs, WorldRunArgs,
    WorldServeArgs, WorldStatusArgs,
};
use crate::commands_objdump::parse_objdump;
pub use crate::commands_objdump::{DEFAULT_OBJDUMP_MAX_INSNS, ObjdumpArgs, ObjdumpSyntax};
pub use crate::commands_rewrite::RewriteArgs;
use crate::commands_rewrite::parse_rewrite;
use crate::commands_run::parse_run;
pub use crate::commands_run::{DEFAULT_RUN_MAX_INSNS, RunArgs};
pub use crate::commands_spec::InstallBinsMode;
pub use crate::commands_w2::{
    AnnotateArgs, DaemonArgs, DebugRcaArgs, OutputFormat, SpecAction, SpecArgs,
};
use crate::commands_w2::{parse_debug, parse_spec};
pub use crate::docs_gen::usage;
use crate::error::CliError;
pub use crate::obs::{EmuObservabilityFlags, SanitizeMode};

/// Canonical ordered list of all top-level CLI subcommands (checked against `docs/CLI.md`).
pub const ALL_SUBCOMMANDS: &[&str] = &[
    "info",
    "load",
    "disasm",
    "ir",
    "decompile",
    "emu",
    "run",
    "sys",
    "world",
    "query",
    "verify",
    "diff",
    "unpack",
    "patch",
    "rewrite",
    "asm",
    "fuzz",
    "rehost",
    "serve",
    "project",
    "mcp",
    "collab",
    "web",
    "debug",
    "spec",
    "objdump",
];

/// Environment variable providing the SLEIGH processor specification directory.
pub const SLEIGH_DIR_ENV: &str = "GONDELI_SLEIGH_DIR";

/// Secondary environment variable providing a Ghidra `Processors` SLEIGH specification directory.
pub const GHIDRA_SLA_DIR_ENV: &str = "GONDELI_GHIDRA_SLA_DIR";

/// Default maximum instruction count for `disasm`.
pub const DEFAULT_DISASM_COUNT: usize = 64;

/// Default maximum instruction count for `emu`.
pub const DEFAULT_EMU_MAX_INSNS: u64 = 10_000;

/// Default scheduling quanta for `sys`.
pub const DEFAULT_SYS_QUANTA: u64 = 20;

/// Default MCP response byte budget.
pub const DEFAULT_MCP_MAX_BYTES: usize = 16_384;

/// Output format for the `decompile` subcommand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecompileFormat {
    /// Structured C11 output.
    C,
    /// Structured Rust-like output.
    Rs,
    /// Machine-readable JSON payload with metrics and source map.
    Json,
    /// Read-only multi-file C11 export written to `--out` (or stdout preview).
    ExportC,
    /// Compilable Rust Edition 2024 export written to `--out` (or stdout preview).
    ExportRs,
}

impl DecompileFormat {
    pub(crate) fn parse(raw: &str) -> Result<Self, CliError> {
        match raw.to_ascii_lowercase().as_str() {
            "c" | "c11" => Ok(Self::C),
            "rs" | "rust" => Ok(Self::Rs),
            "json" => Ok(Self::Json),
            "export-c" => Ok(Self::ExportC),
            "export-rs" => Ok(Self::ExportRs),
            other => Err(CliError::usage(format!(
                "invalid --format `{other}` (expected c, rs, json, export-c, or export-rs)"
            ))),
        }
    }

    /// Return the canonical lowercase name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::C => "c",
            Self::Rs => "rs",
            Self::Json => "json",
            Self::ExportC => "export-c",
            Self::ExportRs => "export-rs",
        }
    }
}

/// Supported full-system board presets for the `sys` subcommand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysBoard {
    /// AArch64 virt machine (EL1).
    Aarch64Virt,
    /// AArch64 virt hypervisor machine (EL2 + Stage-2 + vGIC).
    Aarch64VirtEl2,
    /// ARMv7-A 32-bit virt machine.
    ArmVirt,
    /// RISC-V 64-bit virt machine.
    Riscv64Virt,
    /// ARM Cortex-M33 with TrustZone.
    CortexM33Tz,
    /// Dual-chip SoC preset.
    DualChipSoc,
    /// x86_64 PC preset (RAM, NS16550A/COM1, LAPIC, I/O APIC, paging, SMM).
    X86_64Pc,
}

impl SysBoard {
    pub(crate) fn parse(raw: &str) -> Result<Self, CliError> {
        match raw.to_ascii_lowercase().as_str() {
            "aarch64_virt" => Ok(Self::Aarch64Virt),
            "aarch64_virt_el2" => Ok(Self::Aarch64VirtEl2),
            "arm_virt" => Ok(Self::ArmVirt),
            "riscv64_virt" => Ok(Self::Riscv64Virt),
            "cortex_m33_tz" => Ok(Self::CortexM33Tz),
            "dual_chip_soc" => Ok(Self::DualChipSoc),
            "x86_64_pc" => Ok(Self::X86_64Pc),
            other => Err(CliError::usage(format!(
                "unknown board `{other}` (expected aarch64_virt, aarch64_virt_el2, arm_virt, riscv64_virt, cortex_m33_tz, dual_chip_soc, or x86_64_pc)"
            ))),
        }
    }

    /// Return the canonical board identifier expected by `gndli-agent` / `gndli-system`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Aarch64Virt => "aarch64_virt",
            Self::Aarch64VirtEl2 => "aarch64_virt_el2",
            Self::ArmVirt => "arm_virt",
            Self::Riscv64Virt => "riscv64_virt",
            Self::CortexM33Tz => "cortex_m33_tz",
            Self::DualChipSoc => "dual_chip_soc",
            Self::X86_64Pc => "x86_64_pc",
        }
    }
}

/// Query source selector for the `query` subcommand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueryMode {
    /// Read a GNDQL query from the given file path.
    File(PathBuf),
    /// Execute an inline GNDQL query expression.
    Expr(String),
    /// Run the built-in CWE vulnerability scan pack.
    CweScan,
    /// Run bounded concolic symbolic execution targeting a function (or `func:addr` site).
    SymbexTarget {
        /// Function name or address selector.
        func: String,
        /// Optional target instruction address (defaults to function return when omitted).
        target_addr: Option<String>,
    },
    /// Run snapshot-seeded concolic symbolic execution from a `LiveSeedState` JSON file.
    SymbexSnapshot {
        /// Path to the serialized `LiveSeedState` JSON file.
        seed_path: PathBuf,
        /// Optional target instruction address (defaults to function return when omitted).
        target_addr: Option<String>,
        /// Extra SLEIGH register names to mark symbolic.
        symbolic_regs: Vec<String>,
        /// Replay every solved witness on a fresh emulator to verify reachability.
        verify_replay: bool,
    },
    /// Run taint-guided concolic exploration with LUT auto-concretization.
    TaintConcolic {
        /// Optional target instruction address (defaults to function return when omitted).
        target_addr: Option<String>,
    },
    /// Run a fleet-wide GNDQL query or CWE scan over a persisted `FleetIndex` directory.
    Fleet {
        /// Directory holding the read-only `FleetIndex` store.
        index_dir: PathBuf,
        /// Optional inline GNDQL query expression (runs the CWE suite when omitted).
        expr: Option<String>,
        /// Explicitly run the built-in fleet CWE scan suite.
        cwe_scan: bool,
    },
    /// Extract a bounded backward/forward CPG program slice seeded at an address.
    CpgSlice(gndli_agent::CpgSliceRequest),
    /// Scan executable segments for ROP/JOP/syscall tail gadgets (`--rop`).
    Rop {
        /// Optional maximum prefix byte window scanned backwards from each tail.
        max_prefix: Option<usize>,
        /// Optional maximum number of gadgets emitted.
        max_gadgets: Option<usize>,
    },
    /// Scan loaded segments for well-known cryptographic constants (`--crypto-scan`).
    CryptoScan,
}

/// Options for `gndli info`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InfoArgs {
    /// Path to the binary image.
    pub binary: PathBuf,
    /// Optional base address override.
    pub base: Option<u64>,
    /// Optional architecture override (required for unrecognized raw blobs).
    pub arch: Option<ArchId>,
    /// Repeatable masked-byte patterns (`--scan-pattern PAT`) scanned via `BytePattern`.
    pub scan_patterns: Vec<String>,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

/// Options for `gndli load`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadArgs {
    /// Path to the binary image.
    pub binary: PathBuf,
    /// Optional write-ahead log file path.
    pub wal: Option<PathBuf>,
    /// Optional base address override.
    pub base: Option<u64>,
    /// Optional architecture override (required for unrecognized raw blobs).
    pub arch: Option<ArchId>,
    /// Optional C-header (`.h`) or Ghidra `.gdt` type archive paths to import on load.
    pub type_archives: Vec<PathBuf>,
    /// Optional FID database (JSON `FidIndex` or reference binary) for `LIB:*` demarcation.
    pub fid_db: Option<PathBuf>,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

/// Options for `gndli disasm`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisasmArgs {
    /// Path to the binary image (empty when `hex` or `stdin` is supplied).
    pub binary: PathBuf,
    /// Optional raw hexadecimal bytes to disassemble without an input file (requires `arch`).
    pub hex: Option<String>,
    /// Read raw hex or binary bytes from stdin for standalone disassembly (requires `arch`).
    pub stdin: bool,
    /// Optional architecture override (required when `hex` or `stdin` is supplied).
    pub arch: Option<ArchId>,
    /// Optional raw SLEIGH language ID or alias for standalone `Disassembler` (e.g. `MIPS:BE:32:default`).
    pub arch_spec: Option<String>,
    /// Optional base virtual address for `--hex`/`--stdin` mode (defaults to `0`).
    pub addr: Option<u64>,
    /// Optional function name or address selector.
    pub func: Option<String>,
    /// Maximum number of instructions to disassemble.
    pub count: usize,
    /// Display syntax flavor (`sleigh`, `intel`, or `att`).
    pub syntax: DisasmSyntax,
    /// Include Capstone-style structured `DisasmDetail` (groups, regs, operands, branch targets).
    pub detail: bool,
    /// Include flat SLEIGH P-Code operations for each instruction.
    pub pcode: bool,
    /// Emit raw data pseudo-instructions on decode failure instead of stopping.
    pub skip_data: bool,
    /// Decoder mode flags (`arm`, `thumb`, `16`, `32`, `64`, `le`, `be`).
    pub mode: DisasmMode,
    /// Optional SLEIGH processor directory override.
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory.
    pub cache: Option<PathBuf>,
    /// Optional persistent `PackedShardCache` directory for instruction lifting.
    pub lift_cache_dir: Option<PathBuf>,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

/// Options for `gndli ir`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IrArgs {
    /// Path to the binary image.
    pub binary: PathBuf,
    /// Function selector (`NAME`, `ADDR`, or `all`).
    pub func: String,
    /// IR output representation (`raw`, `opt`, or `pcode`).
    pub mode: IrOutputMode,
    /// Maximum instructions decoded when disassembling a raw address in `--pcode` mode.
    pub count: usize,
    /// Optional SLEIGH processor directory override.
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory.
    pub cache: Option<PathBuf>,
    /// Optional persistent `PackedShardCache` directory for instruction lifting.
    pub lift_cache_dir: Option<PathBuf>,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

/// Options for `gndli decompile`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecompileArgs {
    /// Path to the binary image.
    pub binary: PathBuf,
    /// Function selector (`NAME`, `ADDR`, or `all`).
    pub func: String,
    /// Desired output format.
    pub format: DecompileFormat,
    /// Output directory for `--format export-c`.
    pub out: Option<PathBuf>,
    /// Optional SLEIGH processor directory override.
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory.
    pub cache: Option<PathBuf>,
    /// Optional persistent `PackedShardCache` directory for instruction lifting.
    pub lift_cache_dir: Option<PathBuf>,
    /// Optional symbol/file prefix for exported C11 files.
    pub prefix: Option<String>,
    /// Optional C-header (`.h`) or Ghidra `.gdt` type archive paths to import before decompiling.
    pub type_archives: Vec<PathBuf>,
    /// Policy for statically linked CRT/libc function bodies (`keep`, `extern`, or `idiomatic`).
    pub static_stdlib_mode: StaticStdlibMode,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
    /// Active decompilation policy (`--no-decompile`).
    pub decompile_policy: DecompilePolicy,
}

/// Options for `gndli emu`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmuArgs {
    /// Path to the binary image.
    pub binary: PathBuf,
    /// Optional entry address override.
    pub entry: Option<u64>,
    /// Maximum instruction budget.
    pub max_insns: u64,
    /// Execute via Tier-1/2 JIT (`JitEngine`) when tracing/TTD are off.
    pub jit: bool,
    /// Optional TCP bind address (`<host:port>`, default loopback) for a GDB RSP stub.
    pub gdb: Option<String>,
    /// Optional output directory for synthetic DWARF source sidecars (`.c` + `.debug.elf` + `load.gdb`).
    pub gdb_source: Option<PathBuf>,
    /// Optional SLEIGH processor directory override.
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory.
    pub cache: Option<PathBuf>,
    /// Shared observability flags (`--strace`, `--trace-blocks`, `--drcov`, `--jit-stats`, `--record-ttd`, `--taint`, `--sanitize`).
    pub obs: EmuObservabilityFlags,
    /// Guest `argv[1..]` arguments supplied after `--`.
    pub argv: Vec<String>,
    /// Guest `KEY=VAL` environment entries supplied via repeatable `--env`.
    pub env: Vec<String>,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
    /// Active decompilation policy (`--no-decompile`), gating `--gdb-source` and `monitor decomp`.
    pub decompile_policy: DecompilePolicy,
}

/// Default display width when `gndli sys --workbench-ws` is enabled without `--display`.
pub const DEFAULT_DISPLAY_WIDTH: u32 = 640;

/// Default display height when `gndli sys --workbench-ws` is enabled without `--display`.
pub const DEFAULT_DISPLAY_HEIGHT: u32 = 480;

/// Maximum supported `gndli sys --display` width in pixels.
pub const MAX_DISPLAY_WIDTH: u32 = 1_920;

/// Maximum supported `gndli sys --display` height in pixels.
pub const MAX_DISPLAY_HEIGHT: u32 = 1_080;

/// Parsed `WxH` display resolution for `gndli sys --display`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplaySize {
    /// Width in pixels (`1..=1920`).
    pub width: u32,
    /// Height in pixels (`1..=1080`).
    pub height: u32,
}

impl Default for DisplaySize {
    fn default() -> Self {
        Self {
            width: DEFAULT_DISPLAY_WIDTH,
            height: DEFAULT_DISPLAY_HEIGHT,
        }
    }
}

/// Options for `gndli sys`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SysArgs {
    /// Board preset to boot.
    pub board: SysBoard,
    /// Optional raw image file loaded into the board.
    pub image: Option<PathBuf>,
    /// Optional Linux kernel image (`--kernel PATH`).
    pub kernel: Option<PathBuf>,
    /// Optional Linux initrd/initramfs image (`--initrd PATH`).
    pub initrd: Option<PathBuf>,
    /// Optional Linux kernel command line (`--cmdline STR`).
    pub cmdline: Option<String>,
    /// Optional custom Flattened Device Tree (`.dtb`) path (`--dtb PATH`).
    pub dtb: Option<PathBuf>,
    /// Optional SMP vCPU count (`--smp N`, `1..=64`).
    pub smp: Option<u32>,
    /// Optional execution mode override (`--exec-mode el1|el2` or `--el2`).
    pub exec_mode: Option<String>,
    /// Optional entry address override.
    pub entry: Option<u64>,
    /// Number of execution quanta to run (`0` runs unbounded in interactive mode).
    pub quanta: u64,
    /// Enable Tier-1/2 JIT (`ChipConfig::use_jit`) on the board chips.
    pub jit: bool,
    /// Optional TCP bind address (`<host:port>`, default loopback) for GDB RSP + TTD over MMIO.
    pub gdb: Option<String>,
    /// Optional output directory for synthetic DWARF source sidecars (`.c` + `.debug.elf` + `load.gdb`).
    pub gdb_source: Option<PathBuf>,
    /// Optional native `GndliPluginV1` `cdylib` peripheral plugin specs (`PATH` or `PATH@0xADDR`).
    pub plugins: Vec<String>,
    /// Optional loopback bind address (`HOST:PORT`) exposing `/workbench/ws` for live `VirtioGpu`
    /// `GDFB` frames, serial `GDTX`, and `GDKB`/`GDPT` input (default `640x480`; forbidden under `--secure`).
    pub workbench_ws: Option<String>,
    /// Run interactively in short slices until guest halt/shutdown, sleeping briefly when idle on WFI.
    pub interactive: bool,
    /// Optional display resolution (`WxH`, defaults to `640x480` when `--workbench-ws` or `--simplefb` is set).
    pub display: Option<DisplaySize>,
    /// Also attach/poll a RAM-backed `SimpleFb` framebuffer (XRGB8888 -> RGBA8888).
    pub simplefb: bool,
    /// Optional SLEIGH processor directory override.
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory.
    pub cache: Option<PathBuf>,
    /// Shared observability flags.
    pub obs: EmuObservabilityFlags,
    /// Enable kernel AddressSanitizer (`--kasan`) shadow-byte checks on guest RAM accesses.
    pub kasan: bool,
    /// Enable kernel MemorySanitizer (`--kmsan`) uninitialized-read checks on guest RAM accesses.
    pub kmsan: bool,
    /// Enable kernel ThreadSanitizer (`--ktsan`) cross-chip data-race detection.
    pub ktsan: bool,
    /// Enable kernel memory leak scanner (`--kmemleak`) sweep at boot completion.
    pub kmemleak: bool,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
    /// Active decompilation policy (`--no-decompile`), gating `--gdb-source` and `monitor decomp`.
    pub decompile_policy: DecompilePolicy,
}

/// Options for `gndli query`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryArgs {
    /// Path to the binary image (empty when `mode` is [`QueryMode::Fleet`]).
    pub binary: PathBuf,
    /// Query source (`--file`, `--expr`, `--cwe-scan`, or `--symbex-target`).
    pub mode: QueryMode,
    /// Optional SLEIGH processor directory override.
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory.
    pub cache: Option<PathBuf>,
    /// Promote `--cwe-scan` findings (`F1 -> F3`) via `PltStubHandler` + `SinkOracle`.
    pub promote_f3: bool,
    /// Use external `z3` SMT solver for `--symbex-target` or `--cwe-scan --promote-f3`
    /// (plain static GNDQL/CWE queries emit an explicit diagnostic note when set).
    pub z3: bool,
    /// Use external `bitwuzla` SMT solver (mutually exclusive with `--z3`; blocked in `--secure`).
    pub bitwuzla: bool,
    /// Output format (`text`, `json`, or `sarif` for `--cwe-scan`).
    pub format: QueryFormat,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

/// Options for `gndli unpack`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnpackArgs {
    /// Path to the packed input binary (UPX NRV2B/2D/2E).
    pub input: PathBuf,
    /// Destination path for the unpacked output binary.
    pub out: PathBuf,
    /// Ordered `--transform NAME[:ARG]` stage specs (empty selects UPX auto-unpack).
    pub transforms: Vec<String>,
    /// Emit structured JSON metadata.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

/// Options for `gndli verify`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyArgs {
    /// Path to the binary image.
    pub binary: PathBuf,
    /// Fidelity rungs to evaluate (e.g., `["f0", "f1"]`).
    pub rungs: Vec<String>,
    /// Optional target function selector (`NAME` or `ADDR`) for rung verification.
    pub func: Option<String>,
    /// Optional candidate function selector (`NAME` or `ADDR`) for equivalence rungs (`f2..f4`).
    pub candidate: Option<String>,
    /// Enable external `z3` SMT solver during rung verification (forbidden under `--secure`).
    pub use_z3: bool,
    /// Run sandboxed L0/L1/L2 recompilation verification via `VerifyRecompEngine`.
    pub recomp: bool,
    /// Recompilation build profile (`faithful`, `c11`, or `rust2024`).
    pub profile: String,
    /// Mark exported source as unverified (causes `VerifyRecompEngine` to downgrade `Pass` to `Inconclusive`).
    pub unverified_source: bool,
    /// Dynamic `F3`/`F4` rung options and the external `qemu-user` oracle.
    pub ext: crate::args_query_ext::VerifyExtArgs,
    /// Optional SLEIGH processor directory override.
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory.
    pub cache: Option<PathBuf>,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
    /// Active decompilation policy (`--no-decompile`).
    pub decompile_policy: DecompilePolicy,
}

/// Options for `gndli diff`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiffArgs {
    /// Path to the baseline binary.
    pub bin_a: PathBuf,
    /// Path to the comparison binary.
    pub bin_b: PathBuf,
    /// Diff engine mode (`fast` or `bsim`).
    pub mode: DiffMode,
    /// Optional FID database (JSON `FidIndex` or reference binary) for `LIB:*` demarcation and
    /// the `BSim` `FidMatch` stage.
    pub fid_db: Option<PathBuf>,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

/// Options for `gndli mcp`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McpArgs {
    /// Default response byte budget for MCP tools.
    pub max_bytes: usize,
    /// Optional SLEIGH processor directory override.
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory.
    pub cache: Option<PathBuf>,
    /// Optional persistent `PackedShardCache` directory for instruction lifting.
    pub lift_cache_dir: Option<PathBuf>,
    /// Advertised MCP tool profile (`v2` = 16 compact tools, `full` = 31 flat tools).
    pub profile: McpProfile,
    /// Optional `--tools` group allowlist (`None` enables all groups).
    pub tools: Option<BTreeSet<ToolGroup>>,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
    /// Active decompilation policy (`--no-decompile`).
    pub decompile_policy: DecompilePolicy,
}

/// Options for `gndli collab`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollabArgs {
    /// TCP bind address (defaults to loopback `127.0.0.1:8765`).
    pub bind: String,
    /// Maximum number of concurrent connected clients.
    pub max_clients: usize,
    /// Optional Gondeli `jj-lib` project directory for durable WAL->TOML->jj persistence and
    /// conflict-to-branch parking.
    pub project: Option<PathBuf>,
    /// Optional shared bearer token (falls back to `GNDLI_COLLAB_TOKEN` when omitted).
    pub token: Option<String>,
    /// Optional explicit allowlist of HTTP `Origin` headers.
    pub allow_origins: Vec<String>,
    /// Reject WebSocket upgrades that omit the HTTP `Origin` header.
    pub require_origin: bool,
    /// Allow binding to a non-loopback address (forbidden under `--secure`).
    pub allow_non_loopback: bool,
    /// Optional maximum incoming message payload size in bytes (capped at 4 MiB).
    pub max_payload: Option<usize>,
    /// Optional sustained inbound message rate limit per client (messages/sec).
    pub rate_limit_per_sec: Option<u32>,
    /// Emit structured JSON startup metadata.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

/// Options for `gndli web`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WebArgs {
    /// TCP bind address (defaults to loopback `127.0.0.1:8080`).
    pub bind: String,
    /// Root directory containing static web workbench files.
    pub static_dir: PathBuf,
    /// Optional `.wasm` binary override served at `/gndli_web.wasm`.
    pub wasm: Option<PathBuf>,
    /// Optional prebuilt `.gisa` directory or Ghidra `Processors` directory served under `/isa/`.
    pub isa_dir: Option<PathBuf>,
    /// Optional writable `.gisa` v3 cache directory for lazy exports from a `Processors` `--isa-dir`.
    pub isa_cache_dir: Option<PathBuf>,
    /// Optional single-directory local kernel/initrd catalog served under `/kernels/` (forbidden under `--secure`).
    pub kernels_dir: Option<PathBuf>,
    /// Allow binding to a non-loopback address (forbidden under `--secure`).
    pub allow_non_loopback: bool,
    /// Active decompilation policy (`--no-decompile`), propagated via `/gndli-config.json`.
    pub decompile_policy: DecompilePolicy,
    /// Emit structured JSON startup metadata.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

/// Parsed top-level CLI invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliCommand {
    /// Print top-level or subcommand help text.
    Help(Option<&'static str>),
    /// Print version string.
    Version,
    /// Inspect container metadata and summary counts.
    Info(InfoArgs),
    /// Load a binary into `ProgramDb` (optionally persisting to a WAL).
    Load(LoadArgs),
    /// Disassemble instructions.
    Disasm(DisasmArgs),
    /// Emit raw/optimized Mid-IR or flat SLEIGH P-Code.
    Ir(IrArgs),
    /// Decompile a function or export C11 sources.
    Decompile(DecompileArgs),
    /// Run user-mode emulation.
    Emu(EmuArgs),
    /// Run a static or dynamic Linux ELF via `LinuxUserEnv` (`qemu-user` mode).
    Run(RunArgs),
    /// Boot a full-system board preset.
    Sys(SysArgs),
    /// Run, inspect, or serve a multi-machine deterministic world.
    World(WorldCommand),
    /// Run a GNDQL query or built-in CWE scan.
    Query(QueryArgs),
    /// Run fidelity verification rungs.
    Verify(VerifyArgs),
    /// Diff two binaries deterministically.
    Diff(DiffArgs),
    /// Unpack a UPX-packed ELF using the pure-Rust NRV2B/2D/2E unpacker.
    Unpack(UnpackArgs),
    /// Patch a binary on disk, emit a BPS1 delta, or scan for code caves.
    Patch(PatchArgs),
    /// Rewrite an ELF64 (`x86_64`/`AArch64`) binary with `PT_LOAD` trampoline hooks.
    Rewrite(RewriteArgs),
    /// Assemble a single instruction using the deterministic pure-Rust `MiniAssembler`.
    Asm(AsmArgs),
    /// Run deterministic coverage-guided fuzzing over a binary.
    Fuzz(FuzzArgs),
    /// Run autonomous iterative firmware rehosting on a board preset.
    Rehost(RehostArgs),
    /// Launch a server (`mcp`, `web`, `collab`, `world`, or `daemon`).
    Serve(ServeTarget),
    /// Inspect project metadata or run reversible external `SourceMount` commands.
    Project(ProjectAction),
    /// Serve the stdio MCP v2 JSON-RPC protocol.
    Mcp(McpArgs),
    /// Run the RFC 6455 loopback collaboration WebSocket relay.
    Collab(CollabArgs),
    /// Run the loopback HTTP/1.1 static web workbench server.
    Web(WebArgs),
    /// Run deterministic crash root-cause analysis (`debug rca`).
    DebugRca(DebugRcaArgs),
    /// Validate, check frozen-base compatibility, or render a `SpecModel`.
    Spec(SpecArgs),
    /// Thin `objdump`-compatible drop-in (`-d`, `-f`, `-h`, `-t`, `-x`).
    Objdump(ObjdumpArgs),
}

/// Return `true` if `args` requests JSON output (used to format parse errors).
#[must_use]
pub fn wants_json<I, S>(args: I) -> bool
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let items: Vec<String> = args.into_iter().map(|s| s.as_ref().to_string()).collect();
    let mut subcmd: Option<&str> = None;
    let mut i = 0usize;
    while i < items.len() {
        let s = items[i].as_str();
        if s == "--" {
            break;
        }
        if s == "--json" {
            return true;
        }
        if s.starts_with('-') {
            let (flag, inline) = split_flag(s);
            if inline.is_none() && crate::sandbox_os::flag_takes_value_for(subcmd, flag) {
                i += 2;
                continue;
            }
        } else if subcmd.is_none() {
            subcmd = Some(s);
        }
        i += 1;
    }
    false
}

/// Return `true` if `rest` enables boolean flag `target` (skipping flag values and stopping at `--`).
fn wants_bool_flag_exact(rest: &[String], subcmd: &str, target: &str) -> bool {
    let mut i = 0usize;
    while i < rest.len() {
        let s = rest[i].as_str();
        if s == "--" {
            break;
        }
        if s.starts_with('-') {
            let (flag, inline) = split_flag(s);
            if flag == target {
                if inline.is_none_or(|v| v.eq_ignore_ascii_case("true")) {
                    return true;
                }
            } else if inline.is_none()
                && crate::sandbox_os::flag_takes_value_for(Some(subcmd), flag)
            {
                i += 2;
                continue;
            }
        }
        i += 1;
    }
    false
}

/// Resolve an explicit SLEIGH processor specification directory override from the CLI flag,
/// `GONDELI_SLEIGH_DIR`, or `GONDELI_GHIDRA_SLA_DIR`.
///
/// Intentionally omits `$XDG_DATA_HOME/gndli/specs`: callers pass the returned `Option<PathBuf>`
/// as a strict override (`explicit_sleigh_dir`), whereas XDG specs are a soft lookup that must
/// fall through to the compiled-in Tier-1 bundle and (outside `--secure`) on-demand auto-fetch
/// when a language is absent from a partial XDG directory.
#[must_use]
pub fn resolve_sleigh_dir_for(cli_flag: Option<&Path>, _sandbox: SandboxMode) -> Option<PathBuf> {
    if let Some(dir) = cli_flag.filter(|p| !p.as_os_str().is_empty()) {
        return Some(dir.to_path_buf());
    }
    for var in [SLEIGH_DIR_ENV, GHIDRA_SLA_DIR_ENV] {
        if let Some(val) = std::env::var_os(var).filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(val));
        }
    }
    None
}

/// Return `true` when an implicit ISA specification source is available without an explicit
/// `--sleigh-dir` or environment override: the compiled-in Tier-1 bundle, or (outside `--secure`)
/// an existing `$XDG_DATA_HOME/gndli/specs` directory or enabled on-demand spec auto-fetch.
#[must_use]
pub(crate) fn has_implicit_isa_source(sandbox: SandboxMode) -> bool {
    gndli_agent::session::bundled_specs_enabled()
        || (!sandbox.is_secure()
            && (gndli_agent::discover_xdg_specs_dir().is_some()
                || !gndli_agent::gndli_sleigh::is_spec_auto_fetch_disabled()))
}

/// Parse a `disasm --syntax` flavor (`sleigh`, `intel`, or `att`).
pub fn parse_disasm_syntax(raw: &str) -> Result<DisasmSyntax, CliError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "sleigh" => Ok(DisasmSyntax::Sleigh),
        "intel" => Ok(DisasmSyntax::Intel),
        "att" => Ok(DisasmSyntax::Att),
        other => Err(CliError::usage(format!(
            "invalid --syntax `{other}` (expected sleigh, intel, or att)"
        ))),
    }
}

/// Parse a comma-separated `disasm --mode` list (`arm`, `thumb`, `16`, `32`, `64`, `le`, `be`).
pub fn parse_disasm_mode(raw: &str) -> Result<DisasmMode, CliError> {
    let mut mode = DisasmMode::DEFAULT;
    let mut any = false;
    for part in raw.split(',') {
        let tok = part.trim().to_ascii_lowercase();
        if tok.is_empty() {
            return Err(CliError::usage(format!("empty entry in --mode `{raw}`")));
        }
        any = true;
        let bit = match tok.as_str() {
            "default" => DisasmMode::DEFAULT,
            "arm" | "a32" => DisasmMode::ARM,
            "thumb" | "t32" => DisasmMode::THUMB,
            "16" | "mode16" => DisasmMode::MODE16,
            "32" | "mode32" => DisasmMode::MODE32,
            "64" | "mode64" => DisasmMode::MODE64,
            "le" | "little" | "little-endian" => DisasmMode::LITTLE_ENDIAN,
            "be" | "big" | "big-endian" => DisasmMode::BIG_ENDIAN,
            other => {
                return Err(CliError::usage(format!(
                    "invalid --mode `{other}` (expected arm, thumb, 16, 32, 64, le, or be)"
                )));
            }
        };
        mode |= bit;
    }
    if !any {
        return Err(CliError::usage("--mode must not be empty"));
    }
    Ok(mode)
}

/// Parse a hexadecimal `u64` address or base offset (with optional `0x`/`0X` prefix).
pub fn parse_hex_u64(raw: &str, flag: &str) -> Result<u64, CliError> {
    let trimmed = raw.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if hex.is_empty() {
        return Err(CliError::usage(format!(
            "empty hexadecimal value for {flag}"
        )));
    }
    u64::from_str_radix(hex, 16)
        .map_err(|_err| CliError::usage(format!("invalid hexadecimal value `{raw}` for {flag}")))
}

/// Parse a target architecture name into an [`ArchId`].
pub fn parse_arch(raw: &str) -> Result<ArchId, CliError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "x86" | "i386" | "i686" => Ok(ArchId::X86),
        "x86_64" | "x86-64" | "amd64" | "x64" => Ok(ArchId::X86_64),
        "arm" | "armv7" | "a32" => Ok(ArchId::Arm),
        "thumb" | "thumb2" | "t32" => Ok(ArchId::Thumb),
        "aarch64" | "arm64" | "a64" => Ok(ArchId::Aarch64),
        "riscv32" | "rv32" => Ok(ArchId::Riscv32),
        "riscv64" | "rv64" => Ok(ArchId::Riscv64),
        "mips32" | "mips" => Ok(ArchId::Mips32),
        "mips64" => Ok(ArchId::Mips64),
        other => Err(CliError::usage(format!(
            "unknown architecture `{other}` (expected x86, x86_64, arm, thumb, aarch64, riscv32, riscv64, mips32, or mips64)"
        ))),
    }
}

pub(crate) fn parse_usize(raw: &str, flag: &str) -> Result<usize, CliError> {
    raw.trim()
        .parse::<usize>()
        .map_err(|_err| CliError::usage(format!("invalid unsigned integer `{raw}` for {flag}")))
}

pub(crate) fn parse_u64(raw: &str, flag: &str) -> Result<u64, CliError> {
    raw.trim()
        .parse::<u64>()
        .map_err(|_err| CliError::usage(format!("invalid unsigned integer `{raw}` for {flag}")))
}

pub(crate) fn split_flag(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((k, v)) => (k, Some(v)),
        None => (arg, None),
    }
}

pub(crate) fn take_val(
    flag: &str,
    inline: Option<&str>,
    iter: &mut std::slice::Iter<'_, String>,
) -> Result<String, CliError> {
    if let Some(v) = inline {
        return Ok(v.to_string());
    }
    iter.next()
        .cloned()
        .ok_or_else(|| CliError::usage(format!("missing value for {flag}")))
}

pub(crate) fn take_positional(
    positionals: &mut std::vec::IntoIter<String>,
    name: &str,
) -> Result<String, CliError> {
    positionals
        .next()
        .ok_or_else(|| CliError::usage(format!("missing required argument <{name}>")))
}

pub(crate) fn reject_extra(positionals: &mut std::vec::IntoIter<String>) -> Result<(), CliError> {
    if let Some(extra) = positionals.next() {
        return Err(CliError::usage(format!("unexpected argument `{extra}`")));
    }
    Ok(())
}

/// Parse CLI arguments (excluding `argv[0]`) into a [`CliCommand`] along with resolved
/// [`GlobalPolicy`] flags (for exact `--secure-os` detection without misreading flag values).
pub(crate) fn parse_args_with_policy<I, S>(args: I) -> Result<(CliCommand, GlobalPolicy), CliError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let items: Vec<String> = args.into_iter().map(|s| s.as_ref().to_string()).collect();
    if items.is_empty() {
        return Err(CliError::usage(
            "no subcommand supplied (run `gndli --help` for usage)",
        ));
    }

    let mut global_json = false;
    let mut global_format: Option<OutputFormat> = None;
    let mut global_policy = GlobalPolicy::default();
    let mut idx = 0usize;
    while idx < items.len() {
        let raw = items[idx].as_str();
        let (flag, inline) = split_flag(raw);
        match flag {
            "-h" | "--help" if inline.is_none() => {
                return Ok((CliCommand::Help(None), global_policy));
            }
            "-V" | "--version" if inline.is_none() => {
                return Ok((CliCommand::Version, global_policy));
            }
            "--json" if inline.is_none() => {
                global_json = true;
                idx += 1;
            }
            "--format" => {
                let val = if let Some(v) = inline {
                    idx += 1;
                    v.to_string()
                } else {
                    let v = items
                        .get(idx + 1)
                        .cloned()
                        .ok_or_else(|| CliError::usage("missing value for --format"))?;
                    idx += 2;
                    v
                };
                let parsed = OutputFormat::parse(&val)?;
                if matches!(parsed, OutputFormat::Json | OutputFormat::Jsonl) {
                    global_json = true;
                }
                global_policy.format = parsed;
                global_format = Some(parsed);
            }
            "--" if inline.is_none() => {
                idx += 1;
                break;
            }
            _ if raw.starts_with('-') => {
                if global_policy.try_parse_flag(flag, inline)? {
                    idx += 1;
                } else {
                    return Err(CliError::usage(format!("unknown global option `{raw}`")));
                }
            }
            _ => break,
        }
    }

    let Some(subcmd) = items.get(idx).map(String::as_str) else {
        return Err(CliError::usage(
            "no subcommand supplied (run `gndli --help` for usage)",
        ));
    };
    let rest = &items[idx + 1..];

    let canonical = match subcmd {
        "help" => {
            let topic = rest.first().map(String::as_str).and_then(canonical_subcmd);
            return Ok((CliCommand::Help(topic), global_policy));
        }
        other => canonical_subcmd(other).ok_or_else(|| {
            CliError::usage(format!(
                "unknown subcommand `{other}` (run `gndli --help` for usage)"
            ))
        })?,
    };

    for arg in rest {
        if arg == "--" {
            break;
        }
        if arg == "--help" || (arg == "-h" && canonical != "objdump") {
            return Ok((CliCommand::Help(Some(canonical)), global_policy));
        }
    }

    if global_format == Some(OutputFormat::Sarif) && canonical != "query" {
        return Err(CliError::usage(
            "global --format sarif is only supported for `query --cwe-scan`",
        ));
    }
    let cmd = match canonical {
        "info" => parse_info(rest, global_json, global_policy)?,
        "load" => parse_load(rest, global_json, global_policy)?,
        "disasm" => parse_disasm(rest, global_json, global_policy)?,
        "ir" => parse_ir(rest, global_json, global_policy)?,
        "decompile" => parse_decompile(rest, global_json, global_policy)?,
        "emu" => parse_emu(rest, global_json, global_policy)?,
        "run" => parse_run(rest, global_json, global_policy)?,
        "sys" => parse_sys(rest, global_json, global_policy)?,
        "world" => crate::args_world::parse_world(rest, global_json, global_policy)?,
        "query" => parse_query(rest, global_json, global_policy)?,
        "verify" => parse_verify(rest, global_json, global_policy)?,
        "diff" => parse_diff(rest, global_json, global_policy)?,
        "unpack" => parse_unpack(rest, global_json, global_policy)?,
        "patch" => parse_patch(rest, global_json, global_policy)?,
        "rewrite" => parse_rewrite(rest, global_json, global_policy)?,
        "asm" => parse_asm(rest, global_json, global_policy)?,
        "fuzz" => parse_fuzz(rest, global_json, global_policy)?,
        "rehost" => parse_rehost(rest, global_json, global_policy)?,
        "serve" => parse_serve(rest, global_json, global_policy)?,
        "project" => parse_project(rest, global_json, global_policy)?,
        "mcp" => parse_mcp(rest, global_policy)?,
        "collab" => parse_collab(rest, global_json, global_policy)?,
        "web" => parse_web(rest, global_json, global_policy)?,
        "debug" => parse_debug(rest, global_json, global_policy)?,
        "spec" => parse_spec(rest, global_json, global_policy)?,
        "objdump" => parse_objdump(rest, global_policy)?,
        _ => return Err(CliError::usage(format!("unknown subcommand `{canonical}`"))),
    };
    if !global_policy.secure_os && wants_bool_flag_exact(rest, canonical, "--secure-os") {
        global_policy.secure_os = true;
        global_policy.sandbox = SandboxMode::Secure;
    } else if !global_policy.sandbox.is_secure()
        && wants_bool_flag_exact(rest, canonical, "--secure")
    {
        global_policy.sandbox = SandboxMode::Secure;
    }
    Ok((cmd, global_policy))
}

/// Parse CLI arguments (excluding `argv[0]`) into a [`CliCommand`].
pub fn parse_args<I, S>(args: I) -> Result<CliCommand, CliError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    Ok(parse_args_with_policy(args)?.0)
}

fn canonical_subcmd(name: &str) -> Option<&'static str> {
    ALL_SUBCOMMANDS.iter().copied().find(|&c| c == name)
}
