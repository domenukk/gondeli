//! Strongly-typed request, summary, and snapshot DTOs for [`crate::session_emu`].

use std::collections::BTreeMap;

use gndli_core::ArchId;
use gndli_system::{FidelityHit, StubOverride};
use serde::{Deserialize, Serialize};
// HYGIENE: compat wrapper removed in w13-mcp-typed
use serde_json::Value;

use crate::session_emu_obs::TaintMemRange;

/// Request options for [`crate::ProjectSession::emu_run`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct EmuRunRequest {
    /// Optional raw code bytes to map and execute instead of the loaded project image.
    pub raw_bytes: Option<Vec<u8>>,
    /// Base load address when `raw_bytes` is supplied (defaults to `0x1000`).
    pub base: Option<u64>,
    /// Optional architecture override when loading `raw_bytes` without an active ISA.
    pub arch: Option<ArchId>,
    /// Optional entry-point offset override.
    pub entry: Option<u64>,
    /// Initial register overrides (`name -> value`).
    pub regs: BTreeMap<String, u128>,
    /// Maximum instructions to retire (defaults to `10_000`, capped at `10_000_000`).
    pub max_insns: u64,
    /// When `true`, record execution inside a [`gndli_emu::TtdSession`].
    pub record_ttd: bool,
    /// When `true`, recreate the emulator from scratch before executing.
    pub reset: bool,
    /// Attach the minimal [`gndli_emu::LinuxUserEnv`] syscall handler (`None` = auto).
    pub linux_user: Option<bool>,
    /// Optional mock `stdin` payload when `linux_user` is enabled.
    pub stdin: Vec<u8>,
    /// Optional guest `argv` placed on the initial Linux user-mode stack (`argv[0]` = program).
    #[serde(default)]
    pub argv: Vec<String>,
    /// Optional guest `envp` (`KEY=VAL`) entries placed on the initial Linux user-mode stack.
    #[serde(default)]
    pub envp: Vec<String>,
    /// When `true`, execute via [`gndli_jit::JitEngine::run`] whenever `!record_ttd && !trace_enabled`.
    #[serde(default)]
    pub use_jit: bool,
    /// When `true`, stay on Tier-0 with `TraceCollector` even when `use_jit` is set.
    #[serde(default)]
    pub trace_enabled: bool,
    /// Optional dynamic sanitizer(s), comma-separated (`"asan"`, `"msan"`, `"mte"`, `"scs"`,
    /// `"tsan"`, `"ubsan"`, `"lsan"`, e.g. `"asan,lsan"` or `"asan,ubsan"`).
    #[serde(default)]
    pub sanitize: Option<String>,
    /// Optional drop-in allocator mode (`"native"`, `"redzone"`, `"guard"`, `"guard-underflow"`).
    #[serde(default)]
    pub alloc_mode: Option<String>,
    /// Enable Tier-2 stripped-binary allocator heuristic discovery (`--deep-alloc-detect`).
    #[serde(default)]
    pub deep_alloc_detect: bool,
    /// Optional `--alloc-fn` overrides (`<symbol|0xaddr>=<kind>[:<family>]`) feeding
    /// [`gndli_emu::AllocOverrideTable`].
    #[serde(default)]
    pub alloc_fns: Vec<String>,
    /// Enable pointer-alignment checks in [`gndli_emu::UbsanChecker`] when `ubsan` is active.
    #[serde(default)]
    pub ubsan_align: bool,
    /// Trap synchronously on the first UBSan violation when `ubsan` is active.
    #[serde(default)]
    pub ubsan_trap: bool,
    /// When `true`, enable [`gndli_core::ShadowTagMode::BitExact`] taint tracking.
    #[serde(default)]
    pub taint: bool,
    /// Optional register names seeded as `BitExact` taint sources before execution.
    #[serde(default)]
    pub taint_regs: Vec<String>,
    /// Optional guest memory ranges seeded as `BitExact` taint sources before execution.
    #[serde(default)]
    pub taint_mem: Vec<TaintMemRange>,
    /// Optional register names checked as `BitExact` taint sinks after execution.
    #[serde(default)]
    pub taint_sink_regs: Vec<String>,
    /// Optional guest memory ranges checked as `BitExact` taint sinks after execution.
    #[serde(default)]
    pub taint_sink_mem: Vec<TaintMemRange>,
    /// Optional syscall trace mode (`"raw"`, `"decode"`, or `"summary"`).
    #[serde(default)]
    pub strace: Option<String>,
    /// Hardware fault-tolerance and timing/speculation verification mode (glitch, rowhammer, weakmem, spectre, dma-toctou, stale-iotlb, revizor, ct).
    #[serde(default)]
    pub attack: Option<String>,
    /// When `true`, include cumulative [`gndli_jit::JitStats`] in [`EmuRunSummary`].
    #[serde(default)]
    pub jit_stats: bool,
}

/// Strongly-typed single fidelity hit entry for [`EmuFidelityDto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmuFidelityHitDto {
    /// Component name.
    pub component: String,
    /// Execution fidelity string.
    pub fidelity: String,
    /// Recorded invocation count.
    pub count: u64,
}

/// Strongly-typed user-mode emulator fidelity summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmuFidelityDto {
    /// Deduplicated per-component fidelity hits.
    pub hits: Vec<EmuFidelityHitDto>,
    /// Cumulative hit count across all components.
    pub total_hits: u64,
}

/// Strongly-typed cumulative JIT execution counters.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JitStatsDto {
    /// Instructions retired on Tier-0.
    pub tier0_insns: u64,
    /// Tier-1 entries.
    pub tier1_entries: u64,
    /// Tier-1 retired instructions.
    pub tier1_insns: u64,
    /// Tier-2 entries.
    pub tier2_entries: u64,
    /// Tier-2 retired instructions.
    pub tier2_insns: u64,
    /// Tier-1 compilations.
    pub tier1_compiles: u64,
    /// Tier-2 compilations.
    pub tier2_compiles: u64,
    /// Code-cache hits.
    pub cache_hits: u64,
    /// Code-cache misses.
    pub cache_misses: u64,
    /// Direct block-chain links patched.
    pub chain_links: u64,
    /// Self-modifying-code invalidations.
    pub smc_invalidations: u64,
    /// Full code-cache flushes.
    pub flushes: u64,
    /// Currently active compiled block slots.
    pub active_slots: usize,
    /// Tier-1 -> Tier-2 promotions.
    pub promotions: u64,
    /// JIT bailouts back to Tier-0.
    pub bailouts: u64,
    /// L1 fast-lookup hits.
    pub l1_hits: u64,
    /// L1 fast-lookup misses.
    pub l1_misses: u64,
    /// Host SIMD tier name.
    pub host_simd_tier: &'static str,
}

/// Strongly-typed result of [`crate::ProjectSession::emu_snapshot_dto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum EmuSnapshotDto {
    /// Named snapshot created or replaced.
    Create {
        /// Snapshot name.
        name: String,
        /// `true` if an existing snapshot of the same name was overwritten.
        replaced: bool,
        /// Captured instruction count.
        icount: u64,
        /// Captured guest PC (hex).
        pc: String,
    },
    /// Named snapshot restored.
    Restore {
        /// Snapshot name.
        name: String,
        /// Restored instruction count.
        icount: u64,
        /// Restored guest PC (hex).
        pc: String,
    },
    /// Listing of all stored snapshot names.
    List {
        /// Number of stored snapshots.
        count: usize,
        /// Sorted snapshot names.
        snapshots: Vec<String>,
    },
}

/// Strongly-typed result of [`crate::ProjectSession::ttd_seek_dto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum TtdSeekDto {
    /// Result of seeking to a target instruction count.
    Seek {
        /// Resulting guest instruction count.
        icount: u64,
        /// Resulting guest PC (hex).
        pc: String,
        /// Minimum recorded TTD cursor icount.
        min_icount: u64,
        /// Maximum recorded TTD cursor icount.
        max_icount: u64,
        /// Replay exit label.
        exit: String,
    },
    /// Result of stepping backward `count` instructions.
    ReverseStep {
        /// Requested backward step count.
        count: u64,
        /// Resulting guest instruction count.
        icount: u64,
        /// Resulting guest PC (hex).
        pc: String,
        /// Replay exit label.
        exit: String,
    },
    /// Result of searching backward for a memory access watchpoint.
    ReverseWatchpoint {
        /// Target watched address (hex).
        addr: String,
        /// Watched byte length.
        size: u64,
        /// `true` for write watchpoint, `false` for read watchpoint.
        is_write: bool,
        /// `true` if a matching access was located.
        hit: bool,
        /// Instruction count of the matching access, if found.
        hit_icount: Option<u64>,
        /// Resulting guest instruction count.
        icount: u64,
        /// Resulting guest PC (hex).
        pc: String,
    },
}

/// Strongly-typed full-system fidelity summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SysFidelityDto {
    /// Deduplicated per-component fidelity hits.
    pub hits: Vec<FidelityHit>,
    /// Cumulative hit count across all components.
    pub total_hits: u64,
    /// Lowest (least faithful) fidelity level observed.
    pub worst_fidelity: Option<String>,
    /// Active explicit stub overrides.
    pub stub_overrides: Vec<StubOverride>,
}

/// Summary returned by `emu_run`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EmuRunSummary {
    /// Stop reason string.
    pub exit: String,
    /// Final guest PC (hex).
    pub pc: String,
    /// Total retired instructions.
    pub icount: u64,
    /// Captured `stdout` (lossy UTF-8).
    pub stdout: String,
    /// Captured `stderr` (lossy UTF-8).
    pub stderr: String,
    /// Captured guest exit code, if exited via syscall.
    pub exit_code: Option<i32>,
    /// Sampled register values (hex strings).
    pub regs: BTreeMap<String, String>,
    /// Aggregated userop fidelity hits.
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fidelity: Value,
    /// Whether TTD recording is active.
    pub ttd_active: bool,
    /// Whether [`gndli_jit::JitEngine::run`] executed this request.
    #[serde(default)]
    pub jit_used: bool,
    /// Number of SMC ranges drained during this run.
    pub smc_events: usize,
    /// Total indirect edges accumulated in the active `TraceCollector`.
    pub trace_indirect_edges: usize,
    /// Optional cumulative JIT counters (populated when `jit_stats` is requested).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub jit_stats: Option<Value>,
    /// Recorded syscall trace entries (populated when `strace` is requested).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub strace: Vec<String>,
    /// Number of taint sink hits observed during this run.
    #[serde(default)]
    pub taint_sinks: usize,
    /// Active dynamic sanitizer mode, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sanitize: Option<String>,
    /// Number of allocator/fast-mem hooks installed when an allocator policy is active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alloc_hooks_installed: Option<usize>,
    /// Number of sanitizer findings recorded (`ViolationRing`, `TSan4B`, `UBSan`, `LSan`).
    #[serde(default)]
    pub sanitizer_findings: usize,
    /// Formatted sanitizer diagnostic messages (capped deterministically per run).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sanitizer_reports: Vec<String>,
    /// Number of `ViolationRing` records dropped due to ring overflow during this run.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub violation_ring_dropped: u64,
    /// Structured hardware fault-tolerance and timing/speculation verification report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub attack_report: Option<Value>,
    /// Auto-recorded [`gndli_core::DecodeProblemReport`] ID when exiting on decode/userop error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_problem_id: Option<u64>,
}

const fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

/// Request parameters for attaching a [`gndli_system::VirtioGpu`] display to a `sys_boot` board.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SysGpuSpec {
    /// Scanout width in pixels.
    pub width: u32,
    /// Scanout height in pixels.
    pub height: u32,
    /// Optional MMIO base override (defaults to the board preset's free virtio-mmio slot).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmio_base: Option<u64>,
}

/// Snapshot of a flushed [`gndli_system::VirtioGpu`] RGBA8888 scanout framebuffer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuFrame {
    /// Scanout width in pixels.
    pub width: u32,
    /// Scanout height in pixels.
    pub height: u32,
    /// Packed RGBA8888 pixels (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
}

/// Request parameters for `sys_boot`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SysBootRequest {
    /// Board preset name (`aarch64_virt`, `aarch64_virt_el2`, `arm_virt`, `riscv64_virt`,
    /// `cortex_m33_tz`, `dual_chip_soc`, `x86_64_pc`).
    pub board: String,
    /// Primary chip raw image bytes.
    pub image: Vec<u8>,
    /// Secondary coprocessor image bytes (used only by `dual_chip_soc`).
    pub coproc_image: Option<Vec<u8>>,
    /// Optional load address override (defaults to board RAM/flash base).
    pub load_addr: Option<u64>,
    /// Optional entry-point override (defaults to `load_addr`).
    pub entry: Option<u64>,
    /// Maximum virtual-time scheduling quanta to execute (default `20`, capped `10_000`).
    pub quanta: u64,
    /// Enable Tier-1/2 JIT on every chip in the board preset (`ChipConfig::use_jit`).
    #[serde(default)]
    pub use_jit: bool,
    /// Optional native `GndliPluginV1` `cdylib` plugin specs (`PATH` or `PATH@0xADDR`).
    ///
    /// Strictly forbidden under `--secure` and requires the `dynamic-plugins` feature on native targets.
    #[serde(default)]
    pub plugins: Vec<String>,
    /// Hardware fault-tolerance and timing/speculation verification mode (glitch, rowhammer, weakmem, spectre, dma-toctou, stale-iotlb, revizor, ct).
    #[serde(default)]
    pub attack: Option<String>,
    /// Optional Linux kernel image bytes (`Image`, `bzImage`, `zImage`, or ELF64 `vmlinux`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<Vec<u8>>,
    /// Optional initial ramdisk (`initrd`/`initramfs`) bytes when booting `kernel`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initrd: Option<Vec<u8>>,
    /// Optional kernel command line when booting `kernel`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cmdline: Option<String>,
    /// Optional custom Flattened Device Tree (`.dtb`) bytes when booting `kernel`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtb: Option<Vec<u8>>,
    /// Optional SMP vCPU count advertised in the generated DTB (`1..=64`, defaults to `1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_cpus: Option<u32>,
    /// Optional guest execution mode override (e.g. `"el1"`, `"el2"`, `"mttcg"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exec_mode: Option<String>,
    /// Optional target chip ID for Lua/peripheral attachment (defaults to `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chip_id: Option<u16>,
    /// Optional total instruction step budget across all board chips (`--max-steps`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u64>,
    /// Optional wall-clock execution timeout in milliseconds (`--timeout-ms`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    /// Optional guest RAM ceiling in MiB (`--max-ram-mb`, capped at `256 MiB` under `--secure`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ram_mb: Option<u64>,
    /// Enable deterministic in-memory multi-chip TTD checkpoint recording (`--record-ttd`).
    #[serde(default)]
    pub record_ttd: bool,
    /// Optional host TAP interface name (`--tap`; strictly forbidden under `--secure`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tap: Option<String>,
    /// Enable host SLIRP NAT network egress (`--slirp`; strictly forbidden under `--secure`).
    #[serde(default)]
    pub slirp: bool,
    /// Optional host 9p directory share spec `DIR[:ro|:rw]` (`--share-9p`; strictly forbidden under `--secure`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share_9p: Option<String>,
}

/// Summary returned by `sys_boot`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SysBootSummary {
    /// Board preset name.
    pub board: String,
    /// Stop reason string.
    pub exit: String,
    /// Scheduling quanta completed.
    pub quanta_executed: u64,
    /// Simulated virtual time in picoseconds.
    pub sim_time_ps: u128,
    /// Retired instructions per chip ID.
    pub chip_insns: BTreeMap<u16, u64>,
    /// Captured primary UART TX output.
    pub uart: String,
    /// Captured coprocessor UART TX output (for `dual_chip_soc`).
    pub coproc_uart: Option<String>,
    /// Honest execution fidelity report.
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fidelity: Value,
    /// `true` iff no `Stubbed` or `Unmodeled` path was executed.
    pub valid_for_memory_corruption_poc: bool,
    /// `true` iff deterministic TTD is supported on this machine.
    pub ttd_supported: bool,
    /// `true` iff the board chips were constructed with `ChipConfig::use_jit = true`.
    #[serde(default)]
    pub jit_used: bool,
    /// Lowercase hex 256-bit state digest at exit.
    pub state_digest: String,
    /// Dynamic `GndliPluginV1` peripherals loaded onto `ChipId(0)` (`name@0xADDR`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plugins_loaded: Vec<String>,
    /// Structured hardware fault-tolerance and timing/speculation verification report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub attack_report: Option<Value>,
    /// Auto-recorded [`gndli_core::DecodeProblemReport`] ID when exiting on decode/userop error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_problem_id: Option<u64>,
    /// Number of in-memory multi-chip TTD checkpoints recorded when `record_ttd` was active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttd_checkpoints: Option<usize>,
}
