//! Strongly-typed hardware fault-tolerance and timing/speculation verification DTOs for [`crate::session_emu_attack`].

use gndli_system::{CtLeak, DmaToctouFinding, GlitchHit, RevizorViolation, TransientFinding};
use serde::{Deserialize, Serialize};

/// Single Rowhammer bit-flip entry inside [`AttackReportDto::Rowhammer`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowhammerFlipDto {
    /// Disturbed victim DRAM row index.
    pub victim_row: u64,
    /// Flipped bit index within the row.
    pub bit: u8,
    /// ECC classification label.
    pub ecc: String,
}

/// Single user-mode instruction-skip glitch hit inside [`AttackReportDto::EmuGlitch`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmuGlitchHitDto {
    /// Pre-glitch step index.
    pub step_offset: u64,
    /// Skipped instruction PC (hex).
    pub pc: String,
    /// Skipped instruction byte length.
    pub insn_len: u64,
    /// Resulting post-tail PC (hex).
    pub post_pc: String,
    /// Resulting post-tail exit label.
    pub post_exit: String,
    /// Un-glitched baseline PC at matching horizon (hex).
    pub baseline_pc: String,
    /// Un-glitched baseline exit label at matching horizon.
    pub baseline_exit: String,
}

/// Single stale-IOTLB DMA hit inside [`AttackReportDto::StaleIotlb`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaleIotlbHitDto {
    /// Originating DMA stream identifier.
    pub stream_id: u32,
    /// Unmapped IOVA page number.
    pub iova_page: u64,
    /// Stale physical page number reused without `TLBI`.
    pub stale_pa: u64,
}

/// Strongly-typed hardware fault-tolerance and timing/speculation verification report returned by `emu_run` and `sys_boot`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum AttackReportDto {
    /// Double-sided DRAM Rowhammer activation & bit-flip report.
    Rowhammer {
        /// Hammering pattern label (`"double-sided"`).
        pattern: String,
        /// Activation threshold.
        threshold: u64,
        /// Row address shift (`13` = 8 KiB).
        row_shift: u32,
        /// Total row activations observed.
        activations: u64,
        /// Distinct DRAM rows touched.
        unique_rows: usize,
        /// Total induced bit flips.
        flip_count: usize,
        /// Sampled bit-flip records.
        flips: Vec<RowhammerFlipDto>,
    },
    /// Store-buffer weak-memory reordering observation report.
    #[serde(rename = "weakmem")]
    WeakMem {
        /// Total stores enqueued into store buffers.
        stores_buffered: u64,
        /// Total loads satisfied via store-buffer forwarding.
        forwarded_loads: u64,
        /// Total architectural memory fences executed.
        fences: u64,
        /// Peak unflushed store-buffer depth.
        max_buffer_depth: usize,
        /// Remaining unflushed stores at run exit.
        unflushed_stores: usize,
    },
    /// User-mode instruction-skip glitch sweep report.
    #[serde(rename = "glitch")]
    EmuGlitch {
        /// Number of sequential steps swept.
        steps_swept: u64,
        /// Tail instructions executed after each fault injection.
        tail_insns: u64,
        /// Number of divergent hits observed.
        hit_count: usize,
        /// Detailed divergent glitch hits.
        hits: Vec<EmuGlitchHitDto>,
    },
    /// Full-system snapshot-backed instruction-skip glitch sweep report.
    #[serde(rename = "glitch")]
    SysGlitch {
        /// Number of sequential steps swept.
        steps_swept: u64,
        /// Tail instructions executed after each fault injection.
        tail_insns: u64,
        /// Number of divergent hits observed.
        hit_count: usize,
        /// Detailed `gndli_system::GlitchHit` records.
        hits: Vec<GlitchHit>,
    },
    /// Constant-time execution trace comparison (`CtVerify`).
    #[serde(rename = "ct")]
    ConstantTime {
        /// Secret register perturbed between baseline and alternate runs.
        secret_reg: String,
        /// `true` iff both runs produced identical PC and memory-address traces.
        verified_constant_time: bool,
        /// Baseline PC trace length.
        baseline_pcs: usize,
        /// Baseline memory-access trace length.
        baseline_mem_addrs: usize,
        /// Alternate PC trace length.
        alt_pcs: usize,
        /// Alternate memory-access trace length.
        alt_mem_addrs: usize,
        /// First detected control-flow or memory-address divergence, if any.
        leak: Option<CtLeak>,
    },
    /// DMA double-fetch (TOCTOU) detection report (`DmaToctouDetector`).
    DmaToctou {
        /// Total CPU reads inspected.
        cpu_reads: u64,
        /// Total interleaved DMA/concurrent writes tracked.
        dma_writes: u64,
        /// Total double-fetch TOCTOU findings.
        finding_count: usize,
        /// Detailed TOCTOU findings.
        findings: Vec<DmaToctouFinding>,
    },
    /// Stale IOTLB reuse after unmap without `TLBI` (`StaleIotlbProbe`).
    StaleIotlb {
        /// Total IOTLB fills tracked.
        fills: u64,
        /// Total page unmaps tracked.
        unmaps: u64,
        /// Total TLBI invalidations observed.
        tlbis: u64,
        /// Total DMA translation checks executed.
        dma_checks: u64,
        /// Count of stale-IOTLB DMA hits.
        hit_count: usize,
        /// Detailed stale-IOTLB hits.
        hits: Vec<StaleIotlbHitDto>,
    },
    /// Transient-execution speculation window scan (`SpeculationSim`).
    Speculation {
        /// Configured speculative window depth in operations.
        window: usize,
        /// Total abstract trace operations scanned.
        trace_ops: usize,
        /// Count of detected transient-execution gadgets.
        finding_count: usize,
        /// Detailed transient-execution findings.
        findings: Vec<TransientFinding>,
    },
    /// Model-based relational testing contract-vs-hardware check (`RevizorMrt`).
    Revizor {
        /// Secret register perturbed between runs, if any.
        secret_reg: Option<String>,
        /// Number of input pairs evaluated.
        inputs_checked: usize,
        /// `true` when both inputs produced identical architectural contract digests.
        contract_matched: bool,
        /// `true` when no contract-vs-hardware leakage violation was observed.
        verified: bool,
        /// Counterexample violation when hardware traces diverged under identical contracts.
        violation: Option<RevizorViolation>,
    },
    /// Lock-poisoning fallback diagnostic (never emitted during normal execution).
    Error {
        /// Original attack mode name.
        attack: String,
        /// Error detail.
        error: String,
    },
}
