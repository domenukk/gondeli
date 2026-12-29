//! Autonomous, deterministic iterative firmware rehosting engine ([`RehostAgent`]).
//!
//! Runs a target image inside [`gndli_system::Machine`], intercepts unmapped MMIO accesses via
//! [`MmioStubPolicy::Trap`], detects tight polling loops via [`PollingLoopDetector`],
//! assigns and refines minimal [`MmioModel`] (re-export of [`MmioStubKind`]) models per
//! register address using a deterministic coverage/output hillclimb, checkpoints via
//! [`Machine::snapshot`], exports replayable [`RehostProfile`] (JSON and TOML), emits an
//! honest [`RehostFidelityReport`] listing every stubbed MMIO register, and generates a
//! ready-to-run [`RehostFuzzSeedConfig`].

use std::collections::{BTreeMap, BTreeSet};

use gndli_system::{
    ChipId, FidelityHit, Machine, MmioStubKind, MmioStubPolicy, SynthesizedPeripheral, SysExit,
    UnmappedMmioEvent,
};
use serde::{Deserialize, Serialize};

use crate::codec::format_hex_addr;
use crate::error::AgentError;
use crate::rehost_codec::{
    DEFAULT_DATA_CANDIDATES, build_candidate_ladder, build_fuzz_seed_config, encode_profile_toml,
    parse_profile_toml,
};
pub use crate::rehost_run::empty_profile;
use crate::rehost_run::{
    TrialSpec, align_down, execute_trial, extract_default_uart, overlaps_non_synth_peripheral,
    rank_refinement_targets, sync_register_counts,
};
pub use crate::rehost_skeleton::{BringupSkeletonDto, SkeletonMmioRegion};
use crate::rehost_skeleton::{BringupSkeletonInput, ObservedDecodeGap, build_bringup_skeleton};

/// Deterministic behavioral model assigned to a synthesized MMIO register.
///
/// Re-exports [`gndli_system::MmioStubKind`] (`Zero`, `Constant`, `Toggle`, `Counter`,
/// `StatusReady`, `Fifo`, `FuzzFed`) so profiles replay directly on [`SynthesizedPeripheral`].
pub type MmioModel = MmioStubKind;

/// Current serialized schema version of [`RehostProfile`].
pub const REHOST_PROFILE_VERSION: u32 = 1;

/// Configuration controlling [`RehostAgent::run`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RehostConfig {
    /// Target chip inside `Machine` (default `ChipId(0)`).
    pub chip_id: u16,
    /// Maximum iterative discovery/refinement rounds (default `64`, capped `1_024`).
    pub max_rounds: usize,
    /// Maximum guest instructions executed per trial run (default `4_096`, capped `1_000_000`).
    pub steps_per_round: u64,
    /// Burst size per step slice for PC sampling and polling-loop detection (default `1`).
    pub step_burst: u64,
    /// Consecutive samples within a small PC window (`<= max_loop_pcs`) without new coverage
    /// or new UART output required to classify a polling loop (default `16`).
    pub poll_threshold: u32,
    /// Maximum distinct PCs inside a tight polling-loop window (default `8`).
    pub max_loop_pcs: usize,
    /// Default synthesized MMIO register width in bytes (default `4`).
    pub default_reg_size: u64,
    /// Alignment applied when mapping a newly discovered MMIO register (power of two; default `4`).
    pub reg_align: u64,
    /// Optional board identifier embedded in the exported [`RehostProfile`].
    pub board: Option<String>,
    /// Optional UART base address used for default TX extraction (PL011 / NS16550A).
    pub uart_base: Option<u64>,
    /// Optional substring whose appearance in UART output terminates rehosting early.
    pub target_output: Option<String>,
    /// Optional generic candidate values probed when refining a data-like MMIO register.
    pub candidate_data_values: Vec<u64>,
    /// Optional deterministic fuzz-fed seed bytes tried when refining a data-like register.
    pub fuzz_seed: Vec<u8>,
    /// When `true`, emit a deterministic [`BringupSkeletonDto`] (`cit-lua` + `.slaspec`).
    pub export_skeleton: bool,
}

impl Default for RehostConfig {
    fn default() -> Self {
        Self {
            chip_id: 0,
            max_rounds: 64,
            steps_per_round: 4_096,
            step_burst: 1,
            poll_threshold: 16,
            max_loop_pcs: 8,
            default_reg_size: 4,
            reg_align: 4,
            board: None,
            uart_base: None,
            target_output: None,
            candidate_data_values: DEFAULT_DATA_CANDIDATES.to_vec(),
            fuzz_seed: Vec::new(),
            export_skeleton: false,
        }
    }
}

/// Request accepted by [`crate::session::ProjectSession::rehost_board`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RehostBoardRequest {
    /// Board preset name (`aarch64_virt`, `aarch64_virt_el2`, `arm_virt`, `riscv64_virt`, `cortex_m33_tz`, `dual_chip_soc`, `x86_64_pc`).
    pub board: String,
    /// Primary firmware image bytes (optional; falls back to active project image when empty).
    pub image: Vec<u8>,
    /// Optional load address override.
    pub load_addr: Option<u64>,
    /// Optional entry-point override.
    pub entry: Option<u64>,
    /// Rehosting configuration.
    pub config: RehostConfig,
}

/// Per-register model record stored inside a [`RehostProfile`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RehostRegisterModel {
    /// Aligned MMIO base address.
    pub base: u64,
    /// Mapped aperture size in bytes (`>= 1`).
    pub size: u64,
    /// Deterministic peripheral label (`mmio_<hex>`).
    pub name: String,
    /// Assigned behavioral [`MmioModel`].
    pub model: MmioModel,
    /// Guest PC that first accessed this register.
    pub first_pc: u64,
    /// Whether the first observed access was a write.
    pub first_was_write: bool,
    /// Cumulative reads served during the best trial run.
    pub reads: u64,
    /// Cumulative writes observed during the best trial run.
    pub writes: u64,
    /// Short deterministic explanation for how this model was selected.
    pub rationale: String,
}

/// Replayable, deterministic firmware rehosting profile (serializable to JSON or TOML).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RehostProfile {
    /// Profile schema version ([`REHOST_PROFILE_VERSION`]).
    pub version: u32,
    /// Optional board preset identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub board: Option<String>,
    /// Target architecture label (e.g. `"aarch64"`).
    pub arch: String,
    /// Target endianness label (`"little"` or `"big"`).
    pub endian: String,
    /// Entry-point PC of the target firmware.
    pub entry: u64,
    /// Load address of the target firmware.
    pub load_addr: u64,
    /// Optional UART base address used during discovery.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uart_base: Option<u64>,
    /// Synthesized MMIO register models keyed by ascending base address.
    pub registers: BTreeMap<u64, RehostRegisterModel>,
}

impl RehostProfile {
    /// Serialize this profile to deterministic, pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, AgentError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Deserialize a [`RehostProfile`] from JSON text.
    pub fn from_json(raw: &str) -> Result<Self, AgentError> {
        let profile: Self = serde_json::from_str(raw)?;
        if profile.version != REHOST_PROFILE_VERSION {
            return Err(AgentError::InvalidArgument(format!(
                "unsupported rehost profile version {} (expected {REHOST_PROFILE_VERSION})",
                profile.version
            )));
        }
        Ok(profile)
    }

    /// Serialize this profile to deterministic, dependency-free TOML.
    #[must_use]
    pub fn to_toml(&self) -> String {
        encode_profile_toml(self)
    }

    /// Parse a [`RehostProfile`] emitted by [`Self::to_toml`].
    pub fn from_toml(raw: &str) -> Result<Self, AgentError> {
        parse_profile_toml(raw)
    }

    /// Attach every synthesized MMIO register in this profile to `chip_id` on `machine`.
    ///
    /// Replaces any existing peripheral mapped at the same base address.
    pub fn apply_to_machine(
        &self,
        machine: &mut Machine,
        chip_id: ChipId,
    ) -> Result<(), AgentError> {
        let chip = machine
            .chip_mut(chip_id)
            .ok_or_else(|| AgentError::NotFound {
                kind: "chip",
                id: chip_id.to_string(),
            })?;
        for reg in self.registers.values() {
            let dev = SynthesizedPeripheral::new(reg.name.clone(), reg.size, reg.model.clone());
            let _prev = chip.replace_peripheral(reg.base, Box::new(dev))?;
        }
        Ok(())
    }
}

/// Honest summary of a single stubbed MMIO register inside [`RehostFidelityReport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StubbedRegisterSummary {
    /// Register base address (hex).
    pub addr: String,
    /// Register aperture size in bytes.
    pub size: u64,
    /// Peripheral label.
    pub name: String,
    /// Assigned behavioral model.
    pub model: MmioModel,
    /// Total reads served during the final/best trial.
    pub reads: u64,
    /// Total writes observed during the final/best trial.
    pub writes: u64,
    /// Deterministic rationale explaining why this stub was chosen.
    pub rationale: String,
}

/// Honest fidelity disclosure emitted alongside every [`RehostReport`].
///
/// `valid_for_memory_corruption_poc` is **strictly `false`** whenever any MMIO register was
/// stubbed or the underlying [`gndli_system::FidelityReport`] contains stubbed/unmodeled paths.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RehostFidelityReport {
    /// `true` iff zero MMIO registers were stubbed AND the machine fidelity report is clean.
    pub valid_for_memory_corruption_poc: bool,
    /// Underlying `Machine::fidelity_report().valid_for_memory_corruption_poc()`.
    pub machine_valid_for_memory_corruption_poc: bool,
    /// Worst observed fidelity tier (`"Stubbed"` whenever `stubbed_count > 0`).
    pub worst_fidelity: String,
    /// Count of synthesized/stubbed MMIO registers attached during rehosting.
    pub stubbed_count: usize,
    /// Complete ordered list of every stubbed MMIO register (zero omissions).
    pub stubbed_registers: Vec<StubbedRegisterSummary>,
    /// Any remaining unmapped MMIO events that were not stubbed before termination.
    pub remaining_unmapped: Vec<UnmappedMmioEvent>,
    /// Raw machine fidelity hit counts.
    pub machine_fidelity_hits: Vec<FidelityHit>,
    /// Explicit human-readable disclosure statement.
    pub honesty_note: String,
}

/// Ready-to-run fuzzing seed/config snippet emitted by [`RehostAgent`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RehostFuzzSeedConfig {
    /// Suggested fuzz entry PC (hex).
    pub entry: String,
    /// All read-accessed synthesized MMIO addresses eligible for `FuzzFed` injection (hex).
    pub fuzz_mmio_addrs: Vec<String>,
    /// Primary suggested injection address (first non-status read MMIO register, if any).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggested_input_at: Option<String>,
    /// Deterministic initial seed bytes derived from the best discovered register values.
    pub seed_bytes: Vec<u8>,
    /// Lowercase hexadecimal representation of `seed_bytes`.
    pub seed_hex: String,
    /// Suggested maximum input length in bytes.
    pub input_max_len: usize,
}

/// Terminal status of an autonomous [`RehostAgent`] run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RehostOutcome {
    /// Configured `target_output` appeared in UART output.
    TargetReached,
    /// Firmware halted cleanly and no further refinement improved coverage/output.
    Halted,
    /// Hillclimb converged (no further unmapped MMIO or improving model refinement).
    Converged,
    /// Reached `max_rounds` before converging or matching `target_output`.
    RoundLimit,
}

/// Trace record for one iteration of [`RehostAgent`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RehostRoundLog {
    /// One-based round index.
    pub round: usize,
    /// Action taken during this round (e.g. `"attach_zero"`, `"refine"`, `"converged"`).
    pub action: String,
    /// Optional target register address (hex).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub addr: Option<String>,
    /// Unique guest PCs observed in this round's winning trial.
    pub unique_pcs: usize,
    /// UART output byte count observed in this round's winning trial.
    pub uart_bytes: usize,
    /// Short summary of what changed.
    pub detail: String,
}

/// Complete report returned by [`RehostAgent::run`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RehostReport {
    /// Terminal outcome.
    pub outcome: RehostOutcome,
    /// `true` iff `config.target_output` was specified and found in `uart`.
    pub reached_target: bool,
    /// Number of rounds executed.
    pub rounds_executed: usize,
    /// Best unique PC count observed across trials.
    pub unique_pcs: usize,
    /// Final UART TX output from the winning trial.
    pub uart: String,
    /// Final exit reason from the winning trial.
    pub exit: String,
    /// Exportable, replayable [`RehostProfile`].
    pub profile: RehostProfile,
    /// Honest [`RehostFidelityReport`] disclosing every stubbed register.
    pub fidelity: RehostFidelityReport,
    /// Ready-to-run [`RehostFuzzSeedConfig`].
    pub fuzz_config: RehostFuzzSeedConfig,
    /// Deterministic per-round audit log.
    pub rounds: Vec<RehostRoundLog>,
    /// Optional deterministic `cit-lua` + `.slaspec` bring-up skeleton (`config.export_skeleton`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skeleton: Option<BringupSkeletonDto>,
}

/// Deterministic ring-buffer polling-loop detector.
///
/// Tracks consecutive step bursts whose observed PC stays inside a small set of distinct
/// addresses (`<= max_loop_pcs`) without adding new global coverage or new UART output.
#[derive(Clone, Debug)]
pub struct PollingLoopDetector {
    threshold: u32,
    max_loop_pcs: usize,
    window: BTreeSet<u64>,
    stagnant_steps: u32,
    last_uart_len: usize,
    last_unique_pcs: usize,
}

impl PollingLoopDetector {
    /// Create a detector firing after `threshold` stagnant samples inside `<= max_loop_pcs` PCs.
    #[must_use]
    pub fn new(threshold: u32, max_loop_pcs: usize) -> Self {
        Self {
            threshold: threshold.max(2),
            max_loop_pcs: max_loop_pcs.max(1),
            window: BTreeSet::new(),
            stagnant_steps: 0,
            last_uart_len: 0,
            last_unique_pcs: 0,
        }
    }

    /// Observe one step at `pc` with current global `unique_pcs` and `uart_len`.
    ///
    /// Returns `true` when the execution is classified as stuck in a tight polling loop.
    pub fn observe(&mut self, pc: u64, unique_pcs: usize, uart_len: usize) -> bool {
        if unique_pcs > self.last_unique_pcs || uart_len > self.last_uart_len {
            self.last_unique_pcs = unique_pcs;
            self.last_uart_len = uart_len;
            self.stagnant_steps = 0;
            self.window.clear();
            let _ins = self.window.insert(pc);
            return false;
        }
        let _ins = self.window.insert(pc);
        if self.window.len() > self.max_loop_pcs {
            self.window.clear();
            let _ins2 = self.window.insert(pc);
            self.stagnant_steps = 0;
            return false;
        }
        self.stagnant_steps = self.stagnant_steps.saturating_add(1);
        self.stagnant_steps >= self.threshold
    }

    /// Return `true` if the detector is currently in a stagnant window.
    #[must_use]
    pub const fn stagnant_steps(&self) -> u32 {
        self.stagnant_steps
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TrialResult {
    pub(crate) exit: SysExit,
    pub(crate) unique_pcs: usize,
    pub(crate) uart: String,
    pub(crate) reached_target: bool,
    pub(crate) polled_loop: bool,
    pub(crate) unmapped: Option<UnmappedMmioEvent>,
    pub(crate) reg_reads: BTreeMap<u64, u64>,
    pub(crate) reg_writes: BTreeMap<u64, u64>,
    pub(crate) stall_read_deltas: BTreeMap<u64, u64>,
    pub(crate) read_order: Vec<u64>,
}

impl TrialResult {
    fn score(&self) -> (bool, usize, usize) {
        (self.reached_target, self.uart.len(), self.unique_pcs)
    }
}

/// Autonomous, deterministic iterative firmware rehosting engine.
#[derive(Clone, Copy, Debug, Default)]
pub struct RehostAgent;

impl RehostAgent {
    /// Run iterative MMIO discovery and refinement on `machine` using a custom UART extractor.
    ///
    /// `machine` must already have its target firmware loaded and its initial PC configured.
    /// A clean baseline [`gndli_system::MachineSnapshot`] is captured before attaching any synthesized
    /// peripherals, and on return `machine` is left in the winning configuration.
    pub fn run_with_uart<F>(
        machine: &mut Machine,
        load_addr: u64,
        config: &RehostConfig,
        mut read_uart: F,
    ) -> Result<RehostReport, AgentError>
    where
        F: FnMut(&Machine) -> String,
    {
        let chip_id = ChipId(config.chip_id);
        let _span = tracing::debug_span!("rehost", chip = chip_id.0, load_addr).entered();
        let max_rounds = config.max_rounds.clamp(1, 1_024);
        let steps_per_round = config.steps_per_round.clamp(16, 1_000_000);
        let step_burst = config.step_burst.clamp(1, 64);

        let (arch_str, endian_str, entry_pc) = {
            let chip = machine
                .chip_mut(chip_id)
                .ok_or_else(|| AgentError::NotFound {
                    kind: "chip",
                    id: chip_id.to_string(),
                })?;
            chip.set_mmio_stub_policy(MmioStubPolicy::Trap);
            chip.clear_unmapped_mmio_events();
            let info = chip.emu().isa_info();
            (
                info.arch.to_string(),
                info.endian.to_string(),
                chip.emu().pc().offset,
            )
        };

        let base_snap = machine.snapshot()?;
        let mut models: BTreeMap<u64, RehostRegisterModel> = BTreeMap::new();
        let mut mounted_bases: BTreeSet<u64> = BTreeSet::new();
        let mut refined_addrs: BTreeSet<u64> = BTreeSet::new();
        let mut tried_models: BTreeMap<u64, Vec<MmioModel>> = BTreeMap::new();
        let mut rounds: Vec<RehostRoundLog> = Vec::new();
        let mut outcome = RehostOutcome::RoundLimit;

        let trial_spec = TrialSpec {
            chip_id,
            steps_per_round,
            step_burst,
            config,
        };
        let mut current = execute_trial(
            machine,
            &base_snap,
            &models,
            &mut mounted_bases,
            &trial_spec,
            &mut read_uart,
        )?;
        sync_register_counts(&mut models, &current);

        for round_idx in 1..=max_rounds {
            if current.reached_target {
                outcome = RehostOutcome::TargetReached;
                rounds.push(RehostRoundLog {
                    round: round_idx,
                    action: "target_reached".to_string(),
                    addr: None,
                    unique_pcs: current.unique_pcs,
                    uart_bytes: current.uart.len(),
                    detail: "target output observed in UART".to_string(),
                });
                break;
            }

            // Priority 1: attach minimal `Zero` stub on newly encountered unmapped MMIO access.
            if let Some(ev) = current.unmapped {
                let raw_size = u64::from(ev.size).max(1);
                let aligned_base = align_down(ev.addr, config.reg_align);
                let aligned_size = config
                    .default_reg_size
                    .max(raw_size)
                    .max(
                        ev.addr
                            .saturating_sub(aligned_base)
                            .saturating_add(raw_size),
                    )
                    .max(1);
                let (base, size) = if overlaps_non_synth_peripheral(
                    machine,
                    chip_id,
                    aligned_base,
                    aligned_size,
                    &mounted_bases,
                ) {
                    (ev.addr, raw_size)
                } else {
                    (aligned_base, aligned_size)
                };
                let mut mutated = false;
                let mut action_name = "attach_zero";
                let mut detail_msg = String::new();
                match models.entry(base) {
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        let name = format!("mmio_{base:x}");
                        let rationale = if ev.is_write {
                            format!("initial sink stub for unmapped write at 0x{:x}", ev.pc)
                        } else {
                            format!(
                                "initial minimal Zero stub for unmapped read at 0x{:x}",
                                ev.pc
                            )
                        };
                        let _ins = slot.insert(RehostRegisterModel {
                            base,
                            size,
                            name,
                            model: MmioModel::Zero,
                            first_pc: ev.pc,
                            first_was_write: ev.is_write,
                            reads: 0,
                            writes: 0,
                            rationale,
                        });
                        tried_models.entry(base).or_default().push(MmioModel::Zero);
                        mutated = true;
                        detail_msg = format!(
                            "attached {} ({}B, {})",
                            format_hex_addr(base),
                            size,
                            if ev.is_write { "write" } else { "read" }
                        );
                    }
                    std::collections::btree_map::Entry::Occupied(mut occ)
                        if size > occ.get().size =>
                    {
                        let old_sz = occ.get().size;
                        occ.get_mut().size = size;
                        mutated = true;
                        action_name = "widen_stub";
                        detail_msg =
                            format!("widened {} ({old_sz}B -> {size}B)", format_hex_addr(base));
                    }
                    std::collections::btree_map::Entry::Occupied(_) => {}
                }
                if mutated {
                    // Newly attached or widened register may unblock previously refined registers.
                    refined_addrs.clear();
                    current = execute_trial(
                        machine,
                        &base_snap,
                        &models,
                        &mut mounted_bases,
                        &trial_spec,
                        &mut read_uart,
                    )?;
                    sync_register_counts(&mut models, &current);
                    rounds.push(RehostRoundLog {
                        round: round_idx,
                        action: action_name.to_string(),
                        addr: Some(format_hex_addr(base)),
                        unique_pcs: current.unique_pcs,
                        uart_bytes: current.uart.len(),
                        detail: detail_msg,
                    });
                    continue;
                }
            }

            // Priority 2: refine the highest-priority read MMIO register to break polling loops
            // or expand coverage/output past an early halt.
            let candidates_to_refine = rank_refinement_targets(&models, &current, &refined_addrs);
            let mut improved = false;

            for (addr, is_poll_reg) in candidates_to_refine {
                let ladder = build_candidate_ladder(is_poll_reg, config);
                let orig_model = match models.get(&addr) {
                    Some(r) => r.model.clone(),
                    None => continue,
                };
                let orig_rationale = match models.get(&addr) {
                    Some(r) => r.rationale.clone(),
                    None => String::new(),
                };
                let mut best_model = orig_model.clone();
                let mut best_trial = current.clone();
                let mut found_better = false;
                let base_score = current.score();
                let base_halted = matches!(current.exit, SysExit::Halted);
                let base_stalled = current.polled_loop;

                for cand in ladder {
                    if tried_models
                        .get(&addr)
                        .is_some_and(|seen| seen.contains(&cand))
                    {
                        continue;
                    }
                    tried_models.entry(addr).or_default().push(cand.clone());
                    if let Some(entry) = models.get_mut(&addr) {
                        entry.model = cand.clone();
                    }
                    let trial = execute_trial(
                        machine,
                        &base_snap,
                        &models,
                        &mut mounted_bases,
                        &trial_spec,
                        &mut read_uart,
                    )?;
                    let better_progress = trial.score() > best_trial.score()
                        || (trial.score() == best_trial.score()
                            && base_stalled
                            && !trial.polled_loop
                            && !found_better)
                        || (trial.score() == best_trial.score()
                            && !base_halted
                            && matches!(trial.exit, SysExit::Halted)
                            && trial.unique_pcs >= base_score.2
                            && !found_better);
                    if better_progress {
                        best_model = cand;
                        best_trial = trial;
                        found_better = true;
                        if best_trial.reached_target {
                            break;
                        }
                    }
                }

                if found_better {
                    if let Some(entry) = models.get_mut(&addr) {
                        entry.model = best_model.clone();
                        entry.rationale = if is_poll_reg {
                            format!(
                                "broke polling loop (pcs {} -> {}, uart {} -> {}B)",
                                current.unique_pcs,
                                best_trial.unique_pcs,
                                current.uart.len(),
                                best_trial.uart.len()
                            )
                        } else {
                            format!(
                                "increased progress (pcs {} -> {}, uart {} -> {}B)",
                                current.unique_pcs,
                                best_trial.unique_pcs,
                                current.uart.len(),
                                best_trial.uart.len()
                            )
                        };
                    }
                    current = best_trial;
                    // Re-run once cleanly with the winning model so `machine` matches `current`.
                    let _resync = execute_trial(
                        machine,
                        &base_snap,
                        &models,
                        &mut mounted_bases,
                        &trial_spec,
                        &mut read_uart,
                    )?;
                    sync_register_counts(&mut models, &current);
                    refined_addrs.clear();
                    let _done_this = refined_addrs.insert(addr);
                    rounds.push(RehostRoundLog {
                        round: round_idx,
                        action: "refine".to_string(),
                        addr: Some(format_hex_addr(addr)),
                        unique_pcs: current.unique_pcs,
                        uart_bytes: current.uart.len(),
                        detail: format!("promoted {} -> {:?}", format_hex_addr(addr), best_model),
                    });
                    improved = true;
                    break;
                }

                // Revert to original model when no candidate improved progress.
                if let Some(entry) = models.get_mut(&addr) {
                    entry.model = orig_model;
                    entry.rationale = orig_rationale;
                }
                let _mark = refined_addrs.insert(addr);
            }

            if !improved {
                // Ensure `machine` is synced to the last winning model set.
                let _resync = execute_trial(
                    machine,
                    &base_snap,
                    &models,
                    &mut mounted_bases,
                    &trial_spec,
                    &mut read_uart,
                )?;
                outcome = if matches!(current.exit, SysExit::Halted) {
                    RehostOutcome::Halted
                } else {
                    RehostOutcome::Converged
                };
                rounds.push(RehostRoundLog {
                    round: round_idx,
                    action: "converged".to_string(),
                    addr: None,
                    unique_pcs: current.unique_pcs,
                    uart_bytes: current.uart.len(),
                    detail: format!("no further improving refinement (exit={})", current.exit),
                });
                break;
            }
        }

        if current.reached_target {
            outcome = RehostOutcome::TargetReached;
        }

        let remaining_unmapped = machine
            .chip(chip_id)
            .map(gndli_system::Chip::unmapped_mmio_events)
            .unwrap_or_default()
            .into_iter()
            .filter(|ev| !models.contains_key(&align_down(ev.addr, config.reg_align)))
            .collect();

        let mach_fid = machine.fidelity_report();
        let stubbed_registers: Vec<StubbedRegisterSummary> = models
            .values()
            .map(|r| StubbedRegisterSummary {
                addr: format_hex_addr(r.base),
                size: r.size,
                name: r.name.clone(),
                model: r.model.clone(),
                reads: r.reads,
                writes: r.writes,
                rationale: r.rationale.clone(),
            })
            .collect();
        let stubbed_count = stubbed_registers.len();
        let machine_valid = mach_fid.valid_for_memory_corruption_poc();
        let valid_poc = stubbed_count == 0 && machine_valid;
        let worst_fidelity = if stubbed_count > 0 {
            match mach_fid.worst_fidelity() {
                Some(w) if w.to_string().eq_ignore_ascii_case("unmodeled") => w.to_string(),
                _ => "Stubbed".to_string(),
            }
        } else {
            mach_fid
                .worst_fidelity()
                .map_or_else(|| "Exact".to_string(), |w| w.to_string())
        };
        let honesty_note = if stubbed_count == 0 {
            "no MMIO registers were stubbed during rehosting".to_string()
        } else {
            format!(
                "{stubbed_count} MMIO register(s) were synthesized with stub models; NOT valid as an unstubbed memory-corruption PoC"
            )
        };
        let fidelity = RehostFidelityReport {
            valid_for_memory_corruption_poc: valid_poc,
            machine_valid_for_memory_corruption_poc: machine_valid,
            worst_fidelity,
            stubbed_count,
            stubbed_registers,
            remaining_unmapped,
            machine_fidelity_hits: mach_fid.hits(),
            honesty_note,
        };

        let profile = RehostProfile {
            version: REHOST_PROFILE_VERSION,
            board: config.board.clone(),
            arch: arch_str,
            endian: endian_str,
            entry: entry_pc,
            load_addr,
            uart_base: config.uart_base,
            registers: models.clone(),
        };

        let fuzz_config = build_fuzz_seed_config(entry_pc, &models);
        let skeleton = if config.export_skeleton {
            let mut user_ops = BTreeSet::new();
            let mut decode_gaps = BTreeMap::new();
            for hit in &fidelity.machine_fidelity_hits {
                let is_unmodeled = hit.fidelity.to_string().eq_ignore_ascii_case("unmodeled");
                if is_unmodeled {
                    let cleaned = hit
                        .component
                        .strip_prefix("userop:")
                        .or_else(|| hit.component.strip_prefix("callother:"))
                        .unwrap_or(hit.component.as_str())
                        .trim();
                    if !cleaned.is_empty() && !cleaned.starts_with("mmio") {
                        let _i = user_ops.insert(cleaned.to_string());
                    }
                }
            }
            match &current.exit {
                SysExit::UnmodeledAccess {
                    size: 0, component, ..
                } => {
                    let _i = user_ops.insert(component.clone());
                }
                SysExit::EmuExit {
                    exit: gndli_emu::EmuExit::UnmodeledOp { name, addr, .. },
                    ..
                } => {
                    let _i = user_ops.insert(name.clone());
                    let raw = machine.chip_mut(chip_id).map_or_else(Vec::new, |c| {
                        crate::fixup::sample_emu_bytes(c.emu_mut(), *addr, 16)
                    });
                    let _p = decode_gaps.insert(
                        addr.offset,
                        ObservedDecodeGap {
                            addr: addr.offset,
                            raw_bytes: raw,
                            detail: format!("unmodeled userop `{name}`"),
                        },
                    );
                }
                SysExit::EmuExit {
                    exit: gndli_emu::EmuExit::DecodeError { addr, msg },
                    ..
                } => {
                    let raw = machine.chip_mut(chip_id).map_or_else(Vec::new, |c| {
                        crate::fixup::sample_emu_bytes(c.emu_mut(), *addr, 16)
                    });
                    let _p = decode_gaps.insert(
                        addr.offset,
                        ObservedDecodeGap {
                            addr: addr.offset,
                            raw_bytes: raw,
                            detail: msg.clone(),
                        },
                    );
                }
                _ => {}
            }
            Some(build_bringup_skeleton(&BringupSkeletonInput {
                arch: &profile.arch,
                endian: &profile.endian,
                board: profile.board.as_deref(),
                models: &models,
                remaining_unmapped: &fidelity.remaining_unmapped,
                user_ops: &user_ops,
                decode_gaps: &decode_gaps,
            }))
        } else {
            None
        };

        Ok(RehostReport {
            outcome,
            reached_target: current.reached_target,
            rounds_executed: rounds.len(),
            unique_pcs: current.unique_pcs,
            uart: current.uart,
            exit: current.exit.to_string(),
            profile,
            fidelity,
            fuzz_config,
            rounds,
            skeleton,
        })
    }

    /// Run iterative rehosting using automatic UART extraction for `config.uart_base` / `config.board`.
    pub fn run(
        machine: &mut Machine,
        load_addr: u64,
        config: &RehostConfig,
    ) -> Result<RehostReport, AgentError> {
        let chip_id = ChipId(config.chip_id);
        let _span = tracing::debug_span!("rehost", chip = chip_id.0, load_addr).entered();
        let board = config.board.clone();
        let uart_base = config.uart_base;
        Self::run_with_uart(machine, load_addr, config, |m| {
            extract_default_uart(m, chip_id, board.as_deref(), uart_base)
        })
    }
}
