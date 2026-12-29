// SPDX-License-Identifier: MIT OR Apache-2.0
//! Production-grade `LibAFL 0.16` fuzzing harness driving `gndli-emu` / `gndli-jit`.
//!
//! Wires `StdMapObserver` (wrapped in `HitcountsMapObserver`), `CalibrationStage`,
//! `ColorizationStage`, `IndexesLenTimeMinimizerScheduler<StdWeightedScheduler>` with
//! configurable `PowerSchedule`, `StdPowerMutationalStage`, `CmpLogObserver`
//! (`StdCmpObserver`) + `I2SRandReplace`, `Tokens`, `havoc_mutations` (or
//! `havoc_mutations_no_crossover` when splice is disabled), `InProcessExecutor`,
//! `InMemoryCorpus` / `OnDiskCorpus`, `TimeObserver`, and `< 1 ms` CoW snapshot restore
//! via `gndli_system::fuzz::FuzzDriver`.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::fs;
use std::hash::Hash;
use std::path::Path;
use std::rc::Rc;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Serializes `LibAFL`'s `InProcessExecutor` within a process so concurrent threads (e.g.
/// `cargo test --test-threads=2`) never race on `LibAFL`'s global signal-handler state.
static INPROCESS_EXECUTOR_LOCK: Mutex<()> = Mutex::new(());

pub(crate) fn acquire_inprocess_executor_lock() -> MutexGuard<'static, ()> {
    INPROCESS_EXECUTOR_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

use gndli_core::Address;
use gndli_emu::{EmuExit, Emulator};
use gndli_jit::{JitConfig, JitEngine};
use gndli_system::fuzz::{CmpLogEntry, FuzzDriver, FuzzOutcome, InputTarget};
use libafl::corpus::{
    CachedOnDiskCorpus, Corpus, EnableDisableCorpus, InMemoryCorpus, OnDiskCorpus,
};
use libafl::events::{
    AwaitRestartSafe, EventFirer, EventReceiver, EventRestarter, HasEventManagerId,
    ProgressReporter, SendExiting, SimpleEventManager,
};
use libafl::executors::{ExitKind, InProcessExecutor};
use libafl::feedbacks::{CrashFeedback, MaxMapFeedback, TimeFeedback};
use libafl::fuzzer::{Evaluator, Fuzzer, StdFuzzer};
use libafl::inputs::{BytesInput, HasTargetBytes};
use libafl::monitors::NopMonitor;
use libafl::mutators::{
    HavocScheduledMutator, I2SRandReplace, Tokens, havoc_mutations, havoc_mutations_no_crossover,
    tokens_mutations,
};
use libafl::observers::{
    CanTrack, CmpMap, CmpValues, ExplicitTracking, HitcountsIterableMapObserver,
    HitcountsMapObserver, MapObserver, MultiMapObserver, Observer, StdCmpObserver, StdMapObserver,
    TimeObserver,
};
use libafl::schedulers::{IndexesLenTimeMinimizerScheduler, StdWeightedScheduler};
use libafl::stages::{
    CalibrationStage, ColorizationStage, OptionalStage, StdMutationalStage, StdPowerMutationalStage,
};
use libafl::state::{HasCorpus, HasExecutions, HasMaxSize, HasSolutions, StdState};
use libafl::{HasMetadata, feedback_or};
use libafl_bolts::ownedref::{OwnedMutSlice, OwnedRefMut};
use libafl_bolts::rands::StdRand;
use libafl_bolts::tuples::tuple_list;
use libafl_bolts::{AsIter, HasLen, Named};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::config::{
    FuzzError, FuzzStrategyConfig, check_dir_no_symlink, check_no_symlink_existing_prefix,
};
use crate::grammar::{NautilusBytesMutator, NautilusGrammar, NautilusInput, ScopedChunkDir};
#[cfg(feature = "lua")]
use crate::lua_mutator::CitLuaMutator;
#[cfg(test)]
use crate::snapshot::{SNAPSHOT_MAGIC, SNAPSHOT_VERSION, SnapshotPayload, SnapshotRegion};
pub use crate::snapshot::{load_emu_snapshot, save_emu_snapshot};

const SANCOV_8BIT_BANKS: usize = 4;
pub(crate) const MAX_CRASHING_INPUTS: usize = 64;
const MAX_RESTORE_SAMPLES: usize = 4_096;

/// Alias for `LibAFL 0.16`'s standard comparison-logging observer.
pub type CmpLogObserver<'a, CM = GondeliCmpMap> = StdCmpObserver<'a, CM>;

/// `sancov_8bit` multi-map 8-bit saturating counter observer built directly on `LibAFL 0.16`'s
/// `MultiMapObserver` wrapped in `HitcountsIterableMapObserver`.
pub type CountersMultiMapObserver<'a> =
    HitcountsIterableMapObserver<MultiMapObserver<'a, u8, false>>;

/// Construct a [`CountersMultiMapObserver`] over `maps` (one `u8` 8-bit counter map per module).
pub fn build_sancov_8bit_observer(
    name: &'static str,
    maps: Vec<Vec<u8>>,
) -> CountersMultiMapObserver<'static> {
    HitcountsIterableMapObserver::new(MultiMapObserver::owned(name, maps))
}

fn build_sancov_8bit_slice_observer<'a>(
    name: &'static str,
    slices: Vec<OwnedMutSlice<'a, u8>>,
) -> CountersMultiMapObserver<'a> {
    HitcountsIterableMapObserver::new(MultiMapObserver::new(name, slices))
}

/// Serializable, bounded `CmpMap` populated from `FuzzDriver::last_cmplog`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GondeliCmpMap {
    entries: Vec<CmpValues>,
    capacity: usize,
}

impl GondeliCmpMap {
    /// Create a new empty comparison map with bounded `capacity >= 1`.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: Vec::new(),
            capacity: capacity.max(1),
        }
    }

    /// Replace recorded comparison entries from a Gondeli [`FuzzDriver`] trace.
    pub fn load_from_driver(&mut self, rows: &[CmpLogEntry]) {
        self.entries.clear();
        for row in rows.iter().take(self.capacity) {
            let val = match row.width {
                1 => CmpValues::U8((row.lhs as u8, row.rhs as u8, false)),
                2 => CmpValues::U16((row.lhs as u16, row.rhs as u16, false)),
                4 => CmpValues::U32((row.lhs as u32, row.rhs as u32, false)),
                _ => CmpValues::U64((row.lhs, row.rhs, false)),
            };
            self.entries.push(val);
        }
    }
}

impl HasLen for GondeliCmpMap {
    fn len(&self) -> usize {
        self.entries.len()
    }
}

impl CmpMap for GondeliCmpMap {
    fn len(&self) -> usize {
        self.entries.len()
    }

    fn executions_for(&self, idx: usize) -> usize {
        usize::from(idx < self.entries.len())
    }

    fn usable_executions_for(&self, idx: usize) -> usize {
        usize::from(idx < self.entries.len())
    }

    fn values_of(&self, idx: usize, execution: usize) -> Option<CmpValues> {
        if execution == 0 {
            self.entries.get(idx).cloned()
        } else {
            None
        }
    }

    fn reset(&mut self) -> Result<(), libafl::Error> {
        self.entries.clear();
        Ok(())
    }
}

/// Safe interior-mutable handle sharing [`GondeliCmpMap`] between the harness closure and
/// [`StdCmpObserver`] via `OwnedRefMut::owned`, avoiding raw-pointer aliasing.
#[derive(Clone, Debug)]
struct SharedCmpMap(Rc<RefCell<GondeliCmpMap>>);

impl Serialize for SharedCmpMap {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.borrow().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SharedCmpMap {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(Self(Rc::new(RefCell::new(GondeliCmpMap::deserialize(
            deserializer,
        )?))))
    }
}

impl HasLen for SharedCmpMap {
    fn len(&self) -> usize {
        HasLen::len(&*self.0.borrow())
    }
}

impl CmpMap for SharedCmpMap {
    fn len(&self) -> usize {
        CmpMap::len(&*self.0.borrow())
    }

    fn executions_for(&self, idx: usize) -> usize {
        self.0.borrow().executions_for(idx)
    }

    fn usable_executions_for(&self, idx: usize) -> usize {
        self.0.borrow().usable_executions_for(idx)
    }

    fn values_of(&self, idx: usize, execution: usize) -> Option<CmpValues> {
        self.0.borrow().values_of(idx, execution)
    }

    fn reset(&mut self) -> Result<(), libafl::Error> {
        self.0.borrow_mut().reset()
    }
}

/// Summary returned after [`run_fuzzer`] finishes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FuzzReport {
    /// Total guest executions performed.
    pub executions: u64,
    /// Number of interesting inputs kept in the main corpus.
    pub corpus_size: usize,
    /// Number of crash solutions recorded.
    pub crashes: u64,
    /// Number of timeout outcomes observed.
    pub timeouts: u64,
    /// Number of inline sanitizer violations observed.
    pub sanitizers: u64,
    /// Number of unique coverage edges discovered.
    pub unique_edges: usize,
    /// Total wall-clock duration in milliseconds.
    pub elapsed_ms: u64,
    /// Median snapshot restore latency in nanoseconds.
    pub median_restore_ns: u64,
    /// Deduplicated crashing inputs captured in order of discovery (bounded to 64).
    pub crashing_inputs: Vec<Vec<u8>>,
    /// Number of initial seeds retained when `FuzzStrategyConfig::enable_cmin` ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cmin_kept: Option<usize>,
    /// Unique 8-bit saturating counter edges discovered via [`CountersMultiMapObserver`]
    /// when `FuzzStrategyConfig::enable_sancov_8bit` is enabled (`None` otherwise).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sancov_8bit_edges: Option<usize>,
}

/// Return `true` when token mutation is enabled and at least one non-empty token is configured.
#[must_use]
pub fn should_enable_token_stage(cfg: &FuzzStrategyConfig) -> bool {
    cfg.enable_tokens && cfg.tokens.iter().any(|tok| !tok.is_empty())
}

/// Apply start-from-anywhere positioning (`from_snapshot`, `entry`, `run_until`, `at`, `stop_at`).
pub fn prepare_emulator(emu: &mut Emulator, cfg: &FuzzStrategyConfig) -> Result<(), FuzzError> {
    if let Some(ref snap_path) = cfg.from_snapshot {
        load_emu_snapshot(snap_path, emu)?;
    }
    let space = emu.isa_info().default_space;
    if let Some(entry_pc) = cfg.entry {
        emu.cpu_mut().halted = false;
        emu.set_pc(Address::new(space, entry_pc));
    }
    if let Some(until_pc) = cfg.run_until {
        let target = Address::new(space, until_pc);
        let had_bp = emu.has_breakpoint(target);
        emu.add_breakpoint(target);
        let exit = emu.run(cfg.max_insns);
        if !had_bp {
            let _ = emu.remove_breakpoint(target); // HYGIENE: temporary warmup breakpoint cleanup
        }
        if !matches!(exit, EmuExit::Breakpoint(addr) if addr.offset == until_pc) {
            return Err(FuzzError::Config(format!(
                "run_until {until_pc:#x} stopped early with {exit}"
            )));
        }
    }
    if let Some(at_pc) = cfg.at {
        emu.cpu_mut().halted = false;
        emu.set_pc(Address::new(space, at_pc));
    }
    for &stop_pc in &cfg.stop_at {
        emu.add_breakpoint(Address::new(space, stop_pc));
    }
    Ok(())
}

/// Hook for snapshotting and restoring auxiliary host-side emulation state (such as a
/// [`gndli_emu::LinuxUserEnv`] syscall handler) alongside [`FuzzDriver`]'s CPU/MMU restore.
pub trait IterationReset {
    /// Capture the baseline state right after [`prepare_emulator`] (including any
    /// `--run-until` warmup) and before corpus minimization, fuzzing, or testcase minimization.
    ///
    /// # Errors
    /// Returns an error if the underlying state cannot be locked or captured.
    fn capture_baseline(&mut self) -> Result<(), FuzzError>;

    /// Restore the previously captured baseline state after a single emulator iteration.
    ///
    /// # Errors
    /// Returns an error if the underlying state cannot be locked or restored.
    fn restore_baseline(&mut self) -> Result<(), FuzzError>;
}

/// Execute a complete single-process `LibAFL 0.16` fuzzing campaign against `emu`.
pub fn run_fuzzer(
    emu: &mut Emulator,
    target: InputTarget,
    seeds: &[Vec<u8>],
    cfg: &FuzzStrategyConfig,
) -> Result<FuzzReport, FuzzError> {
    run_fuzzer_inner(emu, target, seeds, cfg, None)
}

/// Execute a complete single-process `LibAFL 0.16` fuzzing campaign against `emu`, capturing
/// `reset`'s baseline right after [`prepare_emulator`] and restoring it after every `cmin`,
/// fuzz, and `tmin` run.
pub fn run_fuzzer_with_reset<'r>(
    emu: &mut Emulator,
    target: InputTarget,
    seeds: &[Vec<u8>],
    cfg: &FuzzStrategyConfig,
    reset: &mut (dyn IterationReset + 'r),
) -> Result<FuzzReport, FuzzError> {
    run_fuzzer_inner(emu, target, seeds, cfg, Some(reset))
}

pub(crate) struct PreparedCampaign {
    pub(crate) nautilus_grammar: Option<NautilusGrammar>,
    pub(crate) nautilus_trees: Vec<NautilusInput>,
    #[cfg(feature = "lua")]
    pub(crate) lua_mutator: Option<CitLuaMutator>,
    pub(crate) effective_seeds: Vec<Vec<u8>>,
    pub(crate) cmin_kept: Option<usize>,
    pub(crate) pre_fuzz_snap: Option<gndli_emu::EmuSnapshot>,
}

fn ensure_output_dir(path: &Path, secure: bool, label: &str) -> Result<(), FuzzError> {
    if secure {
        check_no_symlink_existing_prefix(path, label)?;
    }
    fs::create_dir_all(path)?;
    if secure {
        check_dir_no_symlink(path, label)?;
    }
    Ok(())
}

pub(crate) fn prepare_campaign<'r>(
    emu: &mut Emulator,
    target: &InputTarget,
    seeds: &[Vec<u8>],
    cfg: &FuzzStrategyConfig,
    reset: &mut Option<&mut (dyn IterationReset + 'r)>,
) -> Result<PreparedCampaign, FuzzError> {
    if cfg.secure && cfg.enable_jit {
        return Err(FuzzError::Config(
            "sandbox violation: JIT execution (--jit) is forbidden in --secure mode".to_string(),
        ));
    }
    if cfg.secure && cfg.lua_mutator.is_some() {
        return Err(FuzzError::Config(
            "sandbox violation: Lua mutator (--lua-mutator) is forbidden in --secure mode"
                .to_string(),
        ));
    }
    #[cfg(feature = "lua")]
    let lua_mutator = match cfg.lua_mutator {
        Some(ref path) => Some(CitLuaMutator::from_file(
            path,
            cfg.input_max_len,
            cfg.lua_max_fuel,
        )?),
        None => None,
    };

    let nautilus_grammar = if cfg.enable_nautilus {
        let gram_path = cfg.grammar_file.as_ref().ok_or_else(|| {
            FuzzError::Config(
                "enable_nautilus requires grammar_file (--nautilus <file.json> or --grammar <file.json>)"
                    .to_string(),
            )
        })?;
        Some(NautilusGrammar::from_json_file(
            cfg.grammar_depth,
            gram_path,
        )?)
    } else {
        None
    };
    let nautilus_trees = match nautilus_grammar {
        Some(ref grammar) => grammar.generate_inputs(cfg.grammar_seeds, cfg.seed)?,
        None => Vec::new(),
    };

    let mut combined_seeds: Vec<Vec<u8>> = seeds.to_vec();
    if let Some(ref grammar) = nautilus_grammar {
        let mut seen: BTreeSet<Vec<u8>> = combined_seeds.iter().cloned().collect();
        for tree in &nautilus_trees {
            if tree.tree.rules.is_empty() {
                continue;
            }
            let raw = grammar.unparse(tree);
            if !raw.is_empty() && raw.len() <= cfg.input_max_len && seen.insert(raw.clone()) {
                combined_seeds.push(raw);
            }
        }
    }

    prepare_emulator(emu, cfg)?;
    if let Some(hook) = reset.as_deref_mut() {
        hook.capture_baseline()?;
    }

    let (effective_seeds, cmin_kept): (Vec<Vec<u8>>, Option<usize>) =
        if cfg.enable_cmin && combined_seeds.len() > 1 {
            let cmin = crate::minimize::cmin_on_emulator_with_reset(
                emu,
                target.clone(),
                cfg.max_insns,
                &combined_seeds,
                reset.as_deref_mut(),
            )?;
            let kept = cmin.kept_count;
            (cmin.kept_inputs, Some(kept))
        } else {
            (combined_seeds, None)
        };
    let pre_fuzz_snap = if cfg.enable_tmin {
        Some(emu.snapshot())
    } else {
        None
    };

    if let Some(ref cdir) = cfg.corpus_dir {
        ensure_output_dir(cdir, cfg.secure, "corpus-dir")?;
    }
    if let Some(ref sdir) = cfg.crashes_dir {
        ensure_output_dir(sdir, cfg.secure, "crashes-dir")?;
    }

    Ok(PreparedCampaign {
        nautilus_grammar,
        nautilus_trees,
        #[cfg(feature = "lua")]
        lua_mutator,
        effective_seeds,
        cmin_kept,
        pre_fuzz_snap,
    })
}

pub(crate) fn finalize_tmin<'r>(
    report: &mut FuzzReport,
    emu: &mut Emulator,
    target: &InputTarget,
    cfg: &FuzzStrategyConfig,
    pre_fuzz_snap: Option<&gndli_emu::EmuSnapshot>,
    reset: &mut Option<&mut (dyn IterationReset + 'r)>,
) -> Result<(), FuzzError> {
    if cfg.enable_tmin
        && !report.crashing_inputs.is_empty()
        && let Some(snap) = pre_fuzz_snap
    {
        let mut minimized = Vec::with_capacity(report.crashing_inputs.len());
        for crash in &report.crashing_inputs {
            emu.restore(snap);
            if let Some(hook) = reset.as_deref_mut() {
                hook.restore_baseline()?;
            }
            match crate::minimize::tmin_crash_on_emulator_with_reset(
                emu,
                target.clone(),
                cfg.max_insns,
                crash,
                cfg.tmin_max_iters,
                reset.as_deref_mut(),
            ) {
                Ok(t) => minimized.push(t.minimized),
                Err(err @ FuzzError::Snapshot(_)) => return Err(err),
                Err(_err) => minimized.push(crash.clone()),
            }
        }
        report.crashing_inputs = minimized;
    }
    Ok(())
}

fn run_fuzzer_inner<'r>(
    emu: &mut Emulator,
    target: InputTarget,
    seeds: &[Vec<u8>],
    cfg: &FuzzStrategyConfig,
    mut reset: Option<&mut (dyn IterationReset + 'r)>,
) -> Result<FuzzReport, FuzzError> {
    cfg.validate()?;
    if cfg.enable_launcher {
        return Err(FuzzError::Config(
            "single-process run_fuzzer does not spawn multi-core workers \
             (use run_fuzzer_multicore or launch_multicore when enable_launcher is true)"
                .to_string(),
        ));
    }

    let _exec_guard = acquire_inprocess_executor_lock();
    let prepared = prepare_campaign(emu, &target, seeds, cfg, &mut reset)?;

    let mut jit = if cfg.enable_jit {
        Some(JitEngine::new(JitConfig::default())?)
    } else {
        None
    };

    let ctx = RunContext {
        emu,
        jit: jit.as_mut(),
        target: target.clone(),
        seeds: prepared.effective_seeds.as_slice(),
        live: LiveMutators {
            nautilus: prepared
                .nautilus_grammar
                .as_ref()
                .map(|grammar| NautilusRuntime {
                    grammar,
                    initial_trees: &prepared.nautilus_trees,
                }),
            #[cfg(feature = "lua")]
            lua: prepared.lua_mutator,
        },
        reset: reset.as_deref_mut(),
    };

    let mut report = match (&cfg.corpus_dir, &cfg.crashes_dir) {
        (Some(cdir), Some(sdir)) if cfg.use_cached_corpus => {
            let corpus =
                CachedOnDiskCorpus::<BytesInput>::new(cdir, cfg.cached_corpus_size.max(1))?;
            let solutions = OnDiskCorpus::<BytesInput>::new(sdir)?;
            let mut mgr = SimpleEventManager::new(NopMonitor::new());
            run_with_corpora(ctx, cfg, corpus, solutions, None, &mut mgr)
        }
        (Some(cdir), None) if cfg.use_cached_corpus => {
            let corpus =
                CachedOnDiskCorpus::<BytesInput>::new(cdir, cfg.cached_corpus_size.max(1))?;
            let solutions = InMemoryCorpus::<BytesInput>::new();
            let mut mgr = SimpleEventManager::new(NopMonitor::new());
            run_with_corpora(ctx, cfg, corpus, solutions, None, &mut mgr)
        }
        (Some(cdir), Some(sdir)) => {
            let corpus = OnDiskCorpus::<BytesInput>::new(cdir)?;
            let solutions = OnDiskCorpus::<BytesInput>::new(sdir)?;
            let mut mgr = SimpleEventManager::new(NopMonitor::new());
            run_with_corpora(ctx, cfg, corpus, solutions, None, &mut mgr)
        }
        (Some(cdir), None) => {
            let corpus = OnDiskCorpus::<BytesInput>::new(cdir)?;
            let solutions = InMemoryCorpus::<BytesInput>::new();
            let mut mgr = SimpleEventManager::new(NopMonitor::new());
            run_with_corpora(ctx, cfg, corpus, solutions, None, &mut mgr)
        }
        (None, Some(sdir)) => {
            let corpus = InMemoryCorpus::<BytesInput>::new();
            let solutions = OnDiskCorpus::<BytesInput>::new(sdir)?;
            let mut mgr = SimpleEventManager::new(NopMonitor::new());
            run_with_corpora(ctx, cfg, corpus, solutions, None, &mut mgr)
        }
        (None, None) => {
            let corpus = InMemoryCorpus::<BytesInput>::new();
            let solutions = InMemoryCorpus::<BytesInput>::new();
            let mut mgr = SimpleEventManager::new(NopMonitor::new());
            run_with_corpora(ctx, cfg, corpus, solutions, None, &mut mgr)
        }
    }?;
    report.cmin_kept = prepared.cmin_kept;

    finalize_tmin(
        &mut report,
        emu,
        &target,
        cfg,
        prepared.pre_fuzz_snap.as_ref(),
        &mut reset,
    )?;

    Ok(report)
}

pub(crate) struct NautilusRuntime<'a> {
    pub(crate) grammar: &'a NautilusGrammar,
    pub(crate) initial_trees: &'a [NautilusInput],
}

pub(crate) struct LiveMutators<'a> {
    pub(crate) nautilus: Option<NautilusRuntime<'a>>,
    #[cfg(feature = "lua")]
    pub(crate) lua: Option<CitLuaMutator>,
}

pub(crate) struct RunContext<'a, 'r> {
    pub(crate) emu: &'a mut Emulator,
    pub(crate) jit: Option<&'a mut JitEngine>,
    pub(crate) target: InputTarget,
    pub(crate) seeds: &'a [Vec<u8>],
    pub(crate) live: LiveMutators<'a>,
    pub(crate) reset: Option<&'a mut (dyn IterationReset + 'r)>,
}

struct CoverageHarnessBuffers {
    driver: FuzzDriver,
    edges_ptr: *mut u8,
    actual_map_len: usize,
}

struct CorporaBundle<C, SC> {
    corpus: C,
    solutions: SC,
    restored_state: Option<StdState<C, BytesInput, StdRand, SC>>,
}

struct ExecRuntime<'a, 'r> {
    emu: &'a mut Emulator,
    jit: Option<&'a mut JitEngine>,
    driver: FuzzDriver,
    reset: Option<&'a mut (dyn IterationReset + 'r)>,
    reset_error: Option<String>,
    enable_cmplog: bool,
    stop_pcs: BTreeSet<u64>,
    restore_ns: Vec<u64>,
    crashing_inputs: Vec<Vec<u8>>,
}

pub(crate) fn run_with_corpora<C, SC, EM>(
    ctx: RunContext<'_, '_>,
    cfg: &FuzzStrategyConfig,
    corpus: C,
    solutions: SC,
    restored_state: Option<StdState<C, BytesInput, StdRand, SC>>,
    mgr: &mut EM,
) -> Result<FuzzReport, FuzzError>
where
    C: Corpus<BytesInput> + EnableDisableCorpus + Serialize + DeserializeOwned,
    SC: Corpus<BytesInput> + Serialize + DeserializeOwned,
    EM: EventFirer<BytesInput, StdState<C, BytesInput, StdRand, SC>>
        + EventRestarter<StdState<C, BytesInput, StdRand, SC>>
        + EventReceiver<BytesInput, StdState<C, BytesInput, StdRand, SC>>
        + ProgressReporter<StdState<C, BytesInput, StdRand, SC>>
        + SendExiting
        + AwaitRestartSafe
        + HasEventManagerId,
{
    let map_len = cfg.map_size.next_power_of_two();
    let cmplog_cap = if cfg.enable_cmplog {
        cfg.cmplog_capacity
    } else {
        0
    };
    let driver = FuzzDriver::from_emulator(
        ctx.emu,
        ctx.target.clone(),
        cfg.max_insns,
        map_len,
        cmplog_cap,
    );
    let actual_map_len = driver.virgin_map().len();

    let mut edges_buf = vec![0u8; actual_map_len].into_boxed_slice();
    let edges_ptr = edges_buf.as_mut_ptr();
    let buffers = CoverageHarnessBuffers {
        driver,
        edges_ptr,
        actual_map_len,
    };

    let report = if cfg.enable_sancov_8bit {
        if actual_map_len < SANCOV_8BIT_BANKS || !actual_map_len.is_multiple_of(SANCOV_8BIT_BANKS) {
            return Err(FuzzError::Config(format!(
                "sancov-8bit map length {actual_map_len} must be divisible by {SANCOV_8BIT_BANKS}"
            )));
        }
        let bank_len = actual_map_len / SANCOV_8BIT_BANKS;
        let mut slices = Vec::with_capacity(SANCOV_8BIT_BANKS);
        for bank in 0..SANCOV_8BIT_BANKS {
            // SAFETY: `edges_buf` owns `actual_map_len == SANCOV_8BIT_BANKS * bank_len` bytes
            // for the full duration of `run_with_map_observer`; each bank slice covers a
            // strictly disjoint `[bank * bank_len .. (bank + 1) * bank_len)` subrange, and
            // `InProcessExecutor` runs `pre_exec -> harness -> post_exec` sequentially on one
            // thread so observer reads/resets and harness writes never alias concurrently.
            let slice = unsafe {
                OwnedMutSlice::from_raw_parts_mut(edges_ptr.add(bank * bank_len), bank_len)
            };
            slices.push(slice);
        }
        let edges_observer = build_sancov_8bit_slice_observer("sancov_8bit", slices)
            .track_indices()
            .track_novelties();
        run_with_map_observer(
            ctx,
            cfg,
            buffers,
            edges_observer,
            CorporaBundle {
                corpus,
                solutions,
                restored_state,
            },
            mgr,
        )?
    } else {
        // SAFETY: `edges_buf` is a fixed-length heap allocation owned for the full duration
        // of `run_with_map_observer` (outliving `edges_observer`, `executor`, and `harness_fn`).
        // `InProcessExecutor` runs `pre_exec` -> `harness` -> `post_exec` strictly sequentially
        // on one thread, so `edges_observer` and the harness closure never access `edges_ptr`
        // concurrently.
        let raw_edges = unsafe { OwnedMutSlice::from_raw_parts_mut(edges_ptr, actual_map_len) };
        let edges_observer =
            HitcountsMapObserver::new(StdMapObserver::from_mut_slice("edges", raw_edges))
                .track_indices()
                .track_novelties();
        run_with_map_observer(
            ctx,
            cfg,
            buffers,
            edges_observer,
            CorporaBundle {
                corpus,
                solutions,
                restored_state,
            },
            mgr,
        )?
    };
    drop(edges_buf);
    Ok(report)
}

fn run_with_map_observer<C, SC, EM, O>(
    ctx: RunContext<'_, '_>,
    cfg: &FuzzStrategyConfig,
    buffers: CoverageHarnessBuffers,
    edges_observer: ExplicitTracking<O, true, true>,
    corpora: CorporaBundle<C, SC>,
    mgr: &mut EM,
) -> Result<FuzzReport, FuzzError>
where
    C: Corpus<BytesInput> + EnableDisableCorpus + Serialize + DeserializeOwned,
    SC: Corpus<BytesInput> + Serialize + DeserializeOwned,
    EM: EventFirer<BytesInput, StdState<C, BytesInput, StdRand, SC>>
        + EventRestarter<StdState<C, BytesInput, StdRand, SC>>
        + EventReceiver<BytesInput, StdState<C, BytesInput, StdRand, SC>>
        + ProgressReporter<StdState<C, BytesInput, StdRand, SC>>
        + SendExiting
        + AwaitRestartSafe
        + HasEventManagerId,
    O: MapObserver<Entry = u8>
        + Observer<BytesInput, StdState<C, BytesInput, StdRand, SC>>
        + for<'it> AsIter<'it, Item = u8>
        + Named
        + Hash
        + HasLen
        + Serialize
        + AsRef<O>
        + AsMut<O>,
{
    let CoverageHarnessBuffers {
        driver,
        edges_ptr,
        actual_map_len,
    } = buffers;
    let CorporaBundle {
        corpus,
        solutions,
        restored_state,
    } = corpora;
    let RunContext {
        emu,
        jit,
        target: _target,
        seeds,
        live,
        reset,
    } = ctx;
    let shared_cmp = Rc::new(RefCell::new(GondeliCmpMap::new(cfg.cmplog_capacity.max(1))));

    let cmplog_observer = CmpLogObserver::new(
        "cmplog",
        OwnedRefMut::owned(SharedCmpMap(Rc::clone(&shared_cmp))),
        cfg.enable_cmplog,
    );
    let time_observer = TimeObserver::new("time");

    let map_feedback = MaxMapFeedback::new(&edges_observer);
    let calibration = CalibrationStage::new(&map_feedback);
    let colorization = ColorizationStage::new(&edges_observer);

    let mut feedback = feedback_or!(map_feedback, TimeFeedback::new(&time_observer));
    let mut objective = CrashFeedback::new();

    // Keep the temporary Nautilus chunk store alive strictly longer than `state`.
    let nautilus_chunk_dir = if live.nautilus.is_some() {
        Some(ScopedChunkDir::create()?)
    } else {
        None
    };

    let mut state = match restored_state {
        Some(s) => s,
        None => StdState::new(
            StdRand::with_seed(cfg.seed),
            corpus,
            solutions,
            &mut feedback,
            &mut objective,
        )?,
    };
    state.set_max_size(cfg.input_max_len);

    if let (Some(nr), Some(dir)) = (&live.nautilus, &nautilus_chunk_dir)
        && !state.has_metadata::<crate::grammar::NautilusChunksMetadata>()
    {
        nr.grammar
            .attach_chunks_metadata(&mut state, dir.path(), nr.initial_trees)?;
    }

    let use_tokens = should_enable_token_stage(cfg);
    if use_tokens && !state.has_metadata::<Tokens>() {
        let mut tokens = Tokens::new();
        for tok in &cfg.tokens {
            if !tok.is_empty() {
                let _ = tokens.add_token(tok); // HYGIENE: duplicate tokens return false intentionally
            }
        }
        state.add_metadata(tokens);
    }

    let scheduler = IndexesLenTimeMinimizerScheduler::new(
        &edges_observer,
        StdWeightedScheduler::with_schedule(
            &mut state,
            &edges_observer,
            Some(cfg.power_schedule.to_libafl()),
        ),
    );
    let mut fuzzer = StdFuzzer::new(scheduler, feedback, objective);

    let runtime = RefCell::new(ExecRuntime {
        emu,
        jit,
        driver,
        reset,
        reset_error: None,
        enable_cmplog: cfg.enable_cmplog,
        stop_pcs: cfg.stop_at.iter().copied().collect(),
        restore_ns: Vec::new(),
        crashing_inputs: Vec::new(),
    });

    let mut harness_fn = |input: &BytesInput| -> ExitKind {
        let bytes = input.target_bytes();
        let slice: &[u8] = bytes.as_ref();
        let mut rt = runtime.borrow_mut();
        if rt.reset_error.is_some() {
            return ExitKind::Crash;
        }
        let res = {
            let ExecRuntime {
                emu, jit, driver, ..
            } = &mut *rt;
            match jit {
                Some(engine) => driver.run_one_jit(emu, engine, slice),
                None => driver.run_one(emu, slice),
            }
        };
        if let Some(hook) = rt.reset.as_deref_mut()
            && let Err(err) = hook.restore_baseline()
        {
            rt.reset_error = Some(err.to_string());
            return ExitKind::Crash;
        }
        let Ok(run_res) = res else {
            return ExitKind::Crash;
        };
        if rt.restore_ns.len() < MAX_RESTORE_SAMPLES {
            rt.restore_ns.push(run_res.restore_ns);
        }
        let cov = rt.driver.last_coverage_map();
        let copy_len = cov.len().min(actual_map_len);
        // SAFETY: `edges_ptr` is valid for `actual_map_len` writable bytes and is not
        // borrowed by `edges_observer` while the harness closure executes.
        unsafe {
            core::ptr::copy_nonoverlapping(cov.as_ptr(), edges_ptr, copy_len);
        }
        if rt.enable_cmplog {
            shared_cmp
                .borrow_mut()
                .load_from_driver(rt.driver.last_cmplog());
        }
        match run_res.outcome {
            FuzzOutcome::Ok | FuzzOutcome::Halted | FuzzOutcome::Unmodeled { .. } => ExitKind::Ok,
            FuzzOutcome::Timeout => ExitKind::Timeout,
            FuzzOutcome::Crash { addr, .. } if rt.stop_pcs.contains(&addr) => ExitKind::Ok,
            FuzzOutcome::Crash { .. } | FuzzOutcome::Sanitizer { .. } => {
                if rt.crashing_inputs.len() < MAX_CRASHING_INPUTS
                    && !rt.crashing_inputs.iter().any(|b| b == slice)
                {
                    rt.crashing_inputs.push(slice.to_vec());
                }
                ExitKind::Crash
            }
        }
    };

    let mut executor = InProcessExecutor::builder()
        .harness(&mut harness_fn)
        .observers(tuple_list!(edges_observer, cmplog_observer, time_observer))
        .fuzzer(&mut fuzzer)
        .state(&mut state)
        .event_mgr(mgr)
        .timeout(Duration::from_millis(cfg.timeout_ms))
        .build()?;

    let t0 = Instant::now();
    if state.corpus().count() == 0 {
        let default_seed = [vec![0u8; 4]];
        let seed_list = if seeds.is_empty() {
            &default_seed[..]
        } else {
            seeds
        };
        for seed in seed_list {
            let input = BytesInput::new(seed.clone());
            let _ = fuzzer.add_input(&mut state, &mut executor, mgr, input)?; // HYGIENE: seed corpus id unused
            if runtime.borrow().reset_error.is_some() {
                break;
            }
            if cfg.stop_on_first_crash && state.solutions().count() > 0 {
                break;
            }
        }
    }

    let cal_stage = OptionalStage::new(cfg.enable_calibration.then_some(tuple_list!(calibration)));
    let col_stage =
        OptionalStage::new(cfg.enable_colorization.then_some(tuple_list!(colorization)));
    let i2s_stage = OptionalStage::new(cfg.enable_cmplog.then(|| {
        tuple_list!(StdMutationalStage::new(HavocScheduledMutator::new(
            tuple_list!(I2SRandReplace::new())
        )))
    }));
    let tok_stage = OptionalStage::new(use_tokens.then(|| {
        tuple_list!(StdMutationalStage::new(HavocScheduledMutator::new(
            tokens_mutations()
        )))
    }));
    #[cfg(feature = "lua")]
    let lua_stage = OptionalStage::new(live.lua.map(|m| tuple_list!(StdMutationalStage::new(m))));
    #[cfg(not(feature = "lua"))]
    let lua_stage = OptionalStage::new(None::<()>);
    let nautilus_stage = OptionalStage::new(live.nautilus.map(|nr| {
        tuple_list!(StdMutationalStage::new(NautilusBytesMutator::new(
            nr.grammar,
            cfg.input_max_len,
        )))
    }));
    let splice_power = OptionalStage::new(cfg.enable_splice.then(|| {
        tuple_list!(StdPowerMutationalStage::new(HavocScheduledMutator::new(
            havoc_mutations()
        )))
    }));
    let nosplice_power = OptionalStage::new((!cfg.enable_splice).then(|| {
        tuple_list!(StdPowerMutationalStage::new(HavocScheduledMutator::new(
            havoc_mutations_no_crossover()
        )))
    }));

    let mut stages = tuple_list!(
        cal_stage,
        col_stage,
        i2s_stage,
        tok_stage,
        lua_stage,
        nautilus_stage,
        splice_power,
        nosplice_power
    );

    while *state.executions() < cfg.max_iters {
        if runtime.borrow().reset_error.is_some() {
            break;
        }
        if cfg.stop_on_first_crash && state.solutions().count() > 0 {
            break;
        }
        if state.corpus().count() == 0 {
            break;
        }
        match fuzzer.fuzz_one(&mut stages, &mut executor, &mut state, mgr) {
            Ok(_) => {}
            Err(libafl::Error::ShuttingDown) => break,
            Err(err) => return Err(err.into()),
        }
    }

    let elapsed_ms = t0.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
    let corpus_size = state.corpus().count();
    let total_execs = *state.executions();
    drop(stages);
    drop(executor);
    drop(state);
    drop(nautilus_chunk_dir);

    let mut rt = runtime.into_inner();
    if let Some(msg) = rt.reset_error {
        return Err(FuzzError::Snapshot(msg));
    }
    rt.restore_ns.sort_unstable();
    let median_restore_ns = if rt.restore_ns.is_empty() {
        0
    } else {
        rt.restore_ns[rt.restore_ns.len() / 2]
    };
    let stats = *rt.driver.stats();

    Ok(FuzzReport {
        executions: total_execs,
        corpus_size,
        crashes: stats.crashes,
        timeouts: stats.timeouts,
        sanitizers: stats.sanitizers,
        unique_edges: stats.unique_edges,
        elapsed_ms,
        median_restore_ns,
        crashing_inputs: rt.crashing_inputs,
        cmin_kept: None,
        sancov_8bit_edges: cfg.enable_sancov_8bit.then_some(stats.unique_edges),
    })
}

#[cfg(test)]
#[path = "harness_tests.rs"]
mod tests;
