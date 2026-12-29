// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-core `LibAFL 0.16` campaign orchestration backed by [`crate::launcher::launch_multicore`].
//!
//! Each worker runs the shared `StdFuzzer` harness over [`crate::launcher::StdLlmpRestartingMgr`],
//! commits its per-worker [`FuzzReport`] atomically before signaling LLMP shutdown, and the
//! launcher root process aggregates all worker reports fail-closed.

#![forbid(unsafe_code)]

use std::fs::{self, DirBuilder};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use gndli_emu::Emulator;
use gndli_jit::{JitConfig, JitEngine};
use gndli_system::fuzz::InputTarget;
use libafl::corpus::{
    CachedOnDiskCorpus, Corpus, EnableDisableCorpus, InMemoryCorpus, OnDiskCorpus,
};
use libafl::events::{AwaitRestartSafe, SendExiting};
use libafl::inputs::BytesInput;
use libafl::state::StdState;
use libafl_bolts::rands::StdRand;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::config::{
    FuzzError, FuzzStrategyConfig, read_regular_file_bounded, write_file_atomic_no_symlink,
};
use crate::harness::{
    FuzzReport, IterationReset, LiveMutators, MAX_CRASHING_INPUTS, NautilusRuntime,
    PreparedCampaign, RunContext, acquire_inprocess_executor_lock, finalize_tmin, prepare_campaign,
    run_with_corpora,
};
use crate::launcher::{
    ClientDescription, LauncherConfig, is_launcher_child_env, launch_multicore, parse_cores,
    validate_cores_available,
};

const WORKER_SEED_STRIDE: u64 = 0x9e37_79b9_7f4a_7c15;
const MAX_REPORT_DIR_ATTEMPTS: usize = 64;
const MAX_WORKER_REPORT_BYTES: u64 = 16 * 1024 * 1024;

static REPORT_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Serialize, Deserialize)]
enum WorkerReportFile {
    Ok(FuzzReport),
    Err(String),
}

struct ScopedReportDir {
    path: PathBuf,
    owner_pid: u32,
    started_as_child: bool,
}

impl ScopedReportDir {
    fn create(started_as_child: bool) -> Result<Self, FuzzError> {
        let owner_pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let mut last_exists: Option<io::Error> = None;
        for _ in 0..MAX_REPORT_DIR_ATTEMPTS {
            let seq = REPORT_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate =
                std::env::temp_dir().join(format!("gndli-fuzz-mc-{owner_pid}-{seq}-{nanos}"));
            let mut builder = DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                let _b = builder.mode(0o700);
            }
            match builder.create(&candidate) {
                Ok(()) => {
                    return Ok(Self {
                        path: candidate,
                        owner_pid,
                        started_as_child,
                    });
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                    last_exists = Some(err);
                }
                Err(err) => return Err(FuzzError::Io(err)),
            }
        }
        Err(FuzzError::Io(last_exists.unwrap_or_else(|| {
            io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("exhausted {MAX_REPORT_DIR_ATTEMPTS} multicore report dir attempts"),
            )
        })))
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScopedReportDir {
    fn drop(&mut self) {
        if std::process::id() == self.owner_pid && !self.started_as_child {
            let _removed = fs::remove_dir_all(&self.path);
        }
    }
}

/// Execute a multi-core `LibAFL 0.16` campaign via [`launch_multicore`], returning
/// `Ok(Some(report))` in the launcher root process and `Ok(None)` in worker/broker children.
pub fn run_fuzzer_multicore(
    emu: &mut Emulator,
    target: InputTarget,
    seeds: &[Vec<u8>],
    cfg: &FuzzStrategyConfig,
) -> Result<Option<FuzzReport>, FuzzError> {
    run_fuzzer_multicore_inner(emu, target, seeds, cfg, None)
}

/// Execute a multi-core `LibAFL 0.16` campaign via [`launch_multicore`] with an auxiliary
/// [`IterationReset`] hook, returning `Ok(Some(report))` in the launcher root process and
/// `Ok(None)` in worker/broker children.
pub fn run_fuzzer_multicore_with_reset<'r>(
    emu: &mut Emulator,
    target: InputTarget,
    seeds: &[Vec<u8>],
    cfg: &FuzzStrategyConfig,
    reset: &mut (dyn IterationReset + 'r),
) -> Result<Option<FuzzReport>, FuzzError> {
    run_fuzzer_multicore_inner(emu, target, seeds, cfg, Some(reset))
}

fn aggregate_worker_reports(
    report_dir: &Path,
    expected_workers: usize,
    elapsed_ms: u64,
    cmin_kept: Option<usize>,
    enable_sancov_8bit: bool,
) -> Result<FuzzReport, FuzzError> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(report_dir)? {
        let path = entry?.path();
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("worker_") && n.ends_with(".json"))
        {
            entries.push(path);
        }
    }
    entries.sort();

    let mut reports = Vec::with_capacity(entries.len());
    for path in entries {
        let bytes = read_regular_file_bounded(&path, MAX_WORKER_REPORT_BYTES, "worker report")?;
        let parsed: WorkerReportFile = serde_json::from_slice(&bytes).map_err(|err| {
            FuzzError::LibAfl(format!("parse worker report `{}`: {err}", path.display()))
        })?;
        match parsed {
            WorkerReportFile::Ok(rep) => reports.push(rep),
            WorkerReportFile::Err(msg) => {
                return Err(FuzzError::LibAfl(format!(
                    "multi-core worker failed: {msg}"
                )));
            }
        }
    }
    if reports.len() != expected_workers {
        return Err(FuzzError::LibAfl(format!(
            "multi-core launcher collected {} worker report(s), expected {expected_workers}",
            reports.len()
        )));
    }

    let mut executions = 0u64;
    let mut corpus_size = 0usize;
    let mut crashes = 0u64;
    let mut timeouts = 0u64;
    let mut sanitizers = 0u64;
    let mut unique_edges = 0usize;
    let mut sancov_edges = 0usize;
    let mut restore_samples = Vec::with_capacity(reports.len());
    let mut crashing_inputs: Vec<Vec<u8>> = Vec::new();

    for rep in reports {
        executions = executions.saturating_add(rep.executions);
        corpus_size = corpus_size.max(rep.corpus_size);
        crashes = crashes.saturating_add(rep.crashes);
        timeouts = timeouts.saturating_add(rep.timeouts);
        sanitizers = sanitizers.saturating_add(rep.sanitizers);
        unique_edges = unique_edges.max(rep.unique_edges);
        if let Some(sc) = rep.sancov_8bit_edges {
            sancov_edges = sancov_edges.max(sc);
        }
        restore_samples.push(rep.median_restore_ns);
        for inp in rep.crashing_inputs {
            if crashing_inputs.len() < MAX_CRASHING_INPUTS
                && !crashing_inputs.iter().any(|existing| existing == &inp)
            {
                crashing_inputs.push(inp);
            }
        }
    }
    restore_samples.sort_unstable();
    let median_restore_ns = restore_samples
        .get(restore_samples.len() / 2)
        .copied()
        .unwrap_or(0);

    Ok(FuzzReport {
        executions,
        corpus_size,
        crashes,
        timeouts,
        sanitizers,
        unique_edges,
        elapsed_ms,
        median_restore_ns,
        crashing_inputs,
        cmin_kept,
        sancov_8bit_edges: enable_sancov_8bit.then_some(sancov_edges),
    })
}

struct MulticoreLaunchContext<'a, 'r> {
    launcher_cfg: &'a LauncherConfig,
    report_dir: &'a Path,
    emu: &'a mut Emulator,
    target: InputTarget,
    cfg: &'a FuzzStrategyConfig,
    prepared: PreparedCampaign,
    reset: Option<&'a mut (dyn IterationReset + 'r)>,
}

fn run_multicore_with_corpora<C, SC, CF, SF>(
    mctx: MulticoreLaunchContext<'_, '_>,
    make_corpus: CF,
    make_solutions: SF,
) -> Result<(), FuzzError>
where
    C: Corpus<BytesInput> + EnableDisableCorpus + Serialize + DeserializeOwned,
    SC: Corpus<BytesInput> + Serialize + DeserializeOwned,
    CF: FnOnce() -> Result<C, FuzzError>,
    SF: FnOnce() -> Result<SC, FuzzError>,
{
    type WorkerState<C, SC> = StdState<C, BytesInput, StdRand, SC>;

    let MulticoreLaunchContext {
        launcher_cfg,
        report_dir,
        emu,
        target,
        cfg,
        prepared,
        mut reset,
    } = mctx;

    launch_multicore::<BytesInput, WorkerState<C, SC>, _>(
        launcher_cfg,
        move |restored_state, mut mgr, client_desc: ClientDescription| {
            let _exec_guard = acquire_inprocess_executor_lock();
            let mut worker_cfg = cfg.clone();
            worker_cfg.seed = cfg
                .seed
                .wrapping_add((client_desc.id() as u64).wrapping_mul(WORKER_SEED_STRIDE));

            let outcome: Result<FuzzReport, FuzzError> = (|| {
                let mut jit = if worker_cfg.enable_jit {
                    Some(JitEngine::new(JitConfig::default())?)
                } else {
                    None
                };
                let corpus = make_corpus()?;
                let solutions = make_solutions()?;
                let ctx = RunContext {
                    emu,
                    jit: jit.as_mut(),
                    target: target.clone(),
                    seeds: prepared.effective_seeds.as_slice(),
                    live: LiveMutators {
                        nautilus: prepared.nautilus_grammar.as_ref().map(|grammar| {
                            NautilusRuntime {
                                grammar,
                                initial_trees: &prepared.nautilus_trees,
                            }
                        }),
                        #[cfg(feature = "lua")]
                        lua: prepared.lua_mutator,
                    },
                    reset: reset.as_deref_mut(),
                };
                let mut rep = run_with_corpora(
                    ctx,
                    &worker_cfg,
                    corpus,
                    solutions,
                    restored_state,
                    &mut mgr,
                )?;
                rep.cmin_kept = prepared.cmin_kept;
                finalize_tmin(
                    &mut rep,
                    emu,
                    &target,
                    &worker_cfg,
                    prepared.pre_fuzz_snap.as_ref(),
                    &mut reset,
                )?;
                Ok(rep)
            })();

            let payload = match outcome {
                Ok(rep) => WorkerReportFile::Ok(rep),
                Err(err) => WorkerReportFile::Err(err.to_string()),
            };
            let report_path = report_dir.join(format!("worker_{}.json", client_desc.id()));
            let write_res = serde_json::to_vec(&payload)
                .map_err(|err| FuzzError::LibAfl(format!("encode worker report: {err}")))
                .and_then(|encoded| {
                    write_file_atomic_no_symlink(&report_path, &encoded, "worker report")
                });
            let exit_res = mgr.send_exiting();
            mgr.await_restart_safe();
            if let Err(err) = write_res {
                return Err(libafl::Error::unknown(err.to_string()));
            }
            exit_res
        },
    )
}

fn run_fuzzer_multicore_inner<'r>(
    emu: &mut Emulator,
    target: InputTarget,
    seeds: &[Vec<u8>],
    cfg: &FuzzStrategyConfig,
    mut reset: Option<&mut (dyn IterationReset + 'r)>,
) -> Result<Option<FuzzReport>, FuzzError> {
    let mut mc_cfg = cfg.clone();
    mc_cfg.enable_launcher = true;
    mc_cfg.validate()?;
    let cores = parse_cores(&mc_cfg.cores)?;
    validate_cores_available(&cores)?;

    let started_as_child = is_launcher_child_env();
    let prepared = prepare_campaign(emu, &target, seeds, &mc_cfg, &mut reset)?;
    let cmin_kept = prepared.cmin_kept;
    let launcher_pid = std::process::id();
    let report_dir = ScopedReportDir::create(started_as_child)?;
    let report_dir_path = report_dir.path().to_path_buf();
    let launcher_cfg = LauncherConfig {
        cores: mc_cfg.cores.clone(),
        broker_port: mc_cfg.broker_port,
        config_name: "gndli-fuzz".to_string(),
        stdout_file: None,
        remote_broker_addr: None,
        spawn_broker: true,
    };

    let t0 = Instant::now();
    let cdir_opt = mc_cfg.corpus_dir.clone();
    let sdir_opt = mc_cfg.crashes_dir.clone();
    let cached = mc_cfg.use_cached_corpus;
    let cached_size = mc_cfg.cached_corpus_size.max(1);
    let mctx = MulticoreLaunchContext {
        launcher_cfg: &launcher_cfg,
        report_dir: &report_dir_path,
        emu,
        target,
        cfg: &mc_cfg,
        prepared,
        reset,
    };

    match (cdir_opt, sdir_opt) {
        (Some(cdir), Some(sdir)) if cached => run_multicore_with_corpora(
            mctx,
            move || Ok(CachedOnDiskCorpus::<BytesInput>::new(&cdir, cached_size)?),
            move || Ok(OnDiskCorpus::<BytesInput>::new(&sdir)?),
        )?,
        (Some(cdir), None) if cached => run_multicore_with_corpora(
            mctx,
            move || Ok(CachedOnDiskCorpus::<BytesInput>::new(&cdir, cached_size)?),
            || Ok(InMemoryCorpus::<BytesInput>::new()),
        )?,
        (Some(cdir), Some(sdir)) => run_multicore_with_corpora(
            mctx,
            move || Ok(OnDiskCorpus::<BytesInput>::new(&cdir)?),
            move || Ok(OnDiskCorpus::<BytesInput>::new(&sdir)?),
        )?,
        (Some(cdir), None) => run_multicore_with_corpora(
            mctx,
            move || Ok(OnDiskCorpus::<BytesInput>::new(&cdir)?),
            || Ok(InMemoryCorpus::<BytesInput>::new()),
        )?,
        (None, Some(sdir)) => run_multicore_with_corpora(
            mctx,
            || Ok(InMemoryCorpus::<BytesInput>::new()),
            move || Ok(OnDiskCorpus::<BytesInput>::new(&sdir)?),
        )?,
        (None, None) => run_multicore_with_corpora(
            mctx,
            || Ok(InMemoryCorpus::<BytesInput>::new()),
            || Ok(InMemoryCorpus::<BytesInput>::new()),
        )?,
    }

    if std::process::id() != launcher_pid || started_as_child {
        return Ok(None);
    }

    let elapsed_ms = t0.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
    let aggregated = aggregate_worker_reports(
        report_dir.path(),
        cores.ids.len(),
        elapsed_ms,
        cmin_kept,
        mc_cfg.enable_sancov_8bit,
    )?;
    Ok(Some(aggregated))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregate_worker_reports_merges_and_fails_closed_on_missing_or_error() {
        let dir = ScopedReportDir::create(false).expect("create dir");
        let rep1 = FuzzReport {
            executions: 100,
            corpus_size: 4,
            crashes: 1,
            timeouts: 2,
            sanitizers: 0,
            unique_edges: 12,
            elapsed_ms: 50,
            median_restore_ns: 1_000,
            crashing_inputs: vec![b"G!".to_vec(), b"G!a".to_vec()],
            cmin_kept: None,
            sancov_8bit_edges: Some(12),
        };
        let rep2 = FuzzReport {
            executions: 150,
            corpus_size: 6,
            crashes: 2,
            timeouts: 1,
            sanitizers: 1,
            unique_edges: 18,
            elapsed_ms: 60,
            median_restore_ns: 3_000,
            crashing_inputs: vec![b"G!".to_vec(), b"G!b".to_vec()],
            cmin_kept: None,
            sancov_8bit_edges: Some(18),
        };
        let b1 = serde_json::to_vec(&WorkerReportFile::Ok(rep1)).expect("encode 1");
        let b2 = serde_json::to_vec(&WorkerReportFile::Ok(rep2)).expect("encode 2");
        write_file_atomic_no_symlink(&dir.path().join("worker_1.json"), &b1, "w1").expect("w1");
        // Missing worker_2 fails closed when expected_workers == 2.
        assert!(aggregate_worker_reports(dir.path(), 2, 77, Some(2), true).is_err());

        write_file_atomic_no_symlink(&dir.path().join("worker_2.json"), &b2, "w2").expect("w2");
        let merged = aggregate_worker_reports(dir.path(), 2, 77, Some(2), true).expect("merge");
        assert_eq!(merged.executions, 250);
        assert_eq!(merged.corpus_size, 6);
        assert_eq!(merged.crashes, 3);
        assert_eq!(merged.timeouts, 3);
        assert_eq!(merged.sanitizers, 1);
        assert_eq!(merged.unique_edges, 18);
        assert_eq!(merged.elapsed_ms, 77);
        assert_eq!(merged.cmin_kept, Some(2));
        assert_eq!(merged.sancov_8bit_edges, Some(18));
        assert_eq!(
            merged.crashing_inputs,
            vec![b"G!".to_vec(), b"G!a".to_vec(), b"G!b".to_vec()]
        );

        // Worker error propagates fail-closed.
        let b_err = serde_json::to_vec(&WorkerReportFile::Err("boom".to_string())).expect("err");
        write_file_atomic_no_symlink(&dir.path().join("worker_2.json"), &b_err, "w2").expect("w2");
        let err = aggregate_worker_reports(dir.path(), 2, 77, None, false).expect_err("err");
        assert!(err.to_string().contains("boom"));
    }
}
