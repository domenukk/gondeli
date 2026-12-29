// SPDX-License-Identifier: MIT OR Apache-2.0
//! Excluded `LibAFL 0.16` production and stateful fuzzing sub-workspace for Gondeli.
//!
//! Keeps the `LibAFL` dependency tree outside the lean 17-crate root workspace
//! (including `gndli-specs`, `gndli-lua`, and `gndli-sandbox-launch`) while
//! reusing `gndli-emu`, `gndli-jit`, `gndli-sleigh`, `gndli-loader`, and `gndli-system`.
//! All transitive dependencies are strictly permissive (`0` GPL/LGPL/AGPL/MPL-only;
//! `libafl_qemu` and `libafl_unicorn` are never depended upon).

pub mod config;
pub mod fitm;
pub mod grammar;
pub mod harness;
pub mod launcher;
#[cfg(feature = "lua")]
pub mod lua_mutator;
pub mod minimize;
mod multicore;
mod snapshot;
pub mod stateful;
pub mod stats;

pub use config::{
    DEFAULT_CMPLOG_CAPACITY, DEFAULT_CORES, DEFAULT_INPUT_MAX_LEN, DEFAULT_LUA_MAX_FUEL,
    DEFAULT_MAP_SIZE, DEFAULT_MAX_INSNS, DEFAULT_SEED, DEFAULT_TIMEOUT_MS, FuzzError,
    FuzzStrategyConfig, MAX_CMPLOG_CAPACITY, MAX_FAULT_RATE_BPS, MAX_INPUT_MAX_LEN, MAX_MAP_SIZE,
    MIN_MAP_SIZE, PowerScheduleKind,
};
pub use fitm::{
    ColdReplayReport, FaultInjectionConfig, FaultKind, FitmConfig, FitmEngine, FitmTurnReport,
    InjectedFault, PeerKind, PeerSpec, TraceFrame, apply_fuzztruction_faults,
    cold_start_replay_trace, mutate_last_entry, mutate_random_entry,
};
pub use grammar::{
    DEFAULT_GRAMMAR_DEPTH, MAX_GRAMMAR_DEPTH, MAX_GRAMMAR_FILE_BYTES, MAX_GRAMMAR_RULES,
    MAX_GRAMMAR_SEEDS, NautilusBytesConverter, NautilusBytesMutator, NautilusChunksMetadata,
    NautilusContext, NautilusGenerator, NautilusGrammar, NautilusInput, NautilusRandomMutator,
    NautilusRecursionMutator, NautilusSpliceMutator,
};
pub use harness::{
    CmpLogObserver, CountersMultiMapObserver, FuzzReport, GondeliCmpMap, IterationReset,
    build_sancov_8bit_observer, load_emu_snapshot, run_fuzzer, run_fuzzer_with_reset,
    save_emu_snapshot, should_enable_token_stage,
};
pub use launcher::{
    ClientDescription, Cores, DEFAULT_BROKER_PORT, EventConfig, Launcher, LauncherConfig,
    LlmpRestartingEventManager, MAX_LAUNCHER_CORES, StdLlmpRestartingMgr, launch_multicore,
    parse_cores, setup_restarting_mgr_std, validate_cores_available,
};
#[cfg(feature = "lua")]
pub use lua_mutator::{CitLuaMutator, MAX_LUA_SCRIPT_BYTES};
pub use minimize::{
    CminReport, TminReport, cmin_corpus, cmin_on_emulator, extract_coverage_tuples,
    hitcount_bucket, tmin_crash_on_emulator, tmin_input,
};
pub use multicore::{run_fuzzer_multicore, run_fuzzer_multicore_with_reset};
pub use stateful::{
    ChannelId, DEFAULT_SNAPSHOT_TREE_CAP, MessageSequence, SnapshotNodeId, SnapshotTree,
    StatefulHarness, StatefulRunStats, StatefulTrace, channel_indices, classify_emu_exit,
    lift_sequence, trace_from_messages,
};
pub use stats::{
    AblationSeries, ComparisonSummary, EffectMagnitude, SampleSummary, compare_ablation_reports,
    compare_named, mann_whitney_u, summarize_sample,
};
