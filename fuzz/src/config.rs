// SPDX-License-Identifier: MIT OR Apache-2.0
//! Typed configuration and error types for the `LibAFL 0.16` Gondeli fuzzer.
//!
//! Every core stage and ablation toggle is an independent typed boolean so
//! reproducible multi-seed, equal-wall-clock ablations can enable or disable
//! each technique cleanly without code changes.

#![forbid(unsafe_code)]

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};

use libafl::schedulers::powersched::PowerSchedule;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Minimum allowed AFL-style edge-coverage map size in bytes.
pub const MIN_MAP_SIZE: usize = 256;

/// Default AFL-style edge-coverage map size (`64 KiB`).
pub const DEFAULT_MAP_SIZE: usize = 65_536;

/// Maximum allowed edge-coverage map size in bytes (`16 MiB`; prevents `next_power_of_two()` overflow).
pub const MAX_MAP_SIZE: usize = 1 << 24;

/// Default bounded CmpLog entry capacity per execution.
pub const DEFAULT_CMPLOG_CAPACITY: usize = 4_096;

/// Maximum allowed bounded CmpLog entry capacity per execution.
pub const MAX_CMPLOG_CAPACITY: usize = 1 << 20;

/// Default deterministic RNG seed for reproducible fuzzing runs.
pub const DEFAULT_SEED: u64 = 0x5eed_cafe_1234_5678;

/// Default per-execution guest instruction budget.
pub const DEFAULT_MAX_INSNS: u64 = 100_000;

/// Default maximum mutated input length in bytes.
pub const DEFAULT_INPUT_MAX_LEN: usize = 4_096;

/// Maximum allowed mutated input length in bytes (`64 MiB`).
pub const MAX_INPUT_MAX_LEN: usize = 64 * 1024 * 1024;

/// Default per-execution host timeout in milliseconds.
pub const DEFAULT_TIMEOUT_MS: u64 = 1_000;

/// Default deterministic instruction/backedge fuel cap per Lua mutation call.
pub const DEFAULT_LUA_MAX_FUEL: u32 = 100_000;

/// Default single-core launcher specification (matches [`crate::launcher::LauncherConfig`]).
pub const DEFAULT_CORES: &str = "0";

/// Maximum fault-injection probability in basis points (`100.00%`).
pub const MAX_FAULT_RATE_BPS: u16 = 10_000;

/// Errors returned by `gndli-fuzz`.
#[derive(Debug, Error)]
pub enum FuzzError {
    /// Invalid configuration or CLI flag.
    #[error("invalid fuzz configuration: {0}")]
    Config(String),
    /// Filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Error emitted by `LibAFL` / `libafl_bolts`.
    #[error("LibAFL error: {0}")]
    LibAfl(String),
    /// Error emitted by `gndli-system`.
    #[error("system error: {0}")]
    Sys(#[from] gndli_system::SysError),
    /// Error emitted by `gndli-emu`.
    #[error("emulator error: {0}")]
    Emu(#[from] gndli_emu::EmuError),
    /// Error emitted by `gndli-sleigh`.
    #[error("SLEIGH error: {0}")]
    Sleigh(#[from] gndli_sleigh::SleighError),
    /// Error emitted by `gndli-loader`.
    #[error("loader error: {0}")]
    Loader(#[from] gndli_loader::LoaderError),
    /// Error emitted by `gndli-jit`.
    #[error("JIT error: {0}")]
    Jit(#[from] gndli_jit::JitError),
    /// Snapshot load/save or verification failure.
    #[error("snapshot error: {0}")]
    Snapshot(String),
    /// Stateful fuzzing replay or tree error.
    #[error("stateful fuzz error: {0}")]
    Stateful(String),
}

impl From<libafl::Error> for FuzzError {
    fn from(err: libafl::Error) -> Self {
        Self::LibAfl(err.to_string())
    }
}

/// Power-schedule strategy used by `StdWeightedScheduler`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PowerScheduleKind {
    /// AFLFast power schedule (default baseline).
    #[default]
    Fast,
    /// AFL++ Explore schedule.
    Explore,
    /// AFL++ Exploit schedule.
    Exploit,
}

impl PowerScheduleKind {
    /// Convert into `LibAFL`'s [`PowerSchedule`].
    #[must_use]
    pub fn to_libafl(self) -> PowerSchedule {
        match self {
            Self::Fast => PowerSchedule::fast(),
            Self::Explore => PowerSchedule::explore(),
            Self::Exploit => PowerSchedule::exploit(),
        }
    }
}

impl FromStr for PowerScheduleKind {
    type Err = FuzzError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fast" => Ok(Self::Fast),
            "explore" => Ok(Self::Explore),
            "exploit" => Ok(Self::Exploit),
            other => Err(FuzzError::Config(format!(
                "unknown power schedule `{other}` (expected fast|explore|exploit)"
            ))),
        }
    }
}

/// Typed ablation & start-from-anywhere configuration for a `LibAFL 0.16` run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FuzzStrategyConfig {
    /// Enable `CalibrationStage` (execution timing & stability tracking).
    pub enable_calibration: bool,
    /// Enable `CmpLogObserver` + `I2SRandReplace` input-to-state stage.
    pub enable_cmplog: bool,
    /// Enable `ColorizationStage` before CmpLog/I2S mutation.
    pub enable_colorization: bool,
    /// Enable `Tokens` dictionary metadata and `tokens_mutations`.
    pub enable_tokens: bool,
    /// Enable crossover/splice mutations (`havoc_mutations` vs `havoc_mutations_no_crossover`).
    pub enable_splice: bool,
    /// Execute guest instructions through `gndli_jit::JitEngine` instead of Tier-0 only.
    pub enable_jit: bool,
    /// Hardened confinement mode (`--secure`): forbids JIT execution, Lua mutators,
    /// multi-core launcher spawning, symlink inputs, and host ISA cache writes.
    pub secure: bool,
    /// Power schedule for `StdWeightedScheduler`.
    pub power_schedule: PowerScheduleKind,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Maximum number of fuzzing executions before stopping.
    pub max_iters: u64,
    /// Per-execution host timeout in milliseconds.
    pub timeout_ms: u64,
    /// Per-execution guest instruction budget.
    pub max_insns: u64,
    /// Edge-coverage map size in bytes (rounded up to a power of two `>= 256`).
    pub map_size: usize,
    /// Bounded CmpLog entry capacity per execution.
    pub cmplog_capacity: usize,
    /// Optional on-disk corpus directory (`None` uses `InMemoryCorpus`).
    pub corpus_dir: Option<PathBuf>,
    /// Optional on-disk crashing-input directory (`None` uses `InMemoryCorpus`).
    pub crashes_dir: Option<PathBuf>,
    /// Optional dictionary tokens inserted when `enable_tokens` is `true`.
    pub tokens: Vec<Vec<u8>>,
    /// Stop as soon as the first crash/sanitizer objective is recorded.
    pub stop_on_first_crash: bool,
    /// Optional initial entry PC used before `run_until` executes.
    pub entry: Option<u64>,
    /// Optional PC override applied immediately before snapshotting the fuzz target.
    pub at: Option<u64>,
    /// Optional PC to warm-run up to before capturing the fuzzing reset snapshot.
    pub run_until: Option<u64>,
    /// Optional snapshot file (`GNDLSNP1`) to restore before starting.
    pub from_snapshot: Option<PathBuf>,
    /// Guest virtual address where mutated bytes are injected.
    pub input_at: Option<u64>,
    /// Optional guest register name updated with the injected byte length.
    pub input_len_reg: Option<String>,
    /// Guest addresses that terminate an execution cleanly (`ExitKind::Ok`).
    pub stop_at: Vec<u64>,
    /// Maximum number of mutated bytes written per execution.
    pub input_max_len: usize,
    /// Use `CachedOnDiskCorpus` (bounded RAM cache over `corpus_dir`) when `corpus_dir` is set.
    pub use_cached_corpus: bool,
    /// Maximum entries kept hot in `CachedOnDiskCorpus` (default `4_096`).
    pub cached_corpus_size: usize,
    /// Opt-in `sancov_8bit` multi-map counter observer (`CountersMultiMapObserver`).
    pub enable_sancov_8bit: bool,
    /// Opt-in corpus minimization (`cmin`) post-pass.
    pub enable_cmin: bool,
    /// Opt-in crashing-input minimization (`tmin`) post-pass.
    pub enable_tmin: bool,
    /// Maximum predicate trials per `tmin` run (default `1_024`).
    pub tmin_max_iters: usize,
    /// Opt-in multi-core `Launcher` + `LlmpRestartingEventManager` mode.
    pub enable_launcher: bool,
    /// Core specification for `Launcher` (default `"0"`).
    pub cores: String,
    /// Loopback LLMP broker port for `Launcher` (default `1_337`).
    pub broker_port: u16,
    /// Opt-in `Fuzztruction-Net` deterministic fault injection over `FitM` peer messages.
    pub enable_fuzztruction_net: bool,
    /// Per-message fault-injection probability in basis points (`0..=10_000`; default `0`).
    pub fault_injection_rate_bps: u16,
    /// Deterministic PRNG seed for `Fuzztruction-Net` fault injection.
    pub fault_injection_seed: u64,
    /// Opt-in `Nautilus` context-free grammar seed generation and tree mutation.
    pub enable_nautilus: bool,
    /// Path to a JSON grammar file (`[["NONTERM", "expansion"], ...]`) used when `enable_nautilus` is `true`.
    pub grammar_file: Option<PathBuf>,
    /// Maximum initial parse-tree depth for `NautilusContext` (`1..=64`; default `16`).
    pub grammar_depth: usize,
    /// Number of initial `Nautilus` grammar seeds generated (default `32`).
    pub grammar_seeds: usize,
    /// Optional path to a sandboxed Lua 5.4 mutator script (`--features lua`).
    pub lua_mutator: Option<PathBuf>,
    /// Per-call deterministic instruction fuel cap for `lua_mutator` (default `100_000`).
    pub lua_max_fuel: u32,
}

impl Default for FuzzStrategyConfig {
    fn default() -> Self {
        Self {
            enable_calibration: true,
            enable_cmplog: true,
            enable_colorization: false,
            enable_tokens: true,
            enable_splice: true,
            enable_jit: false,
            secure: false,
            power_schedule: PowerScheduleKind::Fast,
            seed: DEFAULT_SEED,
            max_iters: 10_000,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            max_insns: DEFAULT_MAX_INSNS,
            map_size: DEFAULT_MAP_SIZE,
            cmplog_capacity: DEFAULT_CMPLOG_CAPACITY,
            corpus_dir: None,
            crashes_dir: None,
            tokens: Vec::new(),
            stop_on_first_crash: false,
            entry: None,
            at: None,
            run_until: None,
            from_snapshot: None,
            input_at: None,
            input_len_reg: None,
            stop_at: Vec::new(),
            input_max_len: DEFAULT_INPUT_MAX_LEN,
            use_cached_corpus: false,
            cached_corpus_size: 4_096,
            enable_sancov_8bit: false,
            enable_cmin: false,
            enable_tmin: false,
            tmin_max_iters: 1_024,
            enable_launcher: false,
            cores: DEFAULT_CORES.to_string(),
            broker_port: crate::launcher::DEFAULT_BROKER_PORT,
            enable_fuzztruction_net: false,
            fault_injection_rate_bps: 0,
            fault_injection_seed: DEFAULT_SEED ^ 0xa5a5_5a5a_f00d_beef,
            enable_nautilus: false,
            grammar_file: None,
            grammar_depth: 16,
            grammar_seeds: 32,
            lua_mutator: None,
            lua_max_fuel: DEFAULT_LUA_MAX_FUEL,
        }
    }
}

impl FuzzStrategyConfig {
    /// Return the full production baseline with calibration, CmpLog, colorization,
    /// tokens, splice, and `Fast` power schedule enabled.
    #[must_use]
    pub fn production_baseline() -> Self {
        Self {
            enable_calibration: true,
            enable_cmplog: true,
            enable_colorization: true,
            enable_tokens: true,
            enable_splice: true,
            ..Self::default()
        }
    }

    /// Validate all numeric bounds, unsupported-mode fail-closed guards, and required settings.
    pub fn validate(&self) -> Result<(), FuzzError> {
        if self.map_size < MIN_MAP_SIZE || self.map_size > MAX_MAP_SIZE {
            return Err(FuzzError::Config(format!(
                "map_size must be in {MIN_MAP_SIZE}..={MAX_MAP_SIZE} (got {})",
                self.map_size
            )));
        }
        if self.input_max_len == 0 || self.input_max_len > MAX_INPUT_MAX_LEN {
            return Err(FuzzError::Config(format!(
                "input_max_len must be in 1..={MAX_INPUT_MAX_LEN} (got {})",
                self.input_max_len
            )));
        }
        if self.cmplog_capacity > MAX_CMPLOG_CAPACITY {
            return Err(FuzzError::Config(format!(
                "cmplog_capacity must be <= {MAX_CMPLOG_CAPACITY} (got {})",
                self.cmplog_capacity
            )));
        }
        if self.enable_cmplog && self.cmplog_capacity == 0 {
            return Err(FuzzError::Config(
                "cmplog_capacity must be > 0 when enable_cmplog is set".to_string(),
            ));
        }
        if self.timeout_ms == 0 {
            return Err(FuzzError::Config("timeout_ms must be > 0".to_string()));
        }
        if self.max_insns == 0 {
            return Err(FuzzError::Config("max_insns must be > 0".to_string()));
        }
        if self.secure && self.enable_jit {
            return Err(FuzzError::Config(
                "sandbox violation: JIT execution (--jit) is forbidden in --secure mode"
                    .to_string(),
            ));
        }
        if self.secure && self.lua_mutator.is_some() {
            return Err(FuzzError::Config(
                "sandbox violation: Lua mutator (--lua-mutator) is forbidden in --secure mode"
                    .to_string(),
            ));
        }
        if self.secure && self.enable_launcher {
            return Err(FuzzError::Config(
                "sandbox violation: multi-core launcher (--launcher / --cores / --broker-port) \
                 is forbidden in --secure mode"
                    .to_string(),
            ));
        }
        if self.enable_launcher {
            let _cores = crate::launcher::parse_cores(&self.cores)?;
            if self.broker_port == 0 {
                return Err(FuzzError::Config(
                    "broker_port must be in 1..=65535 when --launcher is enabled".to_string(),
                ));
            }
        } else if self.cores != DEFAULT_CORES
            || self.broker_port != crate::launcher::DEFAULT_BROKER_PORT
        {
            return Err(FuzzError::Config(
                "--cores and --broker-port require --launcher (enable_launcher = true)".to_string(),
            ));
        }
        if self.fault_injection_rate_bps > MAX_FAULT_RATE_BPS {
            return Err(FuzzError::Config(format!(
                "fault_injection_rate_bps must be <= {MAX_FAULT_RATE_BPS} (got {})",
                self.fault_injection_rate_bps
            )));
        }
        if self.enable_fuzztruction_net || self.fault_injection_rate_bps > 0 {
            return Err(FuzzError::Config(
                "--fuzztruction-net and --fault-rate-bps apply only to multi-message stateful \
                 traces; use `gndli-fuzz-stateful inject-faults --rate-bps <N>` or \
                 `gndli_fuzz::FitmEngine` (single-message `gndli-fuzz` has no multi-peer trace engine)"
                    .to_string(),
            ));
        }
        if self.enable_nautilus {
            if self.grammar_file.is_none() {
                return Err(FuzzError::Config(
                    "enable_nautilus requires grammar_file (--nautilus <file.json> or --grammar <file.json>)"
                        .to_string(),
                ));
            }
            if self.grammar_depth == 0 || self.grammar_depth > crate::grammar::MAX_GRAMMAR_DEPTH {
                return Err(FuzzError::Config(format!(
                    "grammar_depth must be in 1..={} when enable_nautilus is set (got {})",
                    crate::grammar::MAX_GRAMMAR_DEPTH,
                    self.grammar_depth
                )));
            }
            if self.grammar_seeds == 0 || self.grammar_seeds > crate::grammar::MAX_GRAMMAR_SEEDS {
                return Err(FuzzError::Config(format!(
                    "grammar_seeds must be in 1..={} when enable_nautilus is set (got {})",
                    crate::grammar::MAX_GRAMMAR_SEEDS,
                    self.grammar_seeds
                )));
            }
        }
        if self.lua_mutator.is_some() {
            #[cfg(not(feature = "lua"))]
            {
                return Err(FuzzError::Config(
                    "--lua-mutator requires rebuilding gndli-fuzz with `--features lua`"
                        .to_string(),
                ));
            }
            #[cfg(feature = "lua")]
            if self.lua_max_fuel == 0 {
                return Err(FuzzError::Config(
                    "lua_max_fuel must be > 0 when lua_mutator is set".to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// Verify that no existing component along `path` is an untrusted symlink, and that `..`
/// never appears after a missing component.
pub fn check_no_symlink_existing_prefix(path: &Path, label: &str) -> Result<(), FuzzError> {
    let mut cur = PathBuf::new();
    let mut seen_missing = false;
    let total = path.components().count();
    for (idx, comp) in path.components().enumerate() {
        let is_last = idx + 1 == total;
        match comp {
            Component::Prefix(p) => cur.push(p.as_os_str()),
            Component::RootDir => cur.push(Component::RootDir.as_os_str()),
            Component::CurDir => {
                if cur.as_os_str().is_empty() {
                    cur.push(".");
                }
            }
            Component::ParentDir => {
                if seen_missing {
                    return Err(FuzzError::Config(format!(
                        "{label} path `{}` contains `..` after a missing component",
                        path.display()
                    )));
                }
                cur.push("..");
            }
            Component::Normal(seg) => {
                cur.push(seg);
                if seen_missing {
                    continue;
                }
                if cfg!(target_os = "macos")
                    && matches!(cur.to_str(), Some("/tmp" | "/var" | "/etc"))
                {
                    continue;
                }
                match fs::symlink_metadata(&cur) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            return Err(FuzzError::Config(format!(
                                "{label} path `{}` traverses symlink `{}`",
                                path.display(),
                                cur.display()
                            )));
                        }
                        if !is_last && !meta.file_type().is_dir() {
                            return Err(FuzzError::Config(format!(
                                "{label} path `{}` has non-directory ancestor `{}`",
                                path.display(),
                                cur.display()
                            )));
                        }
                    }
                    Err(err) if err.kind() == io::ErrorKind::NotFound => {
                        seen_missing = true;
                    }
                    Err(err) => return Err(FuzzError::Io(err)),
                }
            }
        }
    }
    Ok(())
}

/// Verify that every component along `path` exists without traversing any untrusted symlink.
pub fn check_no_symlink_ancestors(path: &Path, label: &str) -> Result<(), FuzzError> {
    let mut cur = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => cur.push(p.as_os_str()),
            Component::RootDir => cur.push(Component::RootDir.as_os_str()),
            Component::CurDir => {
                if cur.as_os_str().is_empty() {
                    cur.push(".");
                }
            }
            Component::ParentDir => {
                cur.push("..");
            }
            Component::Normal(seg) => {
                cur.push(seg);
                if cfg!(target_os = "macos")
                    && matches!(cur.to_str(), Some("/tmp" | "/var" | "/etc"))
                {
                    continue;
                }
                let meta = fs::symlink_metadata(&cur)?;
                if meta.file_type().is_symlink() {
                    return Err(FuzzError::Config(format!(
                        "{label} path `{}` traverses symlink `{}`",
                        path.display(),
                        cur.display()
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Verify that `path` points to a real, non-symlink directory without symlink ancestors.
pub fn check_dir_no_symlink(path: &Path, label: &str) -> Result<(), FuzzError> {
    check_no_symlink_ancestors(path, label)?;
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(FuzzError::Config(format!(
            "{label} path `{}` must be a non-symlink directory",
            path.display()
        )));
    }
    Ok(())
}

/// Read a regular, non-symlink file bounded to `max_bytes`, rejecting symlinks (leaf and
/// ancestor), special files (directories/FIFOs/devices), oversized files, and open-time
/// file replacement.
pub fn read_regular_file_bounded(
    path: &Path,
    max_bytes: u64,
    label: &str,
) -> Result<Vec<u8>, FuzzError> {
    check_no_symlink_ancestors(path, label)?;
    let lmeta = fs::symlink_metadata(path)?;
    if lmeta.file_type().is_symlink() || !lmeta.file_type().is_file() {
        return Err(FuzzError::Config(format!(
            "{label} path `{}` must be a regular non-symlink file",
            path.display()
        )));
    }
    let file = File::open(path)?;
    let fmeta = file.metadata()?;
    if !fmeta.file_type().is_file() {
        return Err(FuzzError::Config(format!(
            "{label} path `{}` must be a regular file",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if fmeta.dev() != lmeta.dev() || fmeta.ino() != lmeta.ino() {
            return Err(FuzzError::Config(format!(
                "{label} path `{}` changed while opening",
                path.display()
            )));
        }
    }
    if fmeta.len() > max_bytes {
        return Err(FuzzError::Config(format!(
            "{label} `{}` exceeds {max_bytes}-byte cap ({} bytes)",
            path.display(),
            fmeta.len()
        )));
    }
    let prealloc = usize::try_from(fmeta.len())
        .unwrap_or(0)
        .min(16 * 1024 * 1024);
    let mut bytes = Vec::with_capacity(prealloc);
    let _read_count = file
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if (bytes.len() as u64) > max_bytes {
        return Err(FuzzError::Config(format!(
            "{label} `{}` exceeds {max_bytes}-byte cap",
            path.display()
        )));
    }
    Ok(bytes)
}

static ATOMIC_TMP_COUNTER: AtomicU64 = AtomicU64::new(1);
const MAX_ATOMIC_TMP_ATTEMPTS: usize = 64;

struct AtomicTempFile {
    path: PathBuf,
    file: File,
}

fn ensure_parent_dir_no_symlink(path: &Path, label: &str) -> Result<PathBuf, FuzzError> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let meta = fs::symlink_metadata(&parent)?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(FuzzError::Snapshot(format!(
            "{label} parent `{}` must be a non-symlink directory",
            parent.display()
        )));
    }
    Ok(parent)
}

fn check_dest_no_symlink(path: &Path, label: &str) -> Result<(), FuzzError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(FuzzError::Snapshot(format!(
                    "refusing to overwrite symlink {label} path `{}`",
                    path.display()
                )));
            }
            if !meta.file_type().is_file() {
                return Err(FuzzError::Snapshot(format!(
                    "{label} path `{}` exists and is not a regular file",
                    path.display()
                )));
            }
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(FuzzError::Io(err)),
    }
}

/// Atomically write `bytes` to `path` via a `create_new` sibling temporary file and `rename`,
/// refusing symlinks on both the parent directory and the destination path.
pub(crate) fn write_file_atomic_no_symlink(
    path: &Path,
    bytes: &[u8],
    label: &str,
) -> Result<(), FuzzError> {
    write_file_atomic_with_counter(path, bytes, label, &ATOMIC_TMP_COUNTER)
}

fn write_file_atomic_with_counter(
    path: &Path,
    bytes: &[u8],
    label: &str,
    counter: &AtomicU64,
) -> Result<(), FuzzError> {
    if path.as_os_str().is_empty() {
        return Err(FuzzError::Snapshot(format!(
            "{label} path must not be empty"
        )));
    }
    let parent = ensure_parent_dir_no_symlink(path, label)?;
    check_dest_no_symlink(path, label)?;

    let pid = std::process::id();
    let mut created: Option<AtomicTempFile> = None;
    let mut last_exists: Option<io::Error> = None;
    for _ in 0..MAX_ATOMIC_TMP_ATTEMPTS {
        let seq = counter.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".gndli-fuzz-{pid}-{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                created = Some(AtomicTempFile {
                    path: candidate,
                    file,
                });
                break;
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                last_exists = Some(err);
            }
            Err(err) => return Err(FuzzError::Io(err)),
        }
    }
    let Some(AtomicTempFile {
        path: tmp_path,
        file: mut tmp,
    }) = created
    else {
        let err = last_exists.unwrap_or_else(|| {
            io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("exhausted {MAX_ATOMIC_TMP_ATTEMPTS} temporary {label} filename attempts"),
            )
        });
        return Err(FuzzError::Io(err));
    };
    if let Err(err) = tmp
        .write_all(bytes)
        .and_then(|()| tmp.flush())
        .and_then(|()| tmp.sync_all())
    {
        drop(tmp);
        let _removed = fs::remove_file(&tmp_path);
        return Err(FuzzError::Io(err));
    }
    drop(tmp);

    if let Err(err) = check_dest_no_symlink(path, label) {
        let _removed = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _removed = fs::remove_file(&tmp_path);
        return Err(FuzzError::Io(err));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_roundtrip_and_validation() {
        let cfg = FuzzStrategyConfig::production_baseline();
        assert!(cfg.validate().is_ok());
        let json = serde_json::to_string(&cfg).expect("serialize");
        let back: FuzzStrategyConfig = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(cfg, back);

        let mut bad = cfg.clone();
        bad.map_size = 64;
        assert!(bad.validate().is_err());

        for bad_size in [MIN_MAP_SIZE - 1, MAX_MAP_SIZE + 1, usize::MAX] {
            let mut c = cfg.clone();
            c.map_size = bad_size;
            assert!(c.validate().is_err(), "map_size={bad_size}");
        }
        let mut max_ok = cfg.clone();
        max_ok.map_size = MAX_MAP_SIZE;
        assert!(max_ok.validate().is_ok());

        for bad_len in [0, MAX_INPUT_MAX_LEN + 1, usize::MAX] {
            let mut c = cfg.clone();
            c.input_max_len = bad_len;
            assert!(c.validate().is_err(), "input_max_len={bad_len}");
        }

        let mut bad_cmp = cfg.clone();
        bad_cmp.cmplog_capacity = MAX_CMPLOG_CAPACITY + 1;
        assert!(bad_cmp.validate().is_err());
        bad_cmp.cmplog_capacity = 0;
        assert!(bad_cmp.validate().is_err());
        bad_cmp.enable_cmplog = false;
        assert!(bad_cmp.validate().is_ok());

        let mut sc = cfg.clone();
        sc.enable_sancov_8bit = true;
        assert!(sc.validate().is_ok());

        let mut ln = cfg.clone();
        ln.enable_launcher = true;
        assert!(ln.validate().is_ok());
        ln.cores = "0-1".to_string();
        ln.broker_port = 9_999;
        assert!(ln.validate().is_ok());
        ln.cores = "0,0".to_string();
        assert!(ln.validate().is_err());
        ln.cores = "0".to_string();
        ln.broker_port = 0;
        assert!(ln.validate().is_err());

        let mut nc = cfg.clone();
        nc.cores = "0-1".to_string();
        assert!(nc.validate().is_err());

        let mut bp = cfg.clone();
        bp.broker_port = 9_999;
        assert!(bp.validate().is_err());

        let mut sec = cfg.clone();
        sec.secure = true;
        assert!(sec.validate().is_ok());
        sec.enable_sancov_8bit = true;
        assert!(sec.validate().is_ok());

        let mut sec_jit = cfg.clone();
        sec_jit.secure = true;
        sec_jit.enable_jit = true;
        assert!(sec_jit.validate().is_err());

        let mut sec_lua = cfg.clone();
        sec_lua.secure = true;
        sec_lua.lua_mutator = Some(PathBuf::from("m.lua"));
        assert!(sec_lua.validate().is_err());

        let mut sec_launcher = cfg.clone();
        sec_launcher.secure = true;
        sec_launcher.enable_launcher = true;
        assert!(sec_launcher.validate().is_err());

        let mut fz = cfg.clone();
        fz.enable_fuzztruction_net = true;
        assert!(fz.validate().is_err());

        let mut fr = cfg.clone();
        fr.fault_injection_rate_bps = 100;
        assert!(fr.validate().is_err());

        let mut nt = cfg.clone();
        nt.enable_nautilus = true;
        assert!(nt.validate().is_err());
        nt.grammar_file = Some(PathBuf::from("g.json"));
        assert!(nt.validate().is_ok());

        let mut lm = cfg;
        lm.lua_mutator = Some(PathBuf::from("m.lua"));
        #[cfg(not(feature = "lua"))]
        assert!(lm.validate().is_err());
        #[cfg(feature = "lua")]
        {
            assert!(lm.validate().is_ok());
            lm.lua_max_fuel = 0;
            assert!(lm.validate().is_err());
        }
    }

    #[test]
    fn power_schedule_parsing() {
        assert_eq!(
            PowerScheduleKind::from_str("fast").expect("fast"),
            PowerScheduleKind::Fast
        );
        assert_eq!(
            PowerScheduleKind::from_str("Explore").expect("explore"),
            PowerScheduleKind::Explore
        );
        assert_eq!(
            PowerScheduleKind::from_str("EXPLOIT").expect("exploit"),
            PowerScheduleKind::Exploit
        );
        assert!(PowerScheduleKind::from_str("unknown").is_err());
    }

    #[test]
    fn write_file_atomic_retries_stale_tmp_and_bounds_exhaustion() {
        const STALE_COUNT: u64 = 8;
        const EXTRA_BUSY: u64 = 4;
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!(
            "gndli-fuzz-atomic-test-{pid}-{}",
            ATOMIC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("mkdir");
        let target = dir.join("out.bin");

        // Use a test-local counter so retry/exhaustion predictions never race concurrent callers.
        let counter = AtomicU64::new(0);
        let mut stale_paths = Vec::new();
        for offset in 0..STALE_COUNT {
            let p = dir.join(format!(".gndli-fuzz-{pid}-{offset}.tmp"));
            fs::write(&p, b"stale").expect("seed stale");
            stale_paths.push(p);
        }
        write_file_atomic_with_counter(&target, b"fresh-payload", "snapshot", &counter)
            .expect("should skip stale temp filenames");
        assert_eq!(counter.load(Ordering::Relaxed), STALE_COUNT + 1);
        assert_eq!(fs::read(&target).expect("read target"), b"fresh-payload");
        assert_eq!(fs::read(&stale_paths[0]).expect("stale intact"), b"stale");

        let exh_start = counter.load(Ordering::Relaxed);
        for offset in 0..=(MAX_ATOMIC_TMP_ATTEMPTS as u64 + EXTRA_BUSY) {
            let p = dir.join(format!(".gndli-fuzz-{pid}-{}.tmp", exh_start + offset));
            fs::write(&p, b"busy").expect("seed busy");
        }
        let err = write_file_atomic_with_counter(&target, b"never", "snapshot", &counter)
            .expect_err("should fail when retries exhausted");
        assert!(matches!(err, FuzzError::Io(ref e) if e.kind() == io::ErrorKind::AlreadyExists));
        assert_eq!(
            counter.load(Ordering::Relaxed),
            exh_start + MAX_ATOMIC_TMP_ATTEMPTS as u64
        );
        assert_eq!(
            fs::read(&target).expect("target preserved"),
            b"fresh-payload"
        );

        let _cleaned = fs::remove_dir_all(&dir);
    }
}
