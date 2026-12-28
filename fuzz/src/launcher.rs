// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-core `LibAFL 0.16` `Launcher` and `LlmpRestartingEventManager` orchestration wrapper.
//!
//! Uses `libafl_bolts::shmem::StdShMemProvider` and `Cores::from_cmdline` with re-exec-based
//! process isolation (no `fork` feature required, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::env;
use std::net::{Ipv4Addr, SocketAddr, TcpListener};
use std::path::PathBuf;

use libafl::HasMetadata;
use libafl::corpus::HasCurrentCorpusId;
pub use libafl::events::{
    ClientDescription, EventConfig, Launcher, LlmpRestartingEventManager, setup_restarting_mgr_std,
};
use libafl::inputs::Input;
use libafl::monitors::NopMonitor;
use libafl::state::{
    HasCorpus, HasCurrentStageId, HasCurrentTestcase, HasExecutions, HasImported,
    HasLastReportTime, HasSolutions, MaybeHasClientPerfMonitor, Stoppable,
};
pub use libafl_bolts::core_affinity::Cores;
use libafl_bolts::core_affinity::get_core_ids;
use libafl_bolts::shmem::{ShMemProvider, StdShMem, StdShMemProvider};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::config::{FuzzError, check_no_symlink_existing_prefix};

/// Default local LLMP broker TCP port.
pub const DEFAULT_BROKER_PORT: u16 = 1_337;

/// Hard upper bound on the number of worker cores accepted by [`parse_cores`].
pub const MAX_LAUNCHER_CORES: usize = 1_024;

const ENV_AFL_LAUNCHER_CLIENT: &str = "AFL_LAUNCHER_CLIENT";
const ENV_AFL_FUZZER_SENDER: &str = "_AFL_ENV_FUZZER_SENDER";

/// Configuration for [`launch_multicore`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LauncherConfig {
    /// Core specification accepted by `Cores::from_cmdline` (e.g. `"0"`, `"0-3"`, `"0,2"`).
    pub cores: String,
    /// Loopback LLMP broker port (default `1337`).
    pub broker_port: u16,
    /// Logical `EventConfig` label identifying this fuzzing campaign.
    pub config_name: String,
    /// Optional path redirecting child stdout on Unix.
    pub stdout_file: Option<PathBuf>,
    /// Optional remote LLMP broker address (when `spawn_broker == false`).
    pub remote_broker_addr: Option<String>,
    /// Whether this process spawns the local LLMP broker (default `true`).
    pub spawn_broker: bool,
}

impl Default for LauncherConfig {
    fn default() -> Self {
        Self {
            cores: "0".to_string(),
            broker_port: DEFAULT_BROKER_PORT,
            config_name: "gndli-fuzz".to_string(),
            stdout_file: None,
            remote_broker_addr: None,
            spawn_broker: true,
        }
    }
}

/// Concrete LLMP restarting event manager alias used by [`launch_multicore`].
pub type StdLlmpRestartingMgr<I, S> =
    LlmpRestartingEventManager<(), I, S, StdShMem, StdShMemProvider>;

/// Parse a `LibAFL` core list specification (e.g. `"0"`, `"0-1"`, `"0,2"`, `"all"`).
///
/// Rejects empty specs, malformed ranges (such as `"0-1-2"` or reversed `"3-1"`),
/// duplicate core IDs (which would otherwise mismatch `Launcher`'s broker exit count),
/// and specifications exceeding [`MAX_LAUNCHER_CORES`].
pub fn parse_cores(spec: &str) -> Result<Cores, FuzzError> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(FuzzError::Config(
            "launcher `cores` specification must not be empty".to_string(),
        ));
    }
    if trimmed.eq_ignore_ascii_case("all") {
        let available = get_core_ids()
            .map_err(|err| FuzzError::Config(format!("query host CPU cores: {err}")))?;
        if available.is_empty() {
            return Err(FuzzError::Config(
                "host reported zero available CPU cores for `--cores all`".to_string(),
            ));
        }
        let ids: Vec<usize> = available
            .into_iter()
            .take(MAX_LAUNCHER_CORES)
            .map(|c| c.0)
            .collect();
        return Ok(Cores::from(ids));
    }
    let mut seen = BTreeSet::new();
    let mut ids = Vec::new();
    for segment in trimmed.split(',') {
        let part = segment.trim();
        if part.is_empty() {
            return Err(FuzzError::Config(format!(
                "invalid --cores `{spec}`: empty comma-separated segment"
            )));
        }
        let bounds: Vec<&str> = part.split('-').collect();
        match bounds.as_slice() {
            [single] => {
                let id = single.trim().parse::<usize>().map_err(|err| {
                    FuzzError::Config(format!("invalid --cores `{spec}` (`{part}`): {err}"))
                })?;
                if !seen.insert(id) {
                    return Err(FuzzError::Config(format!(
                        "invalid --cores `{spec}`: duplicate core id {id}"
                    )));
                }
                if ids.len() >= MAX_LAUNCHER_CORES {
                    return Err(FuzzError::Config(format!(
                        "invalid --cores `{spec}`: exceeds cap of {MAX_LAUNCHER_CORES} cores"
                    )));
                }
                ids.push(id);
            }
            [lo_s, hi_s] => {
                let lo = lo_s.trim().parse::<usize>().map_err(|err| {
                    FuzzError::Config(format!("invalid --cores `{spec}` (`{part}`): {err}"))
                })?;
                let hi = hi_s.trim().parse::<usize>().map_err(|err| {
                    FuzzError::Config(format!("invalid --cores `{spec}` (`{part}`): {err}"))
                })?;
                if lo > hi {
                    return Err(FuzzError::Config(format!(
                        "invalid --cores `{spec}`: reversed range `{part}`"
                    )));
                }
                let span = hi.saturating_sub(lo).saturating_add(1);
                if ids.len().saturating_add(span) > MAX_LAUNCHER_CORES {
                    return Err(FuzzError::Config(format!(
                        "invalid --cores `{spec}`: exceeds cap of {MAX_LAUNCHER_CORES} cores"
                    )));
                }
                for id in lo..=hi {
                    if !seen.insert(id) {
                        return Err(FuzzError::Config(format!(
                            "invalid --cores `{spec}`: duplicate core id {id}"
                        )));
                    }
                    ids.push(id);
                }
            }
            _ => {
                return Err(FuzzError::Config(format!(
                    "invalid --cores `{spec}`: malformed range `{part}`"
                )));
            }
        }
    }
    if ids.is_empty() {
        return Err(FuzzError::Config(format!(
            "invalid --cores `{spec}`: no cores selected"
        )));
    }
    Ok(Cores::from(ids))
}

/// Verify that every CPU core in `cores` exists on the current host so `Launcher`'s
/// broker never waits forever for an unspawned core.
pub fn validate_cores_available(cores: &Cores) -> Result<(), FuzzError> {
    let available =
        get_core_ids().map_err(|err| FuzzError::Config(format!("query host CPU cores: {err}")))?;
    let available_set: BTreeSet<usize> = available.iter().map(|c| c.0).collect();
    let missing: Vec<usize> = cores
        .ids
        .iter()
        .map(|c| c.0)
        .filter(|id| !available_set.contains(id))
        .collect();
    if !missing.is_empty() {
        return Err(FuzzError::Config(format!(
            "requested core id(s) {missing:?} from `--cores {}` are unavailable on this host \
             (available count: {})",
            cores.cmdline,
            available_set.len()
        )));
    }
    Ok(())
}

pub(crate) fn is_launcher_child_env() -> bool {
    env::var_os(ENV_AFL_LAUNCHER_CLIENT).is_some() || env::var_os(ENV_AFL_FUZZER_SENDER).is_some()
}

/// Launch one or more `LibAFL 0.16` worker instances managed by [`Launcher`] and
/// [`LlmpRestartingEventManager`].
///
/// Treats `libafl::Error::ShuttingDown` as a clean `Ok(())` exit.
pub fn launch_multicore<I, S, CF>(cfg: &LauncherConfig, run_client: CF) -> Result<(), FuzzError>
where
    I: DeserializeOwned + Input,
    S: DeserializeOwned
        + Serialize
        + HasCurrentStageId
        + HasImported
        + HasCurrentTestcase<I>
        + HasSolutions<I>
        + Stoppable
        + HasMetadata
        + HasExecutions
        + HasLastReportTime
        + MaybeHasClientPerfMonitor
        + HasCurrentCorpusId
        + HasCorpus<I>,
    CF: FnOnce(
        Option<S>,
        StdLlmpRestartingMgr<I, S>,
        ClientDescription,
    ) -> Result<(), libafl::Error>,
{
    let cores = parse_cores(&cfg.cores)?;
    validate_cores_available(&cores)?;
    if cfg.broker_port == 0 {
        return Err(FuzzError::Config(
            "launcher `broker_port` must be in 1..=65535".to_string(),
        ));
    }
    if let Some(ref stdout_path) = cfg.stdout_file {
        check_no_symlink_existing_prefix(stdout_path, "launcher stdout_file")?;
    }
    let remote_addr: Option<SocketAddr> = match cfg.remote_broker_addr.as_deref() {
        Some(raw) if !raw.trim().is_empty() => {
            let parsed: SocketAddr = raw.trim().parse().map_err(|err| {
                FuzzError::Config(format!("invalid remote_broker_addr `{raw}`: {err}"))
            })?;
            if !parsed.ip().is_loopback() {
                return Err(FuzzError::Config(format!(
                    "remote_broker_addr `{raw}` must be a loopback address"
                )));
            }
            Some(parsed)
        }
        _ => None,
    };
    if cfg.spawn_broker && !is_launcher_child_env() {
        let probe = TcpListener::bind((Ipv4Addr::LOCALHOST, cfg.broker_port)).map_err(|err| {
            FuzzError::Config(format!(
                "launcher broker_port {} unavailable on 127.0.0.1: {err}",
                cfg.broker_port
            ))
        })?;
        drop(probe);
    }
    let shmem_provider = StdShMemProvider::new()?;
    let stdout_str = cfg
        .stdout_file
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned());
    let mut builder = Launcher::builder()
        .shmem_provider(shmem_provider)
        .broker_port(cfg.broker_port)
        .configuration(EventConfig::from_name(&cfg.config_name))
        .monitor(NopMonitor::new())
        .run_client(run_client)
        .cores(&cores)
        .spawn_broker(cfg.spawn_broker);
    if let Some(remote) = remote_addr {
        builder = builder.remote_broker_addr(Some(remote));
    }
    #[cfg(unix)]
    if let Some(ref path_s) = stdout_str {
        builder = builder.stdout_file(Some(path_s.as_str()));
    }
    #[cfg(not(unix))]
    let _unused = stdout_str;

    match builder.build().launch() {
        Ok(()) | Err(libafl::Error::ShuttingDown) => Ok(()),
        Err(err) => Err(FuzzError::LibAfl(err.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launcher_config_and_core_parsing() {
        let cfg = LauncherConfig::default();
        assert_eq!(cfg.broker_port, DEFAULT_BROKER_PORT);
        let single = parse_cores("0").expect("single core");
        assert_eq!(single.ids.len(), 1);
        let multi = parse_cores("0-2").expect("range");
        assert_eq!(multi.ids.len(), 3);
        let all = parse_cores("all").expect("all cores");
        assert!(!all.ids.is_empty());
        assert!(validate_cores_available(&all).is_ok());

        for bad in [
            "",
            "not-a-core",
            "2-1",
            "0-1-2",
            "0,0",
            "0-1,1",
            "0,",
            "0-999999",
        ] {
            assert!(parse_cores(bad).is_err(), "expected rejection for `{bad}`");
        }
        let unavailable = parse_cores("99999").expect("parse high core id");
        assert!(validate_cores_available(&unavailable).is_err());
    }
}
