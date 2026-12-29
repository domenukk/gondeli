// SPDX-License-Identifier: MIT OR Apache-2.0
//! Safe `#![forbid(unsafe_code)]` multi-machine `WorldRuntime` wrapper for `gndli-ffi`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_agent::gndli_sleigh::Decoder;
use gndli_agent::gndli_system::{
    ChipId, ChipSnapshot, ClusterSnapshot, DEFAULT_QUANTUM_PS, MachineSnapshot, NetLinkProfile,
    NetPortId, SysError, WorldExit, WorldRunReport, WorldRuntime, WorldSnapshot, WorldSpec,
    WorldTtdSession,
};
use gndli_agent::{SandboxMode, encode_hex};

use crate::dto::{FfiWorldReverseReport, FfiWorldRunReport, encode_dto};
use crate::emu::load_isa_cached;
use crate::error::FfiError;
use crate::sandbox::{check_jit_allowed, global_sandbox_mode};
use crate::sys::{format_run_report, format_step_exit, to_chip_id};

/// Maximum buffered UART TX bytes retained per `(machine, chip_id)` endpoint (`4 MiB`).
pub(crate) const MAX_SERIAL_BUFFER_BYTES: usize = 4 * 1024 * 1024;

/// Default checkpoint spacing for automatic world TTD recording.
const DEFAULT_WORLD_TTD_CHECKPOINT_INTERVAL: u64 = 16;

/// Maximum per-call quanta budget recorded automatically into the world TTD timeline.
const MAX_WORLD_TTD_AUTO_QUANTA: u64 = 16_384;

/// Maximum retained automatic TTD checkpoints per world handle (bounds memory growth).
const MAX_WORLD_TTD_CHECKPOINTS: usize = 256;

/// Monotonic unique identifier counter assigned to each [`FfiWorld`] instance.
static NEXT_WORLD_ID: AtomicU64 = AtomicU64::new(1);

fn next_world_id() -> u64 {
    NEXT_WORLD_ID.fetch_add(1, Ordering::Relaxed)
}

/// Named lookup key for buffered UART TX output per machine and chip.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SerialEndpoint {
    machine: String,
    chip_id: u16,
}

/// Return the default compiler-spec tag for well-known full Ghidra language IDs so
/// `WorldRuntime::from_spec` shares cache entries with `gndli_machine_new_board`.
fn default_cspec_for(lang: &str) -> Option<&'static str> {
    match lang.trim() {
        "AARCH64:LE:64:v8A" | "ARM:LE:32:v7" | "ARM:LE:32:v8" | "ARM:LE:32:Cortex" => {
            Some("default")
        }
        "RISCV:LE:64:default"
        | "RISCV:LE:32:default"
        | "x86:LE:64:default"
        | "x86:LE:32:default" => Some("gcc"),
        _ => None,
    }
}

/// Optional cached ISA resolver backed by [`load_isa_cached`].
struct WorldIsaResolver {
    sleigh_dir: Option<String>,
    cache_dir: Option<String>,
}

impl WorldIsaResolver {
    fn new(sleigh_dir: Option<&str>, cache_dir: Option<&str>) -> Self {
        let norm_sleigh = sleigh_dir
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let norm_cache = cache_dir
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        Self {
            sleigh_dir: norm_sleigh,
            cache_dir: norm_cache,
        }
    }

    fn resolve(&self, lang: &str) -> Result<Arc<dyn Decoder>, FfiError> {
        // An absent/empty `sleigh_dir` passes `""` so `load_isa_cached` selects the compiled-in
        // Tier-1 `gndli-specs` bundle, matching `Emulator`, `Machine`, and `Session`.
        let dir = self.sleigh_dir.as_deref().unwrap_or("");
        let isa = load_isa_cached(
            dir,
            self.cache_dir.as_deref(),
            lang,
            default_cspec_for(lang),
        )?;
        let dec: Arc<dyn Decoder> = isa;
        Ok(dec)
    }
}

/// Map a [`SysError`] into the most specific [`FfiError`] status code.
fn map_sys_error(op: &str, err: SysError) -> FfiError {
    match err {
        SysError::UnknownChip(_) | SysError::UnknownSmmu(_) => {
            FfiError::not_found(format!("{op}: {err}"))
        }
        SysError::InvalidConfig(ref msg) => {
            let lower = msg.to_ascii_lowercase();
            if lower.contains("unknown") || lower.contains("not found") || lower.contains("missing")
            {
                FfiError::not_found(format!("{op}: {msg}"))
            } else {
                FfiError::invalid_arg(format!("{op}: {msg}"))
            }
        }
        SysError::Snapshot(ref msg) => FfiError::invalid_arg(format!("{op}: {msg}")),
        other => FfiError::runtime_error(format!("{op}: {other}")),
    }
}

fn format_world_exit(exit: &WorldExit) -> String {
    match exit {
        WorldExit::Halted => "halted".to_owned(),
        WorldExit::QuantumLimit => "quantum_limit".to_owned(),
        WorldExit::Stopped => "stopped".to_owned(),
        WorldExit::MachineStop { node, exit } => format!("machine_stop({node}): {exit}"),
        WorldExit::UserNodeStop { node, exit } => format!("user_node_stop({node}): {exit}"),
    }
}

fn build_machine_insns_map(rep: &WorldRunReport) -> BTreeMap<String, BTreeMap<String, u64>> {
    let mut machine_insns: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    for (name, chips) in &rep.machine_insns {
        let mut per_chip: BTreeMap<String, u64> = BTreeMap::new();
        for (cid, count) in chips {
            let _prev = per_chip.insert(cid.0.to_string(), *count);
        }
        let _prev = machine_insns.insert(name.clone(), per_chip);
    }
    machine_insns
}

fn format_world_run_report(rep: &WorldRunReport) -> Result<String, FfiError> {
    encode_dto(&FfiWorldRunReport {
        exit: format_world_exit(&rep.exit),
        sim_time_ps: rep.sim_time.as_ps().to_string(),
        sim_time_ps_u64: rep.sim_time.as_ps().min(u128::from(u64::MAX)) as u64,
        quanta_executed: rep.quanta_executed,
        machine_insns: build_machine_insns_map(rep),
        user_node_insns: rep.user_node_insns.clone(),
        switch_forwarded: rep.switch_forwarded,
        state_digest: encode_hex(&rep.state_digest),
    })
}

fn format_world_reverse_report(
    rep: &WorldRunReport,
    current_quantum: u64,
    max_quantum: u64,
) -> Result<String, FfiError> {
    encode_dto(&FfiWorldReverseReport {
        exit: format_world_exit(&rep.exit),
        sim_time_ps: rep.sim_time.as_ps().to_string(),
        sim_time_ps_u64: rep.sim_time.as_ps().min(u128::from(u64::MAX)) as u64,
        quanta_executed: rep.quanta_executed,
        current_quantum,
        max_quantum,
        machine_insns: build_machine_insns_map(rep),
        user_node_insns: rep.user_node_insns.clone(),
        switch_forwarded: rep.switch_forwarded,
        state_digest: encode_hex(&rep.state_digest),
    })
}

/// Portable full-world snapshot stored behind [`crate::HandleKind::WorldSnapshot`].
///
/// Cross-world portability (including `to_bytes` / `from_bytes`) is validated on
/// restore by [`WorldRuntime::restore`].
pub(crate) struct TaggedWorldSnapshot {
    snap: WorldSnapshot,
}

impl TaggedWorldSnapshot {
    /// Serialize this snapshot into its authenticated portable byte encoding.
    pub(crate) fn to_bytes(&self) -> Result<Vec<u8>, FfiError> {
        self.snap
            .to_bytes()
            .map_err(|err| FfiError::runtime_error(format!("world snapshot to_bytes: {err}")))
    }

    /// Decode and authenticate a portable world snapshot from raw bytes.
    pub(crate) fn from_bytes(data: &[u8]) -> Result<Self, FfiError> {
        let snap = WorldSnapshot::from_bytes(data)
            .map_err(|err| FfiError::parse_error(format!("world snapshot from_bytes: {err}")))?;
        Ok(Self { snap })
    }
}

/// Per-machine snapshot bound to the originating world instance and machine name.
pub(crate) struct TaggedWorldMachineSnapshot {
    world_id: u64,
    machine: String,
    snap: MachineSnapshot,
}

/// Per-cluster snapshot bound to the originating world instance, machine, and cluster name.
pub(crate) struct TaggedWorldClusterSnapshot {
    world_id: u64,
    machine: String,
    cluster: String,
    snap: ClusterSnapshot,
}

/// Per-chip snapshot bound to the originating world instance, machine name, and chip ID.
pub(crate) struct TaggedWorldChipSnapshot {
    world_id: u64,
    machine: String,
    chip: ChipId,
    snap: ChipSnapshot,
}

/// Opaque multi-machine world stored behind a [`crate::HandleKind::World`] handle.
pub(crate) struct FfiWorld {
    world_id: u64,
    world: WorldRuntime,
    sandbox: SandboxMode,
    has_jit_chips: bool,
    ttd: Option<WorldTtdSession>,
    serial_tx: BTreeMap<SerialEndpoint, VecDeque<u8>>,
}

impl FfiWorld {
    /// Construct an empty world (`quantum_ps == 0` uses [`DEFAULT_QUANTUM_PS`]).
    pub(crate) fn new(quantum_ps: u64) -> Self {
        let q = if quantum_ps == 0 {
            DEFAULT_QUANTUM_PS
        } else {
            u128::from(quantum_ps)
        };
        Self {
            world_id: next_world_id(),
            world: WorldRuntime::with_quantum_ps(q),
            sandbox: global_sandbox_mode(),
            has_jit_chips: false,
            ttd: None,
            serial_tx: BTreeMap::new(),
        }
    }

    /// Construct a world from a JSON or TOML [`WorldSpec`] string.
    ///
    /// When `sleigh_dir` is `None` (or empty), boardless/empty specs succeed and Tier-1 ISAs
    /// load from the compiled-in `gndli-specs` bundle (non-Tier-1 ISAs fail with `not_found`).
    pub(crate) fn from_spec_json(
        spec_str: &str,
        sleigh_dir: Option<&str>,
        cache_dir: Option<&str>,
    ) -> Result<Self, FfiError> {
        let sandbox = global_sandbox_mode();
        let spec = WorldSpec::from_str_auto(spec_str)
            .map_err(|err| FfiError::parse_error(format!("parse world spec: {err}")))?;
        let requests_jit = spec
            .machines
            .iter()
            .any(|m| m.chips.iter().any(|c| c.use_jit));
        if requests_jit {
            check_jit_allowed(sandbox)?;
        }
        let resolver = WorldIsaResolver::new(sleigh_dir, cache_dir);
        let mut resolver_err: Option<FfiError> = None;
        let world = WorldRuntime::from_spec(&spec, |lang| match resolver.resolve(lang) {
            Ok(dec) => Ok(dec),
            Err(err) => {
                let msg = err.message.clone();
                if resolver_err.is_none() {
                    resolver_err = Some(err);
                }
                Err(SysError::InvalidConfig(msg))
            }
        });
        match world {
            Ok(runtime) => Ok(Self {
                world_id: next_world_id(),
                world: runtime,
                sandbox,
                has_jit_chips: requests_jit,
                ttd: None,
                serial_tx: BTreeMap::new(),
            }),
            Err(err) => match resolver_err {
                Some(ffi_err) => Err(ffi_err),
                None => Err(map_sys_error("world from_spec", err)),
            },
        }
    }

    fn check_exec_jit_policy(&self) -> Result<(), FfiError> {
        if self.has_jit_chips {
            check_jit_allowed(self.sandbox)?;
        }
        Ok(())
    }

    /// Return the current `WorldStatus` serialized as JSON.
    pub(crate) fn status_json(&self) -> Result<String, FfiError> {
        let status = self.world.status();
        serde_json::to_string(&status)
            .map_err(|err| FfiError::runtime_error(format!("serialize world status: {err}")))
    }

    /// Start (un-stop) world scheduling.
    pub(crate) fn start(&mut self) {
        self.world.start_world();
    }

    /// Stop world scheduling.
    pub(crate) fn stop(&mut self) {
        self.world.stop_world();
    }

    /// Return `true` if the world is currently stopped.
    pub(crate) fn is_stopped(&self) -> bool {
        self.world.is_world_stopped()
    }

    /// Reset the world and discard buffered UART TX bytes.
    pub(crate) fn reset(&mut self) -> Result<(), FfiError> {
        self.world
            .reset()
            .map_err(|err| map_sys_error("world reset", err))?;
        self.ttd = None;
        self.serial_tx.clear();
        Ok(())
    }

    /// Run all unpaused machines and user nodes for up to `max_quanta` quanta.
    pub(crate) fn run_quanta(&mut self, max_quanta: u64) -> Result<String, FfiError> {
        self.check_exec_jit_policy()?;
        let can_record_ttd = max_quanta > 0
            && max_quanta <= MAX_WORLD_TTD_AUTO_QUANTA
            && !self.world.is_world_stopped()
            && self.world.ttd_supported();
        if can_record_ttd {
            if self.ttd.is_none() {
                let sess = self
                    .world
                    .start_ttd(DEFAULT_WORLD_TTD_CHECKPOINT_INTERVAL)
                    .map_err(|err| map_sys_error("world start_ttd", err))?;
                self.ttd = Some(sess);
            }
            if let Some(ref mut ttd) = self.ttd {
                let projected_cps = ttd
                    .checkpoint_count()
                    .saturating_add((max_quanta / DEFAULT_WORLD_TTD_CHECKPOINT_INTERVAL) as usize);
                if projected_cps <= MAX_WORLD_TTD_CHECKPOINTS {
                    let rep = ttd
                        .record_quanta(&mut self.world, max_quanta)
                        .map_err(|err| map_sys_error("world run_quanta", err))?;
                    return format_world_run_report(&rep);
                }
            }
        }
        if max_quanta > 0 {
            self.ttd = None;
        }
        let rep = self
            .world
            .run_quanta(max_quanta)
            .map_err(|err| map_sys_error("world run_quanta", err))?;
        format_world_run_report(&rep)
    }

    /// Step backward by `count` quanta in the world's deterministic TTD timeline.
    pub(crate) fn reverse_quantum_json(&mut self, count: u64) -> Result<String, FfiError> {
        self.check_exec_jit_policy()?;
        if !self.world.ttd_supported() {
            return Err(FfiError::invalid_arg(
                "world does not support deterministic TTD",
            ));
        }
        let Some(ref mut ttd) = self.ttd else {
            return Err(FfiError::invalid_arg(
                "no recorded world quanta to reverse; call gndli_world_run_quanta first",
            ));
        };
        let rep = ttd
            .reverse_quantum(&mut self.world, count)
            .map_err(|err| map_sys_error("world reverse_quantum", err))?;
        let cur_q = ttd.current_quantum();
        let max_q = ttd.max_quantum();
        self.serial_tx.clear();
        format_world_reverse_report(&rep, cur_q, max_q)
    }

    /// Step the entire world by `quanta` quanta (even when stopped, preserving `stopped`).
    pub(crate) fn step_world(&mut self, quanta: u64) -> Result<String, FfiError> {
        self.check_exec_jit_policy()?;
        self.ttd = None;
        let rep = self
            .world
            .step_world(quanta)
            .map_err(|err| map_sys_error("world step_world", err))?;
        format_world_run_report(&rep)
    }

    /// Step a single named machine in isolation for `quanta` quanta.
    pub(crate) fn step_machine(&mut self, machine: &str, quanta: u64) -> Result<String, FfiError> {
        self.check_exec_jit_policy()?;
        self.ttd = None;
        let rep = self
            .world
            .step_machine_isolated(machine, quanta)
            .map_err(|err| map_sys_error("world step_machine", err))?;
        format_run_report(&rep)
    }

    /// Step a single chip on `machine` in isolation for up to `insns` instructions.
    pub(crate) fn step_chip(
        &mut self,
        machine: &str,
        chip_id: u32,
        insns: u64,
    ) -> Result<String, FfiError> {
        self.check_exec_jit_policy()?;
        self.ttd = None;
        let cid = to_chip_id(chip_id)?;
        let exit = self
            .world
            .step_chip_isolated(machine, cid, insns)
            .map_err(|err| map_sys_error("world step_chip", err))?;
        let chip = self
            .world
            .machine(machine)
            .and_then(|m| m.chip(cid))
            .ok_or_else(|| {
                FfiError::not_found(format!("unknown chip_id {chip_id} on machine `{machine}`"))
            })?;
        format_step_exit(
            &exit,
            chip.emu().pc().offset,
            chip.emu().icount(),
            chip.cycles(),
        )
    }

    /// Pause a named machine.
    pub(crate) fn pause_machine(&mut self, machine: &str) -> Result<(), FfiError> {
        self.ttd = None;
        self.world
            .pause_machine(machine)
            .map_err(|err| map_sys_error("world pause_machine", err))
    }

    /// Resume a named machine.
    pub(crate) fn resume_machine(&mut self, machine: &str) -> Result<(), FfiError> {
        self.ttd = None;
        self.world
            .resume_machine(machine)
            .map_err(|err| map_sys_error("world resume_machine", err))
    }

    /// Pause a named cluster on `machine`.
    pub(crate) fn pause_cluster(&mut self, machine: &str, cluster: &str) -> Result<(), FfiError> {
        self.ttd = None;
        self.world
            .pause_cluster(machine, cluster)
            .map_err(|err| map_sys_error("world pause_cluster", err))
    }

    /// Resume a named cluster on `machine`.
    pub(crate) fn resume_cluster(&mut self, machine: &str, cluster: &str) -> Result<(), FfiError> {
        self.ttd = None;
        self.world
            .resume_cluster(machine, cluster)
            .map_err(|err| map_sys_error("world resume_cluster", err))
    }

    /// Pause a single chip on `machine`.
    pub(crate) fn pause_chip(&mut self, machine: &str, chip_id: u32) -> Result<(), FfiError> {
        self.ttd = None;
        let cid = to_chip_id(chip_id)?;
        self.world
            .pause_chip(machine, cid)
            .map_err(|err| map_sys_error("world pause_chip", err))
    }

    /// Resume a single chip on `machine`.
    pub(crate) fn resume_chip(&mut self, machine: &str, chip_id: u32) -> Result<(), FfiError> {
        self.ttd = None;
        let cid = to_chip_id(chip_id)?;
        self.world
            .resume_chip(machine, cid)
            .map_err(|err| map_sys_error("world resume_chip", err))
    }

    /// Update the [`NetLinkProfile`] attached to `(switch_name, port)` from JSON.
    pub(crate) fn set_link_profile_json(
        &mut self,
        switch_name: &str,
        port: u32,
        profile_json: &str,
    ) -> Result<(), FfiError> {
        self.ttd = None;
        let profile: NetLinkProfile = serde_json::from_str(profile_json)
            .map_err(|err| FfiError::parse_error(format!("invalid link profile JSON: {err}")))?;
        self.world
            .set_link_profile(switch_name, NetPortId(port), profile)
            .map_err(|err| map_sys_error("world set_link_profile", err))
    }

    /// Push `data` into the UART RX queue of `(machine, chip_id)` and return bytes accepted.
    pub(crate) fn serial_write(
        &mut self,
        machine: &str,
        chip_id: u32,
        data: &[u8],
    ) -> Result<usize, FfiError> {
        self.ttd = None;
        let cid = to_chip_id(chip_id)?;
        self.world
            .push_uart_rx(machine, cid, data)
            .map_err(|err| map_sys_error("world serial_write", err))
    }

    /// Pull any newly emitted UART TX bytes into the bounded `4 MiB` per-endpoint queue.
    fn refresh_serial_tx(
        &mut self,
        machine: &str,
        chip_id: u32,
    ) -> Result<SerialEndpoint, FfiError> {
        let cid = to_chip_id(chip_id)?;
        let drained = self
            .world
            .drain_uart_tx(machine, cid)
            .map_err(|err| map_sys_error("world serial_drain", err))?;
        let key = SerialEndpoint {
            machine: machine.to_owned(),
            chip_id: cid.0,
        };
        if !drained.is_empty() {
            let queue = self.serial_tx.entry(key.clone()).or_default();
            if drained.len() >= MAX_SERIAL_BUFFER_BYTES {
                queue.clear();
                let start = drained.len() - MAX_SERIAL_BUFFER_BYTES;
                queue.extend(&drained[start..]);
            } else {
                let needed = queue
                    .len()
                    .saturating_add(drained.len())
                    .saturating_sub(MAX_SERIAL_BUFFER_BYTES);
                if needed > 0 {
                    let evicted = queue.drain(..needed);
                    drop(evicted);
                }
                queue.extend(drained);
            }
        }
        Ok(key)
    }

    /// Refresh and return the number of buffered UART TX bytes without consuming them.
    pub(crate) fn serial_probe(&mut self, machine: &str, chip_id: u32) -> Result<usize, FfiError> {
        let key = self.refresh_serial_tx(machine, chip_id)?;
        Ok(self.serial_tx.get(&key).map_or(0, VecDeque::len))
    }

    /// Refresh and pop up to `max_bytes` buffered UART TX bytes without losing the remainder.
    pub(crate) fn serial_drain(
        &mut self,
        machine: &str,
        chip_id: u32,
        max_bytes: usize,
    ) -> Result<Vec<u8>, FfiError> {
        let key = self.refresh_serial_tx(machine, chip_id)?;
        if max_bytes == 0 {
            return Ok(Vec::new());
        }
        let Some(queue) = self.serial_tx.get_mut(&key) else {
            return Ok(Vec::new());
        };
        let take = queue.len().min(max_bytes);
        let out: Vec<u8> = queue.drain(..take).collect();
        if queue.is_empty() {
            let removed = self.serial_tx.remove(&key);
            drop(removed);
        }
        Ok(out)
    }

    /// Capture an atomic full-world snapshot.
    pub(crate) fn snapshot(&mut self) -> Result<TaggedWorldSnapshot, FfiError> {
        let snap = self
            .world
            .snapshot()
            .map_err(|err| map_sys_error("world snapshot", err))?;
        Ok(TaggedWorldSnapshot { snap })
    }

    /// Restore the entire world from `tagged` (clearing buffered UART TX output).
    pub(crate) fn restore(&mut self, tagged: &TaggedWorldSnapshot) -> Result<(), FfiError> {
        self.world
            .restore(&tagged.snap)
            .map_err(|err| map_sys_error("world restore", err))?;
        self.ttd = None;
        self.serial_tx.clear();
        Ok(())
    }

    /// Capture a snapshot of `machine` bound to this world instance.
    pub(crate) fn snapshot_machine(
        &mut self,
        machine: &str,
    ) -> Result<TaggedWorldMachineSnapshot, FfiError> {
        let snap = self
            .world
            .snapshot_machine(machine)
            .map_err(|err| map_sys_error("world snapshot_machine", err))?;
        Ok(TaggedWorldMachineSnapshot {
            world_id: self.world_id,
            machine: machine.to_owned(),
            snap,
        })
    }

    /// Restore `machine` from `tagged`, rejecting cross-world or cross-machine restores.
    pub(crate) fn restore_machine(
        &mut self,
        machine: &str,
        tagged: &TaggedWorldMachineSnapshot,
    ) -> Result<(), FfiError> {
        if tagged.world_id != self.world_id {
            return Err(FfiError::invalid_arg(format!(
                "machine snapshot belongs to world {}, cannot restore into world {}",
                tagged.world_id, self.world_id
            )));
        }
        if tagged.machine != machine {
            return Err(FfiError::invalid_arg(format!(
                "machine snapshot belongs to `{}`, cannot restore into `{machine}`",
                tagged.machine
            )));
        }
        self.world
            .restore_machine(machine, &tagged.snap)
            .map_err(|err| map_sys_error("world restore_machine", err))?;
        self.ttd = None;
        self.serial_tx.retain(|ep, _q| ep.machine != machine);
        Ok(())
    }

    /// Capture a snapshot of `cluster` on `machine` bound to this world instance.
    pub(crate) fn snapshot_cluster(
        &mut self,
        machine: &str,
        cluster: &str,
    ) -> Result<TaggedWorldClusterSnapshot, FfiError> {
        let snap = self
            .world
            .snapshot_cluster(machine, cluster)
            .map_err(|err| map_sys_error("world snapshot_cluster", err))?;
        Ok(TaggedWorldClusterSnapshot {
            world_id: self.world_id,
            machine: machine.to_owned(),
            cluster: cluster.to_owned(),
            snap,
        })
    }

    /// Restore `cluster` on `machine` from `tagged`, rejecting cross-world or mismatched targets.
    pub(crate) fn restore_cluster(
        &mut self,
        machine: &str,
        cluster: &str,
        tagged: &TaggedWorldClusterSnapshot,
    ) -> Result<(), FfiError> {
        if tagged.world_id != self.world_id {
            return Err(FfiError::invalid_arg(format!(
                "cluster snapshot belongs to world {}, cannot restore into world {}",
                tagged.world_id, self.world_id
            )));
        }
        if tagged.machine != machine || tagged.cluster != cluster {
            return Err(FfiError::invalid_arg(format!(
                "cluster snapshot belongs to `{}`/`{}`, cannot restore into `{machine}`/`{cluster}`",
                tagged.machine, tagged.cluster
            )));
        }
        self.world
            .restore_cluster(machine, &tagged.snap)
            .map_err(|err| map_sys_error("world restore_cluster", err))?;
        self.ttd = None;
        let ids: BTreeSet<u16> = tagged.snap.chip_ids().into_iter().map(|c| c.0).collect();
        self.serial_tx
            .retain(|ep, _q| ep.machine != machine || !ids.contains(&ep.chip_id));
        Ok(())
    }

    /// Capture a snapshot of `chip_id` on `machine` bound to this world instance.
    pub(crate) fn snapshot_chip(
        &mut self,
        machine: &str,
        chip_id: u32,
    ) -> Result<TaggedWorldChipSnapshot, FfiError> {
        let cid = to_chip_id(chip_id)?;
        let snap = self
            .world
            .snapshot_chip(machine, cid)
            .map_err(|err| map_sys_error("world snapshot_chip", err))?;
        Ok(TaggedWorldChipSnapshot {
            world_id: self.world_id,
            machine: machine.to_owned(),
            chip: cid,
            snap,
        })
    }

    /// Restore `chip_id` on `machine` from `tagged`, rejecting cross-world or mismatched targets.
    pub(crate) fn restore_chip(
        &mut self,
        machine: &str,
        chip_id: u32,
        tagged: &TaggedWorldChipSnapshot,
    ) -> Result<(), FfiError> {
        let cid = to_chip_id(chip_id)?;
        if tagged.world_id != self.world_id {
            return Err(FfiError::invalid_arg(format!(
                "chip snapshot belongs to world {}, cannot restore into world {}",
                tagged.world_id, self.world_id
            )));
        }
        if tagged.machine != machine || tagged.chip != cid {
            return Err(FfiError::invalid_arg(format!(
                "chip snapshot belongs to `{}`/{}, cannot restore into `{machine}`/{}",
                tagged.machine, tagged.chip.0, cid.0
            )));
        }
        self.world
            .restore_chip(machine, cid, &tagged.snap)
            .map_err(|err| map_sys_error("world restore_chip", err))?;
        self.ttd = None;
        let removed = self.serial_tx.remove(&SerialEndpoint {
            machine: machine.to_owned(),
            chip_id: cid.0,
        });
        drop(removed);
        Ok(())
    }
}
