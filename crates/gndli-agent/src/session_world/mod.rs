// SPDX-License-Identifier: MIT OR Apache-2.0
//! Session-managed [`WorldRuntime`] lifecycle, ISA resolution, and bounded 5-granularity
//! snapshot bookmark storage.

#![forbid(unsafe_code)]

mod dto;
mod load;

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gndli_system::{
    ChipId, ChipSnapshot, ClusterSnapshot, MachineSnapshot, NetLinkProfile, NetPortId,
    WorldRuntime, WorldSnapshot, WorldSpec, WorldStatus,
};
// HYGIENE: compat wrapper removed in w13-mcp-typed
use serde_json::Value;

pub use dto::{
    ChipBookmarkDto, ClusterBookmarkDto, MachineBookmarkDto, WorldBookmarksListDto, WorldRunDto,
    WorldRunNodeDto, WorldSerialReadDto, WorldSnapshotDto, WorldStepChipDto, WorldStepMachineDto,
    WorldStepReportDto,
};
#[cfg(not(target_arch = "wasm32"))]
pub use load::write_world_file_atomic;
pub use load::{
    WorldIsaCache, load_world_from_spec_str, load_world_from_spec_with_cache,
    read_world_chip_frame, read_world_frame, resolve_chip_id,
};

use crate::codec::{encode_base64, encode_hex};
use crate::error::AgentError;
use crate::sandbox::SandboxMode;
#[cfg(not(target_arch = "wasm32"))]
use crate::session::read_regular_file_bounded_checked;
use crate::session::{ProjectSession, SessionInner};
use load::check_world_spec_sandbox;

/// Maximum number of named snapshot bookmarks retained per granularity in a session.
pub const MAX_WORLD_BOOKMARKS_PER_KIND: usize = 256;

/// Maximum declarative `WorldSpec` file size accepted (`16 MiB`).
pub const MAX_WORLD_SPEC_BYTES: usize = 16 * 1024 * 1024;

/// Maximum serialized `WorldSnapshot` file size accepted (`512 MiB`).
pub const MAX_WORLD_SNAPSHOT_BYTES: usize = 512 * 1024 * 1024;

/// Maximum single serial write payload size (`1 MiB`).
pub const MAX_WORLD_SERIAL_WRITE_BYTES: usize = 1024 * 1024;

/// Stored machine-level snapshot bookmark.
pub struct StoredMachineSnapshot {
    /// Owning machine name.
    pub machine: String,
    /// Captured snapshot.
    pub snap: MachineSnapshot,
}

/// Stored cluster-level snapshot bookmark.
pub struct StoredClusterSnapshot {
    /// Owning machine name.
    pub machine: String,
    /// Captured cluster name.
    pub cluster: String,
    /// Captured snapshot.
    pub snap: ClusterSnapshot,
}

/// Stored chip-level snapshot bookmark.
pub struct StoredChipSnapshot {
    /// Owning machine name.
    pub machine: String,
    /// Captured chip identifier.
    pub chip: ChipId,
    /// Captured snapshot.
    pub snap: ChipSnapshot,
}

/// Bounded named snapshot bookmark maps covering world, machine, cluster, and chip scopes.
#[derive(Default)]
pub struct WorldBookmarkStore {
    /// Full-world snapshot bookmarks.
    pub world: BTreeMap<String, WorldSnapshot>,
    /// Per-machine snapshot bookmarks.
    pub machine: BTreeMap<String, StoredMachineSnapshot>,
    /// Per-cluster snapshot bookmarks.
    pub cluster: BTreeMap<String, StoredClusterSnapshot>,
    /// Per-chip snapshot bookmarks.
    pub chip: BTreeMap<String, StoredChipSnapshot>,
}

impl WorldBookmarkStore {
    /// Remove all stored bookmarks across every granularity.
    pub fn clear(&mut self) {
        self.world.clear();
        self.machine.clear();
        self.cluster.clear();
        self.chip.clear();
    }

    fn check_cap<V>(map: &BTreeMap<String, V>, name: &str, kind: &str) -> Result<(), AgentError> {
        if !map.contains_key(name) && map.len() >= MAX_WORLD_BOOKMARKS_PER_KIND {
            return Err(AgentError::InvalidArgument(format!(
                "{kind} snapshot bookmark limit ({MAX_WORLD_BOOKMARKS_PER_KIND}) reached"
            )));
        }
        Ok(())
    }

    /// Insert or replace a full-world snapshot bookmark.
    pub fn insert_world(&mut self, name: String, snap: WorldSnapshot) -> Result<(), AgentError> {
        Self::check_cap(&self.world, &name, "world")?;
        let _prev = self.world.insert(name, snap);
        Ok(())
    }

    /// Insert or replace a machine snapshot bookmark.
    pub fn insert_machine(
        &mut self,
        name: String,
        machine: String,
        snap: MachineSnapshot,
    ) -> Result<(), AgentError> {
        Self::check_cap(&self.machine, &name, "machine")?;
        let _prev = self
            .machine
            .insert(name, StoredMachineSnapshot { machine, snap });
        Ok(())
    }

    /// Insert or replace a cluster snapshot bookmark.
    pub fn insert_cluster(
        &mut self,
        name: String,
        machine: String,
        cluster: String,
        snap: ClusterSnapshot,
    ) -> Result<(), AgentError> {
        Self::check_cap(&self.cluster, &name, "cluster")?;
        let _prev = self.cluster.insert(
            name,
            StoredClusterSnapshot {
                machine,
                cluster,
                snap,
            },
        );
        Ok(())
    }

    /// Insert or replace a chip snapshot bookmark.
    pub fn insert_chip(
        &mut self,
        name: String,
        machine: String,
        chip: ChipId,
        snap: ChipSnapshot,
    ) -> Result<(), AgentError> {
        Self::check_cap(&self.chip, &name, "chip")?;
        let _prev = self.chip.insert(
            name,
            StoredChipSnapshot {
                machine,
                chip,
                snap,
            },
        );
        Ok(())
    }

    /// Render a deterministic typed listing of all stored bookmarks.
    #[must_use]
    pub fn list_dto(&self) -> WorldBookmarksListDto {
        let world: Vec<String> = self.world.keys().cloned().collect();
        let machine: Vec<MachineBookmarkDto> = self
            .machine
            .iter()
            .map(|(name, item)| MachineBookmarkDto {
                name: name.clone(),
                machine: item.machine.clone(),
            })
            .collect();
        let cluster: Vec<ClusterBookmarkDto> = self
            .cluster
            .iter()
            .map(|(name, item)| ClusterBookmarkDto {
                name: name.clone(),
                machine: item.machine.clone(),
                cluster: item.cluster.clone(),
            })
            .collect();
        let chip: Vec<ChipBookmarkDto> = self
            .chip
            .iter()
            .map(|(name, item)| ChipBookmarkDto {
                name: name.clone(),
                machine: item.machine.clone(),
                chip: item.chip.0,
            })
            .collect();
        WorldBookmarksListDto {
            world,
            machine,
            cluster,
            chip,
        }
    }

    /// Render a deterministic JSON listing of all stored bookmarks.
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    #[must_use]
    pub fn list_json(&self) -> Value {
        serde_json::to_value(self.list_dto()).unwrap_or(Value::Null)
    }
}

/// Optional active [`WorldRuntime`] plus its named snapshot bookmarks stored inside a session.
#[derive(Default)]
pub(crate) struct WorldSessionState {
    pub(crate) runtime: Option<WorldRuntime>,
    pub(crate) bookmarks: WorldBookmarkStore,
}

fn require_world(inner: &SessionInner) -> Result<&WorldRuntime, AgentError> {
    inner.world.runtime.as_ref().ok_or_else(|| {
        AgentError::InvalidArgument(
            "no active world loaded; call world.load_spec first".to_string(),
        )
    })
}

fn require_world_mut(inner: &mut SessionInner) -> Result<&mut WorldRuntime, AgentError> {
    inner.world.runtime.as_mut().ok_or_else(|| {
        AgentError::InvalidArgument(
            "no active world loaded; call world.load_spec first".to_string(),
        )
    })
}

fn resolve_world_chip(
    world: &WorldRuntime,
    machine: &str,
    chip: &str,
) -> Result<ChipId, AgentError> {
    let m = world.machine(machine).ok_or_else(|| AgentError::NotFound {
        kind: "machine",
        id: machine.to_string(),
    })?;
    resolve_chip_id(m, chip)
}

fn validate_bookmark_name(name: &str) -> Result<(), AgentError> {
    if name.trim().is_empty() || name.len() > 128 {
        return Err(AgentError::InvalidArgument(
            "snapshot bookmark name must be 1..=128 characters".to_string(),
        ));
    }
    Ok(())
}

impl ProjectSession {
    /// Load a declarative JSON or TOML `WorldSpec` into this session, replacing any active world
    /// and clearing prior world snapshot bookmarks.
    pub fn world_load_spec(
        &self,
        spec_text: &str,
        sleigh_dir_override: Option<PathBuf>,
        cache_dir_override: Option<PathBuf>,
    ) -> Result<WorldStatus, AgentError> {
        self.world_load_spec_in_sandbox(
            spec_text,
            sleigh_dir_override,
            cache_dir_override,
            SandboxMode::Standard,
        )
    }

    pub(crate) fn world_load_spec_in_sandbox(
        &self,
        spec_text: &str,
        sleigh_dir_override: Option<PathBuf>,
        cache_dir_override: Option<PathBuf>,
        caller_sandbox: SandboxMode,
    ) -> Result<WorldStatus, AgentError> {
        let mut inner = self.lock()?;
        let sleigh_dir = sleigh_dir_override.or_else(|| inner.sleigh_dir.clone());
        let cache_dir = cache_dir_override.or_else(|| inner.cache_dir.clone());
        let sandbox = crate::sandbox::strict_meet_sandbox(caller_sandbox, inner.sandbox_mode);
        if spec_text.len() > MAX_WORLD_SPEC_BYTES {
            return Err(AgentError::InvalidArgument(format!(
                "world spec exceeds maximum size of {MAX_WORLD_SPEC_BYTES} bytes"
            )));
        }
        let parsed_spec = WorldSpec::from_str_auto(spec_text)?;
        check_world_spec_sandbox(&parsed_spec, sandbox)?;
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(ref sd) = sleigh_dir
                && fs::symlink_metadata(sd).is_ok()
            {
                sandbox.check_regular_dir(sd)?;
            }
            if let Some(ref cd) = cache_dir
                && fs::symlink_metadata(cd).is_ok()
            {
                sandbox.check_regular_dir(cd)?;
            }
        }
        let mut cache = WorldIsaCache::with_sandbox(sleigh_dir, cache_dir, sandbox);
        for (k, v) in &inner.isa_cache {
            cache.insert_isa(k.clone(), Arc::clone(v));
        }
        if let Some(ref active_isa) = inner.isa {
            cache.insert_isa(
                active_isa.info().language_id.clone(),
                Arc::clone(active_isa),
            );
        }
        let world = load_world_from_spec_with_cache(spec_text, &mut cache)?;
        let status = world.status();
        inner.world.runtime = Some(world);
        inner.world.bookmarks.clear();
        Ok(status)
    }

    /// Return the current [`WorldStatus`] of the active session world.
    pub fn world_status(&self) -> Result<WorldStatus, AgentError> {
        let inner = self.lock()?;
        Ok(require_world(&inner)?.status())
    }

    /// Start (un-stop) the active world and return its updated status.
    pub fn world_start(&self) -> Result<WorldStatus, AgentError> {
        let mut inner = self.lock()?;
        let w = require_world_mut(&mut inner)?;
        w.start_world();
        Ok(w.status())
    }

    /// Stop-the-world on the active world and return its updated status.
    pub fn world_stop(&self) -> Result<WorldStatus, AgentError> {
        let mut inner = self.lock()?;
        let w = require_world_mut(&mut inner)?;
        w.stop_world();
        Ok(w.status())
    }

    /// Reset the active world and return its updated status.
    pub fn world_reset(&self) -> Result<WorldStatus, AgentError> {
        let mut inner = self.lock()?;
        let w = require_world_mut(&mut inner)?;
        w.reset()?;
        Ok(w.status())
    }

    /// Destroy the active world and release its snapshot bookmarks.
    pub fn world_destroy(&self) -> Result<bool, AgentError> {
        let mut inner = self.lock()?;
        let existed = inner.world.runtime.take().is_some();
        inner.world.bookmarks.clear();
        Ok(existed)
    }

    /// Run the active world for `quanta` scheduling quanta, returning a typed DTO.
    pub fn world_run_quanta_dto(&self, quanta: u64) -> Result<WorldStepReportDto, AgentError> {
        let mut inner = self.lock()?;
        let w = require_world_mut(&mut inner)?;
        let report = w.run_quanta(quanta)?;
        Ok(WorldStepReportDto {
            report,
            status: w.status(),
        })
    }

    /// Run the active world for `quanta` scheduling quanta.
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn world_run_quanta(&self, quanta: u64) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(self.world_run_quanta_dto(quanta)?)?)
    }

    /// Step the active world by `quanta` quanta, returning a typed DTO.
    pub fn world_step_world_dto(&self, quanta: u64) -> Result<WorldStepReportDto, AgentError> {
        let mut inner = self.lock()?;
        let w = require_world_mut(&mut inner)?;
        let report = w.step_world(quanta)?;
        Ok(WorldStepReportDto {
            report,
            status: w.status(),
        })
    }

    /// Step the active world by `quanta` quanta (even while stopped, preserving stopped state).
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn world_step_world(&self, quanta: u64) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(self.world_step_world_dto(quanta)?)?)
    }

    /// Step a single named machine in isolation by `quanta` quanta, returning a typed DTO.
    pub fn world_step_machine_dto(
        &self,
        machine: &str,
        quanta: u64,
    ) -> Result<WorldStepMachineDto, AgentError> {
        let mut inner = self.lock()?;
        let w = require_world_mut(&mut inner)?;
        let report = w.step_machine_isolated(machine, quanta)?;
        Ok(WorldStepMachineDto {
            report,
            status: w.status(),
        })
    }

    /// Step a single named machine in isolation by `quanta` quanta.
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn world_step_machine(&self, machine: &str, quanta: u64) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(
            self.world_step_machine_dto(machine, quanta)?,
        )?)
    }

    /// Step a single chip in isolation by `insns` instructions, returning a typed DTO.
    pub fn world_step_chip_dto(
        &self,
        machine: &str,
        chip: &str,
        insns: u64,
    ) -> Result<WorldStepChipDto, AgentError> {
        let mut inner = self.lock()?;
        let w = require_world_mut(&mut inner)?;
        let cid = resolve_world_chip(w, machine, chip)?;
        let exit = w.step_chip_isolated(machine, cid, insns)?;
        Ok(WorldStepChipDto {
            exit,
            status: w.status(),
        })
    }

    /// Step a single chip in isolation by `insns` instructions.
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn world_step_chip(
        &self,
        machine: &str,
        chip: &str,
        insns: u64,
    ) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(
            self.world_step_chip_dto(machine, chip, insns)?,
        )?)
    }

    /// Pause or resume a single chip inside `machine`.
    pub fn world_set_chip_paused(
        &self,
        machine: &str,
        chip: &str,
        paused: bool,
    ) -> Result<WorldStatus, AgentError> {
        let mut inner = self.lock()?;
        let w = require_world_mut(&mut inner)?;
        let cid = resolve_world_chip(w, machine, chip)?;
        if paused {
            w.pause_chip(machine, cid)?;
        } else {
            w.resume_chip(machine, cid)?;
        }
        Ok(w.status())
    }

    /// Pause or resume an entire machine.
    pub fn world_set_machine_paused(
        &self,
        machine: &str,
        paused: bool,
    ) -> Result<WorldStatus, AgentError> {
        let mut inner = self.lock()?;
        let w = require_world_mut(&mut inner)?;
        if paused {
            w.pause_machine(machine)?;
        } else {
            w.resume_machine(machine)?;
        }
        Ok(w.status())
    }

    /// Pause or resume a named cluster inside `machine`.
    pub fn world_set_cluster_paused(
        &self,
        machine: &str,
        cluster: &str,
        paused: bool,
    ) -> Result<WorldStatus, AgentError> {
        let mut inner = self.lock()?;
        let w = require_world_mut(&mut inner)?;
        if paused {
            w.pause_cluster(machine, cluster)?;
        } else {
            w.resume_cluster(machine, cluster)?;
        }
        Ok(w.status())
    }

    /// Update the [`NetLinkProfile`] for `(switch, port)`.
    pub fn world_set_link_profile(
        &self,
        switch: &str,
        port: u32,
        profile: NetLinkProfile,
    ) -> Result<WorldStatus, AgentError> {
        let mut inner = self.lock()?;
        let w = require_world_mut(&mut inner)?;
        w.set_link_profile(switch, NetPortId(port), profile)?;
        Ok(w.status())
    }

    /// Read the current [`NetLinkProfile`] for `(switch, port)`, if configured.
    pub fn world_link_profile(
        &self,
        switch: &str,
        port: u32,
    ) -> Result<Option<NetLinkProfile>, AgentError> {
        let inner = self.lock()?;
        Ok(require_world(&inner)?.link_profile(switch, NetPortId(port)))
    }

    /// Capture a full-world snapshot, returning a strongly-typed [`WorldSnapshotDto`].
    pub fn world_snapshot_dto(
        &self,
        name: Option<&str>,
        path: Option<&Path>,
    ) -> Result<WorldSnapshotDto, AgentError> {
        self.world_snapshot_in_sandbox_dto(name, path, SandboxMode::Standard)
    }

    /// Capture a full-world snapshot, storing it under optional `name` and/or writing it to `path`.
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn world_snapshot(
        &self,
        name: Option<&str>,
        path: Option<&Path>,
    ) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(self.world_snapshot_dto(name, path)?)?)
    }

    pub(crate) fn world_snapshot_in_sandbox_dto(
        &self,
        name: Option<&str>,
        path: Option<&Path>,
        caller_sandbox: SandboxMode,
    ) -> Result<WorldSnapshotDto, AgentError> {
        if name.is_none() && path.is_none() {
            return Err(AgentError::InvalidArgument(
                "world.snapshot requires `name` and/or `path`".to_string(),
            ));
        }
        if let Some(n) = name {
            validate_bookmark_name(n)?;
        }
        let mut inner = self.lock()?;
        let sandbox = crate::sandbox::strict_meet_sandbox(caller_sandbox, inner.sandbox_mode);
        if let Some(n) = name {
            WorldBookmarkStore::check_cap(&inner.world.bookmarks.world, n, "world")?;
        }
        let (snap, digest_hex) = {
            let w = require_world_mut(&mut inner)?;
            let digest_hex = encode_hex(&w.state_digest());
            let snap = w.snapshot()?;
            (snap, digest_hex)
        };
        let bytes_written: Option<usize> = if let Some(dest) = path {
            #[cfg(target_arch = "wasm32")]
            {
                let _unused = (dest, sandbox);
                return Err(AgentError::Unsupported(
                    "writing world snapshots to disk is unsupported on wasm32".to_string(),
                ));
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                sandbox.check_host_write("world.snapshot")?;
                let encoded = snap.to_bytes()?;
                write_world_file_atomic(dest, &encoded, sandbox)?;
                Some(encoded.len())
            }
        } else {
            None
        };
        if let Some(n) = name {
            inner.world.bookmarks.insert_world(n.to_string(), snap)?;
        }
        Ok(WorldSnapshotDto {
            kind: "world".to_string(),
            name: name.map(str::to_owned),
            path: path.map(|p| p.display().to_string()),
            bytes: bytes_written,
            digest_hex,
        })
    }

    /// Restore the active world from a named bookmark or an on-disk snapshot file.
    pub fn world_restore(
        &self,
        name: Option<&str>,
        path: Option<&Path>,
    ) -> Result<WorldStatus, AgentError> {
        self.world_restore_in_sandbox(name, path, SandboxMode::Standard)
    }

    pub(crate) fn world_restore_in_sandbox(
        &self,
        name: Option<&str>,
        path: Option<&Path>,
        caller_sandbox: SandboxMode,
    ) -> Result<WorldStatus, AgentError> {
        let mut inner = self.lock()?;
        let sandbox = crate::sandbox::strict_meet_sandbox(caller_sandbox, inner.sandbox_mode);
        if let Some(src) = path {
            #[cfg(target_arch = "wasm32")]
            {
                let _unused = (src, sandbox);
                return Err(AgentError::Unsupported(
                    "reading world snapshots from disk is unsupported on wasm32".to_string(),
                ));
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                let raw =
                    read_regular_file_bounded_checked(src, MAX_WORLD_SNAPSHOT_BYTES, sandbox)?;
                let snap = WorldSnapshot::from_bytes(&raw)?;
                let w = require_world_mut(&mut inner)?;
                w.restore(&snap)?;
                return Ok(w.status());
            }
        }
        let bookmark = name.ok_or_else(|| {
            AgentError::InvalidArgument("world.restore requires `name` or `path`".to_string())
        })?;
        let snap = inner
            .world
            .bookmarks
            .world
            .get(bookmark)
            .cloned()
            .ok_or_else(|| AgentError::NotFound {
                kind: "world_snapshot",
                id: bookmark.to_string(),
            })?;
        let w = require_world_mut(&mut inner)?;
        w.restore(&snap)?;
        Ok(w.status())
    }

    /// Capture a named per-machine snapshot bookmark.
    pub fn world_snapshot_machine(&self, machine: &str, name: &str) -> Result<(), AgentError> {
        validate_bookmark_name(name)?;
        let mut inner = self.lock()?;
        let snap = require_world_mut(&mut inner)?.snapshot_machine(machine)?;
        inner
            .world
            .bookmarks
            .insert_machine(name.to_string(), machine.to_string(), snap)
    }

    /// Restore a named per-machine snapshot bookmark.
    pub fn world_restore_machine(
        &self,
        machine: &str,
        name: &str,
    ) -> Result<WorldStatus, AgentError> {
        let mut inner = self.lock()?;
        let stored =
            inner
                .world
                .bookmarks
                .machine
                .get(name)
                .ok_or_else(|| AgentError::NotFound {
                    kind: "machine_snapshot",
                    id: name.to_string(),
                })?;
        if stored.machine != machine {
            return Err(AgentError::InvalidArgument(format!(
                "machine snapshot `{name}` belongs to `{}`, not `{machine}`",
                stored.machine
            )));
        }
        let snap = stored.snap.clone();
        let w = require_world_mut(&mut inner)?;
        w.restore_machine(machine, &snap)?;
        Ok(w.status())
    }

    /// Capture a named per-cluster snapshot bookmark.
    pub fn world_snapshot_cluster(
        &self,
        machine: &str,
        cluster: &str,
        name: &str,
    ) -> Result<(), AgentError> {
        validate_bookmark_name(name)?;
        let mut inner = self.lock()?;
        let snap = require_world_mut(&mut inner)?.snapshot_cluster(machine, cluster)?;
        inner.world.bookmarks.insert_cluster(
            name.to_string(),
            machine.to_string(),
            cluster.to_string(),
            snap,
        )
    }

    /// Restore a named per-cluster snapshot bookmark.
    pub fn world_restore_cluster(
        &self,
        machine: &str,
        cluster: Option<&str>,
        name: &str,
    ) -> Result<WorldStatus, AgentError> {
        let mut inner = self.lock()?;
        let stored =
            inner
                .world
                .bookmarks
                .cluster
                .get(name)
                .ok_or_else(|| AgentError::NotFound {
                    kind: "cluster_snapshot",
                    id: name.to_string(),
                })?;
        if stored.machine != machine {
            return Err(AgentError::InvalidArgument(format!(
                "cluster snapshot `{name}` belongs to machine `{}`, not `{machine}`",
                stored.machine
            )));
        }
        if let Some(cl) = cluster
            && stored.cluster != cl
        {
            return Err(AgentError::InvalidArgument(format!(
                "cluster snapshot `{name}` belongs to cluster `{}`, not `{cl}`",
                stored.cluster
            )));
        }
        let snap = stored.snap.clone();
        let w = require_world_mut(&mut inner)?;
        w.restore_cluster(machine, &snap)?;
        Ok(w.status())
    }

    /// Capture a named per-chip snapshot bookmark.
    pub fn world_snapshot_chip(
        &self,
        machine: &str,
        chip: &str,
        name: &str,
    ) -> Result<u16, AgentError> {
        validate_bookmark_name(name)?;
        let mut inner = self.lock()?;
        let (cid, snap) = {
            let w = require_world_mut(&mut inner)?;
            let cid = resolve_world_chip(w, machine, chip)?;
            let snap = w.snapshot_chip(machine, cid)?;
            (cid, snap)
        };
        inner
            .world
            .bookmarks
            .insert_chip(name.to_string(), machine.to_string(), cid, snap)?;
        Ok(cid.0)
    }

    /// Restore a named per-chip snapshot bookmark.
    pub fn world_restore_chip(
        &self,
        machine: &str,
        chip: &str,
        name: &str,
    ) -> Result<WorldStatus, AgentError> {
        let mut inner = self.lock()?;
        let cid = {
            let w = require_world(&inner)?;
            resolve_world_chip(w, machine, chip)?
        };
        let stored = inner
            .world
            .bookmarks
            .chip
            .get(name)
            .ok_or_else(|| AgentError::NotFound {
                kind: "chip_snapshot",
                id: name.to_string(),
            })?;
        if stored.machine != machine || stored.chip != cid {
            return Err(AgentError::InvalidArgument(format!(
                "chip snapshot `{name}` belongs to `{}:{}` not `{machine}:{}`",
                stored.machine, stored.chip.0, cid.0
            )));
        }
        let snap = stored.snap.clone();
        let w = require_world_mut(&mut inner)?;
        w.restore_chip(machine, cid, &snap)?;
        Ok(w.status())
    }

    /// List all stored snapshot bookmarks across world/machine/cluster/chip scopes as a typed DTO.
    pub fn world_list_snapshots_dto(&self) -> Result<WorldBookmarksListDto, AgentError> {
        let inner = self.lock()?;
        Ok(inner.world.bookmarks.list_dto())
    }

    /// List all stored snapshot bookmarks across world/machine/cluster/chip scopes.
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn world_list_snapshots(&self) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(self.world_list_snapshots_dto()?)?)
    }

    /// Drain pending UART TX bytes from `(machine, chip)`, returning a strongly-typed DTO.
    pub fn world_serial_read_dto(
        &self,
        machine: &str,
        chip: &str,
        max_bytes: Option<usize>,
    ) -> Result<WorldSerialReadDto, AgentError> {
        if let Some(0) = max_bytes {
            return Err(AgentError::InvalidArgument(
                "world.serial_read `max_bytes` must be >= 1".to_string(),
            ));
        }
        let mut inner = self.lock()?;
        let w = require_world_mut(&mut inner)?;
        let cid = resolve_world_chip(w, machine, chip)?;
        let bytes = match max_bytes {
            Some(limit) => w.drain_uart_tx_bounded(machine, cid, limit)?,
            None => w.drain_uart_tx(machine, cid)?,
        };
        let remaining_len = w.pending_uart_tx_len(machine, cid)?;
        let total_len = bytes.len().saturating_add(remaining_len);
        let truncated = remaining_len > 0;
        let text = String::from_utf8_lossy(&bytes).into_owned();
        Ok(WorldSerialReadDto {
            machine: machine.to_string(),
            chip: cid.0,
            text,
            bytes_b64: encode_base64(&bytes),
            len: bytes.len(),
            truncated: truncated.then_some(true),
            total_len: truncated.then_some(total_len),
            remaining_len: truncated.then_some(remaining_len),
        })
    }

    /// Drain pending UART TX bytes from `(machine, chip)`.
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn world_serial_read(&self, machine: &str, chip: &str) -> Result<Value, AgentError> {
        self.world_serial_read_bounded(machine, chip, None)
    }

    /// Drain pending UART TX bytes from `(machine, chip)`, optionally capping the returned raw
    /// byte slice to `max_bytes` (must be `>= 1` when specified).
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    pub fn world_serial_read_bounded(
        &self,
        machine: &str,
        chip: &str,
        max_bytes: Option<usize>,
    ) -> Result<Value, AgentError> {
        Ok(serde_json::to_value(
            self.world_serial_read_dto(machine, chip, max_bytes)?,
        )?)
    }

    /// Push UART RX bytes into `(machine, chip)`.
    pub fn world_serial_write(
        &self,
        machine: &str,
        chip: &str,
        bytes: &[u8],
    ) -> Result<usize, AgentError> {
        if bytes.len() > MAX_WORLD_SERIAL_WRITE_BYTES {
            return Err(AgentError::InvalidArgument(format!(
                "serial payload exceeds maximum size of {MAX_WORLD_SERIAL_WRITE_BYTES} bytes"
            )));
        }
        let mut inner = self.lock()?;
        let w = require_world_mut(&mut inner)?;
        let cid = resolve_world_chip(w, machine, chip)?;
        let written = w.push_uart_rx(machine, cid, bytes)?;
        Ok(written)
    }
}
