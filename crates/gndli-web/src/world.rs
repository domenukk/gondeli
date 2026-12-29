//! In-browser deterministic [`WorldRuntime`] RPC handlers (`world_*`) for [`crate::Workbench`].
//!
//! Strictly `#![forbid(unsafe_code)]`, deterministic (sorted compact tables only), zero external
//! WebAssembly imports on `wasm32-unknown-unknown`, and bounded named bookmark storage to cap
//! browser RAM.

#![forbid(unsafe_code)]

use std::fmt;
use std::sync::Arc;

use gndli_core::{Address, ArchId};
use gndli_sleigh::{CompiledIsa, Decoder};
use gndli_system::{
    ChipId, ChipSnapshot, ClusterSnapshot, Machine, MachineSnapshot, NetPortId, SysError,
    VirtioGpu, VirtioMmio, WorldExit, WorldRuntime, WorldSnapshot, WorldSpec,
};

use crate::engine::{MAX_INPUT_BYTES, Workbench};
use crate::error::WebError;
use crate::format::{decode_hex, encode_hex, format_hex_u64};
use crate::rpc_types::opt_addr_u64;
use crate::sys_board::{MAX_SERIAL_WRITE_BYTES, encode_gdfb_bytes, resolve_binary_payload};
use crate::world_types::{
    ChipBookmarkSummary, ChipSelector, ClusterBookmarkSummary, MachineBookmarkSummary,
    WorldActiveStatusResponse, WorldBookmarkNameParams, WorldChipBookmarkParams, WorldChipParams,
    WorldClusterBookmarkParams, WorldClusterParams, WorldDestroyResponse, WorldFrameResponse,
    WorldFromSpecParams, WorldListSnapshotsResponse, WorldLoadChipImageParams,
    WorldLoadChipImageResponse, WorldMachineBookmarkParams, WorldMachineParams,
    WorldOnlyStatusResponse, WorldQuantaParams, WorldResetResponse, WorldRestoreChipResponse,
    WorldRestoreClusterResponse, WorldRestoreMachineResponse, WorldRestoreResponse,
    WorldRunResponse, WorldSerialDrainResponse, WorldSerialWriteParams, WorldSerialWriteResponse,
    WorldSetLinkProfileParams, WorldSnapshotChipResponse, WorldSnapshotClusterResponse,
    WorldSnapshotExportParams, WorldSnapshotExportResponse, WorldSnapshotImportParams,
    WorldSnapshotImportResponse, WorldSnapshotMachineResponse, WorldSnapshotResponse,
    WorldSpecField, WorldStatusResponse, WorldStepChipParams, WorldStepChipResponse,
    WorldStepMachineParams, WorldStepMachineResponse, WorldToggleResponse,
};

/// Hard cap on total named snapshot bookmarks held across all four scopes to bound browser RAM.
pub(crate) const MAX_WORLD_BOOKMARKS: usize = 64;

/// Maximum cached compiled ISAs retained for heterogeneous `WorldSpec` resolution.
const MAX_WORLD_ISA_POOL: usize = 16;

/// Maximum byte size accepted for an inline `WorldSpec` JSON/TOML payload (`8 MiB`).
const MAX_WORLD_SPEC_BYTES: usize = 8 * 1024 * 1024;

/// Maximum quanta executed in a single `world_run_quanta` or `world_step_*` call.
const MAX_WORLD_QUANTA: u64 = 10_000;

/// Maximum instructions executed in a single isolated `world_step_chip` call.
const MAX_WORLD_STEP_INSNS: u64 = 10_000_000;

/// Maximum bookmark name length in bytes.
const MAX_BOOKMARK_NAME_BYTES: usize = 128;

pub(crate) struct MachineBookmark {
    pub(crate) machine: String,
    pub(crate) snapshot: MachineSnapshot,
}

pub(crate) struct ClusterBookmark {
    pub(crate) machine: String,
    pub(crate) cluster: String,
    pub(crate) snapshot: ClusterSnapshot,
}

pub(crate) struct ChipBookmark {
    pub(crate) machine: String,
    pub(crate) chip: ChipId,
    pub(crate) snapshot: ChipSnapshot,
}

pub(crate) struct NamedEntry<T> {
    pub(crate) name: String,
    pub(crate) value: T,
}

fn sorted_contains<T>(entries: &[NamedEntry<T>], name: &str) -> bool {
    entries
        .binary_search_by(|e| e.name.as_str().cmp(name))
        .is_ok()
}

fn sorted_get<'a, T>(entries: &'a [NamedEntry<T>], name: &str) -> Option<&'a T> {
    match entries.binary_search_by(|e| e.name.as_str().cmp(name)) {
        Ok(idx) => Some(&entries[idx].value),
        Err(_miss) => None,
    }
}

fn sorted_insert<T>(entries: &mut Vec<NamedEntry<T>>, name: String, value: T) {
    match entries.binary_search_by(|e| e.name.as_str().cmp(name.as_str())) {
        Ok(idx) => entries[idx].value = value,
        Err(idx) => entries.insert(idx, NamedEntry { name, value }),
    }
}

/// Mutable in-browser world simulation state and bounded named bookmark tables.
///
/// Uses compact sorted `Vec`s (bounded to `MAX_WORLD_BOOKMARKS` / `MAX_WORLD_ISA_POOL`) to preserve
/// deterministic ordering without instantiating five separate `BTreeMap` trees in `gndli_web.wasm`.
#[derive(Default)]
pub(crate) struct WebWorldState {
    pub(crate) runtime: Option<WorldRuntime>,
    pub(crate) world_snaps: Vec<NamedEntry<WorldSnapshot>>,
    pub(crate) machine_snaps: Vec<NamedEntry<MachineBookmark>>,
    pub(crate) cluster_snaps: Vec<NamedEntry<ClusterBookmark>>,
    pub(crate) chip_snaps: Vec<NamedEntry<ChipBookmark>>,
    isa_pool: Vec<NamedEntry<Arc<CompiledIsa>>>,
}

impl fmt::Debug for WebWorldState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WebWorldState")
            .field("active", &self.runtime.is_some())
            .field("world_snaps", &self.world_snaps.len())
            .field("machine_snaps", &self.machine_snaps.len())
            .field("cluster_snaps", &self.cluster_snaps.len())
            .field("chip_snaps", &self.chip_snaps.len())
            .field("isa_pool", &self.isa_pool.len())
            .finish()
    }
}

impl WebWorldState {
    pub(crate) const fn is_active(&self) -> bool {
        self.runtime.is_some()
    }

    pub(crate) fn total_bookmarks(&self) -> usize {
        self.world_snaps
            .len()
            .saturating_add(self.machine_snaps.len())
            .saturating_add(self.cluster_snaps.len())
            .saturating_add(self.chip_snaps.len())
    }

    pub(crate) fn register_isa(&mut self, isa: &Arc<CompiledIsa>) {
        let info = isa.info();
        let key = if info.language_id.trim().is_empty() {
            info.arch.to_string().to_ascii_lowercase()
        } else {
            info.language_id.to_ascii_lowercase()
        };
        if !sorted_contains(&self.isa_pool, &key) && self.isa_pool.len() >= MAX_WORLD_ISA_POOL {
            let _evicted = self.isa_pool.remove(0);
        }
        sorted_insert(&mut self.isa_pool, key, Arc::clone(isa));
    }

    pub(crate) fn destroy_world(&mut self) {
        self.runtime = None;
        self.world_snaps.clear();
        self.machine_snaps.clear();
        self.cluster_snaps.clear();
        self.chip_snaps.clear();
    }

    pub(crate) fn clear_all(&mut self) {
        self.destroy_world();
        self.isa_pool.clear();
    }

    fn ensure_bookmark_capacity(&self, overwriting: bool) -> Result<(), WebError> {
        if !overwriting && self.total_bookmarks() >= MAX_WORLD_BOOKMARKS {
            return Err(WebError::InvalidRequest(format!(
                "world bookmark limit ({MAX_WORLD_BOOKMARKS}) reached; overwrite an existing bookmark or destroy the world"
            )));
        }
        Ok(())
    }

    fn resolve_isa(
        &self,
        active_isa: Option<&Arc<CompiledIsa>>,
        query: &str,
    ) -> Result<Arc<dyn Decoder>, SysError> {
        let needle = query.trim().to_ascii_lowercase();
        let mut candidates: Vec<&Arc<CompiledIsa>> = Vec::with_capacity(self.isa_pool.len() + 1);
        if let Some(isa) = active_isa {
            candidates.push(isa);
        }
        for entry in &self.isa_pool {
            candidates.push(&entry.value);
        }
        if candidates.is_empty() {
            return Err(SysError::InvalidConfig(format!(
                "no ISA loaded for `{query}`; load a matching .gisa specification first"
            )));
        }
        if needle.is_empty() || needle == "default" {
            return Ok(Arc::clone(candidates[0]) as Arc<dyn Decoder>);
        }
        for isa in &candidates {
            if isa.info().language_id.eq_ignore_ascii_case(&needle) {
                return Ok(Arc::clone(*isa) as Arc<dyn Decoder>);
            }
        }
        for isa in &candidates {
            let info = isa.info();
            if info.arch.to_string().eq_ignore_ascii_case(&needle) {
                return Ok(Arc::clone(*isa) as Arc<dyn Decoder>);
            }
        }
        if let Some(want_arch) = arch_alias_for_key(&needle) {
            for isa in &candidates {
                if isa.info().arch == want_arch {
                    return Ok(Arc::clone(*isa) as Arc<dyn Decoder>);
                }
            }
        }
        Err(SysError::InvalidConfig(format!(
            "no loaded ISA matches `{query}`; load the matching .gisa specification first"
        )))
    }
}

fn arch_alias_for_key(needle: &str) -> Option<ArchId> {
    match needle {
        "aarch64" | "arm64" | "aarch64_virt" | "aarch64_virt_el2" => Some(ArchId::Aarch64),
        "riscv64" | "rv64" | "riscv64_virt" => Some(ArchId::Riscv64),
        "riscv32" | "rv32" => Some(ArchId::Riscv32),
        "arm" | "arm32" | "armv7" | "armv8" | "arm_virt" | "cortex_m33_tz" | "cortex-m33" => {
            Some(ArchId::Arm)
        }
        "thumb" => Some(ArchId::Thumb),
        "x86_64" | "x64" | "amd64" | "x86_64_pc" => Some(ArchId::X86_64),
        "x86" | "i386" | "i686" => Some(ArchId::X86),
        "mips64" => Some(ArchId::Mips64),
        "mips" | "mips32" => Some(ArchId::Mips32),
        _ => {
            if needle.contains("aarch64") || needle.contains("arm64") {
                Some(ArchId::Aarch64)
            } else if needle.contains("riscv") && needle.contains("64") {
                Some(ArchId::Riscv64)
            } else if needle.contains("riscv") && needle.contains("32") {
                Some(ArchId::Riscv32)
            } else if needle.contains("x86") && needle.contains("64") {
                Some(ArchId::X86_64)
            } else if needle.contains("arm") && needle.contains("32") {
                Some(ArchId::Arm)
            } else {
                None
            }
        }
    }
}

struct EncodedFrame {
    width: u32,
    height: u32,
    bytes: Vec<u8>,
}

fn req_nonempty<'a>(val: Option<&'a str>, key: &'static str) -> Result<&'a str, WebError> {
    val.map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| WebError::invalid_param(key, "expected non-empty string"))
}

fn req_bookmark_name(raw: Option<&str>) -> Result<String, WebError> {
    let name = req_nonempty(raw, "name")?;
    if name.len() > MAX_BOOKMARK_NAME_BYTES {
        return Err(WebError::invalid_param(
            "name",
            format!("bookmark name exceeds {MAX_BOOKMARK_NAME_BYTES} bytes"),
        ));
    }
    Ok(name.to_string())
}

fn clamp_quanta(raw: Option<u64>, default: u64) -> u64 {
    raw.unwrap_or(default).clamp(1, MAX_WORLD_QUANTA)
}

fn resolve_chip_selector(
    world: &WorldRuntime,
    machine_name: &str,
    selector: Option<&ChipSelector>,
    default_zero: bool,
) -> Result<ChipId, WebError> {
    match selector {
        None if default_zero => Ok(ChipId(0)),
        None => Err(WebError::invalid_param("chip", "expected chip id or name")),
        Some(ChipSelector::Id(raw)) => {
            let id = u16::try_from(*raw)
                .map_err(|_err| WebError::invalid_param("chip", "chip id exceeds u16::MAX"))?;
            Ok(ChipId(id))
        }
        Some(ChipSelector::Name(s)) => {
            let trimmed = s.trim();
            if let Ok(id) = trimmed.parse::<u16>() {
                return Ok(ChipId(id));
            }
            let machine = world
                .machine(machine_name)
                .ok_or_else(|| WebError::NotFound(format!("machine `{machine_name}`")))?;
            find_chip_by_name(machine, trimmed)
                .ok_or_else(|| WebError::NotFound(format!("chip `{trimmed}` in `{machine_name}`")))
        }
    }
}

fn find_chip_by_name(machine: &Machine, name: &str) -> Option<ChipId> {
    machine.chip_ids().into_iter().find(|&id| {
        machine
            .chip(id)
            .is_some_and(|chip| chip.name().eq_ignore_ascii_case(name))
    })
}

fn parse_port_id(raw: Option<u64>) -> Result<NetPortId, WebError> {
    let port =
        raw.ok_or_else(|| WebError::invalid_param("port", "expected non-negative integer port"))?;
    let id = u32::try_from(port)
        .map_err(|_err| WebError::invalid_param("port", "port exceeds u32::MAX"))?;
    Ok(NetPortId(id))
}

fn parse_u16_checked(raw: u64, key: &'static str) -> Result<u16, WebError> {
    u16::try_from(raw).map_err(|_err| WebError::invalid_param(key, "value exceeds u16::MAX"))
}

fn parse_world_spec(params: WorldFromSpecParams) -> Result<WorldSpec, WebError> {
    if let Some(toml_str) = params.toml {
        if toml_str.len() > MAX_WORLD_SPEC_BYTES {
            return Err(WebError::InputTooLarge {
                len: toml_str.len(),
                max: MAX_WORLD_SPEC_BYTES,
            });
        }
        return Ok(WorldSpec::from_toml(&toml_str)?);
    }
    if let Some(json_str) = params.json {
        if json_str.len() > MAX_WORLD_SPEC_BYTES {
            return Err(WebError::InputTooLarge {
                len: json_str.len(),
                max: MAX_WORLD_SPEC_BYTES,
            });
        }
        return Ok(WorldSpec::from_json(&json_str)?);
    }
    if let Some(text_str) = params.text {
        if text_str.len() > MAX_WORLD_SPEC_BYTES {
            return Err(WebError::InputTooLarge {
                len: text_str.len(),
                max: MAX_WORLD_SPEC_BYTES,
            });
        }
        return Ok(WorldSpec::from_str_auto(&text_str)?);
    }
    match params.spec {
        Some(WorldSpecField::Text(s)) => {
            if s.len() > MAX_WORLD_SPEC_BYTES {
                return Err(WebError::InputTooLarge {
                    len: s.len(),
                    max: MAX_WORLD_SPEC_BYTES,
                });
            }
            Ok(WorldSpec::from_str_auto(&s)?)
        }
        Some(WorldSpecField::Inline(spec)) => Ok(*spec),
        None => Err(WebError::invalid_param(
            "spec",
            "expected `spec`, `json`, `toml`, or `text`",
        )),
    }
}

fn world_exit_label(exit: &WorldExit) -> String {
    match exit {
        WorldExit::Halted => "halted".to_string(),
        WorldExit::QuantumLimit => "quantum_limit".to_string(),
        WorldExit::Stopped => "stopped".to_string(),
        WorldExit::MachineStop { node, exit } => format!("machine_stop({node}: {exit})"),
        WorldExit::UserNodeStop { node, exit } => format!("user_node_stop({node}: {exit})"),
    }
}

impl Workbench {
    fn require_world(&self) -> Result<&WorldRuntime, WebError> {
        self.world_state.runtime.as_ref().ok_or(WebError::NoWorld)
    }

    fn require_world_mut(&mut self) -> Result<&mut WorldRuntime, WebError> {
        self.world_state.runtime.as_mut().ok_or(WebError::NoWorld)
    }

    pub(crate) fn op_world_from_spec(
        &mut self,
        params: WorldFromSpecParams,
    ) -> Result<WorldActiveStatusResponse, WebError> {
        let spec = parse_world_spec(params)?;
        if let Some(ref active) = self.isa {
            self.world_state.register_isa(active);
        }
        let active_isa = self.isa.as_ref();
        let state_ref = &self.world_state;
        let runtime = WorldRuntime::from_spec(&spec, |key| state_ref.resolve_isa(active_isa, key))?;
        let status = runtime.status();
        self.world_state.destroy_world();
        self.world_state.runtime = Some(runtime);
        Ok(WorldActiveStatusResponse {
            active: true,
            status,
        })
    }

    pub(crate) fn op_world_status(&self) -> WorldStatusResponse {
        let Some(ref world) = self.world_state.runtime else {
            return WorldStatusResponse {
                active: false,
                stopped: Some(true),
                status: None,
            };
        };
        WorldStatusResponse {
            active: true,
            stopped: None,
            status: Some(world.status()),
        }
    }

    pub(crate) fn op_world_start(&mut self) -> Result<WorldToggleResponse, WebError> {
        let world = self.require_world_mut()?;
        world.start_world();
        Ok(WorldToggleResponse {
            active: true,
            stopped: false,
            status: world.status(),
        })
    }

    pub(crate) fn op_world_stop(&mut self) -> Result<WorldToggleResponse, WebError> {
        let world = self.require_world_mut()?;
        world.stop_world();
        Ok(WorldToggleResponse {
            active: true,
            stopped: true,
            status: world.status(),
        })
    }

    pub(crate) fn op_world_reset(&mut self) -> Result<WorldResetResponse, WebError> {
        let world = self.require_world_mut()?;
        world.reset()?;
        Ok(WorldResetResponse {
            reset: true,
            active: true,
            status: world.status(),
        })
    }

    pub(crate) fn op_world_destroy(&mut self) -> WorldDestroyResponse {
        self.world_state.destroy_world();
        WorldDestroyResponse {
            destroyed: true,
            active: false,
        }
    }

    pub(crate) fn op_world_run_quanta(
        &mut self,
        params: &WorldQuantaParams,
    ) -> Result<WorldRunResponse, WebError> {
        let quanta = clamp_quanta(params.quanta, 1);
        let world = self.require_world_mut()?;
        let report = world.run_quanta(quanta)?;
        let exit = world_exit_label(&report.exit);
        let stopped = matches!(report.exit, WorldExit::Stopped) || world.is_world_stopped();
        let status = world.status();
        Ok(WorldRunResponse {
            exit,
            stopped,
            report,
            status,
        })
    }

    pub(crate) fn op_world_step_world(
        &mut self,
        params: &WorldQuantaParams,
    ) -> Result<WorldRunResponse, WebError> {
        let quanta = clamp_quanta(params.quanta, 1);
        let world = self.require_world_mut()?;
        let report = world.step_world(quanta)?;
        let exit = world_exit_label(&report.exit);
        let stopped = world.is_world_stopped();
        let status = world.status();
        Ok(WorldRunResponse {
            exit,
            stopped,
            report,
            status,
        })
    }

    pub(crate) fn op_world_step_machine(
        &mut self,
        params: &WorldStepMachineParams,
    ) -> Result<WorldStepMachineResponse, WebError> {
        let machine = req_nonempty(params.machine.as_deref(), "machine")?.to_string();
        let quanta = clamp_quanta(params.quanta, 1);
        let world = self.require_world_mut()?;
        let report = world.step_machine_isolated(&machine, quanta)?;
        Ok(WorldStepMachineResponse {
            machine,
            exit: report.exit.to_string(),
            halted: report.halted,
            status: world.status(),
        })
    }

    pub(crate) fn op_world_step_chip(
        &mut self,
        params: &WorldStepChipParams,
    ) -> Result<WorldStepChipResponse, WebError> {
        let machine = req_nonempty(params.machine.as_deref(), "machine")?.to_string();
        let insns = params
            .insns
            .or(params.count)
            .unwrap_or(1)
            .clamp(1, MAX_WORLD_STEP_INSNS);
        let chip = {
            let world = self.require_world()?;
            resolve_chip_selector(world, &machine, params.chip.as_ref(), true)?
        };
        let world = self.require_world_mut()?;
        let exit = world.step_chip_isolated(&machine, chip, insns)?;
        Ok(WorldStepChipResponse {
            machine,
            chip: chip.0,
            insns,
            exit: exit.to_string(),
            status: world.status(),
        })
    }

    pub(crate) fn op_world_pause_machine(
        &mut self,
        params: &WorldMachineParams,
    ) -> Result<WorldOnlyStatusResponse, WebError> {
        let machine = req_nonempty(params.machine.as_deref(), "machine")?.to_string();
        let world = self.require_world_mut()?;
        world.pause_machine(&machine)?;
        Ok(WorldOnlyStatusResponse {
            status: world.status(),
        })
    }

    pub(crate) fn op_world_resume_machine(
        &mut self,
        params: &WorldMachineParams,
    ) -> Result<WorldOnlyStatusResponse, WebError> {
        let machine = req_nonempty(params.machine.as_deref(), "machine")?.to_string();
        let world = self.require_world_mut()?;
        world.resume_machine(&machine)?;
        Ok(WorldOnlyStatusResponse {
            status: world.status(),
        })
    }

    pub(crate) fn op_world_pause_cluster(
        &mut self,
        params: &WorldClusterParams,
    ) -> Result<WorldOnlyStatusResponse, WebError> {
        let machine = req_nonempty(params.machine.as_deref(), "machine")?.to_string();
        let cluster = req_nonempty(params.cluster.as_deref(), "cluster")?.to_string();
        let world = self.require_world_mut()?;
        world.pause_cluster(&machine, &cluster)?;
        Ok(WorldOnlyStatusResponse {
            status: world.status(),
        })
    }

    pub(crate) fn op_world_resume_cluster(
        &mut self,
        params: &WorldClusterParams,
    ) -> Result<WorldOnlyStatusResponse, WebError> {
        let machine = req_nonempty(params.machine.as_deref(), "machine")?.to_string();
        let cluster = req_nonempty(params.cluster.as_deref(), "cluster")?.to_string();
        let world = self.require_world_mut()?;
        world.resume_cluster(&machine, &cluster)?;
        Ok(WorldOnlyStatusResponse {
            status: world.status(),
        })
    }

    pub(crate) fn op_world_pause_chip(
        &mut self,
        params: &WorldChipParams,
    ) -> Result<WorldOnlyStatusResponse, WebError> {
        let machine = req_nonempty(params.machine.as_deref(), "machine")?.to_string();
        let chip =
            resolve_chip_selector(self.require_world()?, &machine, params.chip.as_ref(), true)?;
        let world = self.require_world_mut()?;
        world.pause_chip(&machine, chip)?;
        Ok(WorldOnlyStatusResponse {
            status: world.status(),
        })
    }

    pub(crate) fn op_world_resume_chip(
        &mut self,
        params: &WorldChipParams,
    ) -> Result<WorldOnlyStatusResponse, WebError> {
        let machine = req_nonempty(params.machine.as_deref(), "machine")?.to_string();
        let chip =
            resolve_chip_selector(self.require_world()?, &machine, params.chip.as_ref(), true)?;
        let world = self.require_world_mut()?;
        world.resume_chip(&machine, chip)?;
        Ok(WorldOnlyStatusResponse {
            status: world.status(),
        })
    }

    pub(crate) fn op_world_set_link_profile(
        &mut self,
        params: WorldSetLinkProfileParams,
    ) -> Result<WorldOnlyStatusResponse, WebError> {
        let switch = req_nonempty(params.switch.as_deref(), "switch")?.to_string();
        let port = parse_port_id(params.port)?;
        let world = self.require_world_mut()?;
        let mut profile = match params.profile {
            Some(nested) => nested,
            None => world.link_profile(&switch, port).unwrap_or_default(),
        };
        if let Some(v) = params.latency_ps {
            profile.latency_ps = v.0;
        }
        if let Some(v) = params.jitter_ps {
            profile.jitter_ps = v.0;
        }
        if let Some(v) = params.drop_bps {
            profile.drop_bps = parse_u16_checked(v, "drop_bps")?;
        }
        if let Some(v) = params.corrupt_bps {
            profile.corrupt_bps = parse_u16_checked(v, "corrupt_bps")?;
        }
        if let Some(v) = params.duplicate_bps {
            profile.duplicate_bps = parse_u16_checked(v, "duplicate_bps")?;
        }
        if let Some(flag) = params.partitioned {
            profile.partitioned = flag;
        }
        if let Some(vlan_opt) = params.vlan_id {
            profile.vlan_id = match vlan_opt {
                None => None,
                Some(raw) => Some(parse_u16_checked(raw, "vlan_id")?),
            };
        }
        world.set_link_profile(&switch, port, profile)?;
        Ok(WorldOnlyStatusResponse {
            status: world.status(),
        })
    }

    pub(crate) fn op_world_snapshot(
        &mut self,
        params: &WorldBookmarkNameParams,
    ) -> Result<WorldSnapshotResponse, WebError> {
        let name = req_bookmark_name(params.name.as_deref())?;
        let overwriting = sorted_contains(&self.world_state.world_snaps, &name);
        self.world_state.ensure_bookmark_capacity(overwriting)?;
        let world = self.world_state.runtime.as_mut().ok_or(WebError::NoWorld)?;
        let snap = world.snapshot()?;
        sorted_insert(&mut self.world_state.world_snaps, name.clone(), snap);
        Ok(WorldSnapshotResponse {
            name,
            scope: "world",
            total_bookmarks: self.world_state.total_bookmarks(),
        })
    }

    pub(crate) fn op_world_restore(
        &mut self,
        params: &WorldBookmarkNameParams,
    ) -> Result<WorldRestoreResponse, WebError> {
        let name = req_bookmark_name(params.name.as_deref())?;
        let ws = &mut self.world_state;
        let snap = sorted_get(&ws.world_snaps, &name)
            .ok_or_else(|| WebError::NotFound(format!("world snapshot `{name}`")))?;
        let world = ws.runtime.as_mut().ok_or(WebError::NoWorld)?;
        world.restore(snap)?;
        Ok(WorldRestoreResponse {
            name,
            restored: true,
            status: world.status(),
        })
    }

    pub(crate) fn op_world_list_snapshots(&self) -> WorldListSnapshotsResponse {
        let world = self
            .world_state
            .world_snaps
            .iter()
            .map(|e| e.name.clone())
            .collect();
        let machine = self
            .world_state
            .machine_snaps
            .iter()
            .map(|e| MachineBookmarkSummary {
                name: e.name.clone(),
                machine: e.value.machine.clone(),
            })
            .collect();
        let cluster = self
            .world_state
            .cluster_snaps
            .iter()
            .map(|e| ClusterBookmarkSummary {
                name: e.name.clone(),
                machine: e.value.machine.clone(),
                cluster: e.value.cluster.clone(),
            })
            .collect();
        let chip = self
            .world_state
            .chip_snaps
            .iter()
            .map(|e| ChipBookmarkSummary {
                name: e.name.clone(),
                machine: e.value.machine.clone(),
                chip: e.value.chip.0,
            })
            .collect();
        WorldListSnapshotsResponse {
            world,
            machine,
            cluster,
            chip,
            total: self.world_state.total_bookmarks(),
            max: MAX_WORLD_BOOKMARKS,
        }
    }

    pub(crate) fn op_world_snapshot_machine(
        &mut self,
        params: &WorldMachineBookmarkParams,
    ) -> Result<WorldSnapshotMachineResponse, WebError> {
        let name = req_bookmark_name(params.name.as_deref())?;
        let machine = req_nonempty(params.machine.as_deref(), "machine")?.to_string();
        let overwriting = sorted_contains(&self.world_state.machine_snaps, &name);
        self.world_state.ensure_bookmark_capacity(overwriting)?;
        let world = self.world_state.runtime.as_mut().ok_or(WebError::NoWorld)?;
        let snapshot = world.snapshot_machine(&machine)?;
        sorted_insert(
            &mut self.world_state.machine_snaps,
            name.clone(),
            MachineBookmark {
                machine: machine.clone(),
                snapshot,
            },
        );
        Ok(WorldSnapshotMachineResponse {
            name,
            scope: "machine",
            machine,
        })
    }

    pub(crate) fn op_world_restore_machine(
        &mut self,
        params: &WorldMachineBookmarkParams,
    ) -> Result<WorldRestoreMachineResponse, WebError> {
        let name = req_bookmark_name(params.name.as_deref())?;
        let ws = &mut self.world_state;
        let bm = sorted_get(&ws.machine_snaps, &name)
            .ok_or_else(|| WebError::NotFound(format!("machine snapshot `{name}`")))?;
        let machine = match params.machine.as_deref() {
            Some(m) if !m.trim().is_empty() => m.trim().to_string(),
            _ => bm.machine.clone(),
        };
        let world = ws.runtime.as_mut().ok_or(WebError::NoWorld)?;
        world.restore_machine(&machine, &bm.snapshot)?;
        Ok(WorldRestoreMachineResponse {
            name,
            machine,
            status: world.status(),
        })
    }

    pub(crate) fn op_world_snapshot_cluster(
        &mut self,
        params: &WorldClusterBookmarkParams,
    ) -> Result<WorldSnapshotClusterResponse, WebError> {
        let name = req_bookmark_name(params.name.as_deref())?;
        let machine = req_nonempty(params.machine.as_deref(), "machine")?.to_string();
        let cluster = req_nonempty(params.cluster.as_deref(), "cluster")?.to_string();
        let overwriting = sorted_contains(&self.world_state.cluster_snaps, &name);
        self.world_state.ensure_bookmark_capacity(overwriting)?;
        let world = self.world_state.runtime.as_mut().ok_or(WebError::NoWorld)?;
        let snapshot = world.snapshot_cluster(&machine, &cluster)?;
        sorted_insert(
            &mut self.world_state.cluster_snaps,
            name.clone(),
            ClusterBookmark {
                machine: machine.clone(),
                cluster: cluster.clone(),
                snapshot,
            },
        );
        Ok(WorldSnapshotClusterResponse {
            name,
            scope: "cluster",
            machine,
            cluster,
        })
    }

    pub(crate) fn op_world_restore_cluster(
        &mut self,
        params: &WorldClusterBookmarkParams,
    ) -> Result<WorldRestoreClusterResponse, WebError> {
        let name = req_bookmark_name(params.name.as_deref())?;
        let ws = &mut self.world_state;
        let bm = sorted_get(&ws.cluster_snaps, &name)
            .ok_or_else(|| WebError::NotFound(format!("cluster snapshot `{name}`")))?;
        let machine = match params.machine.as_deref() {
            Some(m) if !m.trim().is_empty() => m.trim().to_string(),
            _ => bm.machine.clone(),
        };
        let cluster = bm.cluster.clone();
        let world = ws.runtime.as_mut().ok_or(WebError::NoWorld)?;
        world.restore_cluster(&machine, &bm.snapshot)?;
        Ok(WorldRestoreClusterResponse {
            name,
            machine,
            cluster,
            status: world.status(),
        })
    }

    pub(crate) fn op_world_snapshot_chip(
        &mut self,
        params: &WorldChipBookmarkParams,
    ) -> Result<WorldSnapshotChipResponse, WebError> {
        let name = req_bookmark_name(params.name.as_deref())?;
        let machine = req_nonempty(params.machine.as_deref(), "machine")?.to_string();
        let chip =
            resolve_chip_selector(self.require_world()?, &machine, params.chip.as_ref(), true)?;
        let overwriting = sorted_contains(&self.world_state.chip_snaps, &name);
        self.world_state.ensure_bookmark_capacity(overwriting)?;
        let world = self.world_state.runtime.as_mut().ok_or(WebError::NoWorld)?;
        let snapshot = world.snapshot_chip(&machine, chip)?;
        sorted_insert(
            &mut self.world_state.chip_snaps,
            name.clone(),
            ChipBookmark {
                machine: machine.clone(),
                chip,
                snapshot,
            },
        );
        Ok(WorldSnapshotChipResponse {
            name,
            scope: "chip",
            machine,
            chip: chip.0,
        })
    }

    pub(crate) fn op_world_restore_chip(
        &mut self,
        params: &WorldChipBookmarkParams,
    ) -> Result<WorldRestoreChipResponse, WebError> {
        let name = req_bookmark_name(params.name.as_deref())?;
        let ws = &mut self.world_state;
        let bm = sorted_get(&ws.chip_snaps, &name)
            .ok_or_else(|| WebError::NotFound(format!("chip snapshot `{name}`")))?;
        let machine = match params.machine.as_deref() {
            Some(m) if !m.trim().is_empty() => m.trim().to_string(),
            _ => bm.machine.clone(),
        };
        let world = ws.runtime.as_mut().ok_or(WebError::NoWorld)?;
        let chip = match params.chip.as_ref() {
            Some(sel) => resolve_chip_selector(world, &machine, Some(sel), false)?,
            None => bm.chip,
        };
        world.restore_chip(&machine, chip, &bm.snapshot)?;
        Ok(WorldRestoreChipResponse {
            name,
            machine,
            chip: chip.0,
            status: world.status(),
        })
    }

    pub(crate) fn op_world_snapshot_export(
        &mut self,
        params: &WorldSnapshotExportParams,
    ) -> Result<WorldSnapshotExportResponse, WebError> {
        let name = req_bookmark_name(params.name.as_deref())?;
        let bytes = {
            let snap = sorted_get(&self.world_state.world_snaps, &name)
                .ok_or_else(|| WebError::NotFound(format!("world snapshot `{name}`")))?;
            snap.to_bytes()?
        };
        let len = bytes.len();
        let bytes_hex = if params.hex.unwrap_or(false) {
            Some(encode_hex(&bytes))
        } else {
            None
        };
        self.pending_blob = Some(bytes);
        Ok(WorldSnapshotExportResponse {
            name,
            bytes: len,
            blob_ready: true,
            bytes_hex,
        })
    }

    pub(crate) fn op_world_snapshot_import(
        &mut self,
        params: &WorldSnapshotImportParams,
        bin: Option<&[u8]>,
    ) -> Result<WorldSnapshotImportResponse, WebError> {
        let name = req_bookmark_name(params.name.as_deref())?;
        let bytes = resolve_binary_payload(
            params.bytes_hex.as_deref(),
            params.hex.as_deref(),
            bin,
            "bytes_hex",
        )?;
        if bytes.is_empty() {
            return Err(WebError::invalid_param(
                "bytes",
                "snapshot payload is empty",
            ));
        }
        if bytes.len() > MAX_INPUT_BYTES {
            return Err(WebError::InputTooLarge {
                len: bytes.len(),
                max: MAX_INPUT_BYTES,
            });
        }
        let overwriting = sorted_contains(&self.world_state.world_snaps, &name);
        self.world_state.ensure_bookmark_capacity(overwriting)?;
        let snap = WorldSnapshot::from_bytes(&bytes)?;
        let restore_now = params.restore.unwrap_or(false);
        if restore_now {
            let world = self.world_state.runtime.as_mut().ok_or(WebError::NoWorld)?;
            world.restore(&snap)?;
        }
        sorted_insert(&mut self.world_state.world_snaps, name.clone(), snap);
        Ok(WorldSnapshotImportResponse {
            name,
            bytes: bytes.len(),
            restored: restore_now,
        })
    }

    pub(crate) fn op_world_serial_drain(
        &mut self,
        params: &WorldChipParams,
    ) -> Result<WorldSerialDrainResponse, WebError> {
        let machine = req_nonempty(params.machine.as_deref(), "machine")?.to_string();
        let chip =
            resolve_chip_selector(self.require_world()?, &machine, params.chip.as_ref(), true)?;
        let world = self.require_world_mut()?;
        let bytes = world.drain_uart_tx(&machine, chip)?;
        let text = String::from_utf8_lossy(&bytes).into_owned();
        Ok(WorldSerialDrainResponse {
            machine,
            chip: chip.0,
            len: bytes.len(),
            bytes_hex: encode_hex(&bytes),
            text,
        })
    }

    pub(crate) fn op_world_serial_write(
        &mut self,
        params: &WorldSerialWriteParams,
        bin: Option<&[u8]>,
    ) -> Result<WorldSerialWriteResponse, WebError> {
        let machine = req_nonempty(params.machine.as_deref(), "machine")?.to_string();
        let chip =
            resolve_chip_selector(self.require_world()?, &machine, params.chip.as_ref(), true)?;
        let bytes = if let Some(raw) = bin {
            if raw.len() > MAX_SERIAL_WRITE_BYTES {
                return Err(WebError::InputTooLarge {
                    len: raw.len(),
                    max: MAX_SERIAL_WRITE_BYTES,
                });
            }
            raw.to_vec()
        } else if let Some(hex) = params.hex.as_deref() {
            decode_hex(hex, MAX_SERIAL_WRITE_BYTES)?
        } else if let Some(text) = params.text.as_deref() {
            let raw = text.as_bytes();
            if raw.len() > MAX_SERIAL_WRITE_BYTES {
                return Err(WebError::InputTooLarge {
                    len: raw.len(),
                    max: MAX_SERIAL_WRITE_BYTES,
                });
            }
            raw.to_vec()
        } else {
            return Err(WebError::invalid_param(
                "text",
                "expected `text`, `hex`, or binary payload",
            ));
        };
        let world = self.require_world_mut()?;
        let written = world.push_uart_rx(&machine, chip, &bytes)?;
        Ok(WorldSerialWriteResponse {
            machine,
            chip: chip.0,
            written,
        })
    }

    pub(crate) fn op_world_frame(
        &mut self,
        params: &WorldChipParams,
    ) -> Result<WorldFrameResponse, WebError> {
        let machine_name = req_nonempty(params.machine.as_deref(), "machine")?.to_string();
        let world = self.require_world()?;
        let chip_id = resolve_chip_selector(world, &machine_name, params.chip.as_ref(), true)?;
        let machine = world
            .machine(&machine_name)
            .ok_or_else(|| WebError::NotFound(format!("machine `{machine_name}`")))?;
        let chip = machine
            .chip(chip_id)
            .ok_or_else(|| WebError::NotFound(format!("chip {} in `{machine_name}`", chip_id.0)))?;

        let mut encoded_frame: Option<EncodedFrame> = None;
        for info in chip.bus().mappings_info() {
            if let Some(mmio) = chip.bus().device_as::<VirtioMmio>(info.base)
                && let Some(gpu) = mmio.device_as::<VirtioGpu>()
                && gpu.flush_count() > 0
                && let Some(gdfb) = encode_gdfb_bytes(gpu.width(), gpu.height(), gpu.framebuffer())
            {
                encoded_frame = Some(EncodedFrame {
                    width: gpu.width(),
                    height: gpu.height(),
                    bytes: gdfb,
                });
                break;
            }
        }
        match encoded_frame {
            Some(frame) => {
                let len = frame.bytes.len();
                self.pending_blob = Some(frame.bytes);
                Ok(WorldFrameResponse {
                    frame_ready: true,
                    blob_ready: true,
                    width: Some(frame.width),
                    height: Some(frame.height),
                    bytes: len,
                })
            }
            None => Ok(WorldFrameResponse {
                frame_ready: false,
                blob_ready: false,
                width: None,
                height: None,
                bytes: 0,
            }),
        }
    }

    pub(crate) fn op_world_load_chip_image(
        &mut self,
        params: &WorldLoadChipImageParams,
        bin: Option<&[u8]>,
    ) -> Result<WorldLoadChipImageResponse, WebError> {
        let machine_name = req_nonempty(params.machine.as_deref(), "machine")?.to_string();
        let chip_id = resolve_chip_selector(
            self.require_world()?,
            &machine_name,
            params.chip.as_ref(),
            true,
        )?;
        let load_addr_val = params
            .load_addr
            .as_ref()
            .or(params.addr.as_ref())
            .ok_or_else(|| WebError::invalid_param("load_addr", "expected load address"))?;
        let load_addr = load_addr_val.into_u64("load_addr")?;
        let bytes = resolve_binary_payload(
            params.bytes_hex.as_deref(),
            params.hex.as_deref(),
            bin,
            "bytes_hex",
        )?;
        if bytes.len() > MAX_INPUT_BYTES {
            return Err(WebError::InputTooLarge {
                len: bytes.len(),
                max: MAX_INPUT_BYTES,
            });
        }
        let entry_opt = opt_addr_u64(params.entry.as_ref(), "entry")?;
        let set_pc = params.set_pc.unwrap_or(false);

        let world = self.require_world_mut()?;
        let machine = world
            .machine_mut(&machine_name)
            .ok_or_else(|| WebError::NotFound(format!("machine `{machine_name}`")))?;
        let chip = machine
            .chip_mut(chip_id)
            .ok_or_else(|| WebError::NotFound(format!("chip {} in `{machine_name}`", chip_id.0)))?;
        if !bytes.is_empty() {
            chip.load_phys(load_addr, &bytes)?;
        }
        if let Some(ep) = entry_opt.or(if set_pc { Some(load_addr) } else { None }) {
            let space = chip.default_space();
            chip.emu_mut().set_pc(Address::new(space, ep));
        }
        Ok(WorldLoadChipImageResponse {
            machine: machine_name,
            chip: chip_id.0,
            load_addr: format_hex_u64(load_addr),
            bytes: bytes.len(),
        })
    }
}
