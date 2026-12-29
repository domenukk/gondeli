// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strongly-typed MCP v2 `world` tool schema and dispatcher with `#[serde(deny_unknown_fields)]`
//! argument validation and `--secure` path checks.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use gndli_system::{NetLinkProfile, WorldStatus};
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize};

use crate::codec::decode_base64;
use crate::error::AgentError;
use crate::mcp_types::{BudgetArgs, ChipSelector, SchemaObject};
use crate::sandbox::SandboxMode;
use crate::session::AgentWorkspace;
#[cfg(not(target_arch = "wasm32"))]
use crate::session::read_regular_file_bounded_checked;
#[cfg(not(target_arch = "wasm32"))]
use crate::session_world::MAX_WORLD_SPEC_BYTES;
use crate::session_world::{
    WorldBookmarksListDto, WorldSerialReadDto, WorldSnapshotDto, WorldStepChipDto,
    WorldStepMachineDto, WorldStepReportDto,
};

const MAX_QUANTA: u64 = 1_000_000;
const MAX_STEP_INSNS: u64 = 10_000_000;
const MAX_RATE_BPS: u16 = 10_000;
const MAX_VLAN_ID: u16 = 4_095;

/// Action selector for the MCP v2 `world` composite tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum WorldAction {
    /// Load a `WorldSpec` JSON/TOML topology.
    LoadSpec,
    /// Query current world topology and execution status.
    Status,
    /// Mark world running.
    Start,
    /// Mark world stopped.
    Stop,
    /// Execute world for `quanta` scheduling steps.
    RunQuanta,
    /// Step the entire world by `quanta`.
    StepWorld,
    /// Step a single machine in isolation.
    StepMachine,
    /// Step a single chip by `insns` instructions.
    StepChip,
    /// Pause a single chip.
    PauseChip,
    /// Resume a single chip.
    ResumeChip,
    /// Pause a machine.
    PauseMachine,
    /// Resume a machine.
    ResumeMachine,
    /// Pause a cluster.
    PauseCluster,
    /// Resume a cluster.
    ResumeCluster,
    /// Configure network switch link fault-injection profile.
    SetLinkProfile,
    /// Capture a full-world snapshot.
    Snapshot,
    /// Restore a full-world snapshot.
    Restore,
    /// Capture a single-machine snapshot bookmark.
    SnapshotMachine,
    /// Restore a single-machine snapshot bookmark.
    RestoreMachine,
    /// Capture a cluster snapshot bookmark.
    SnapshotCluster,
    /// Restore a cluster snapshot bookmark.
    RestoreCluster,
    /// Capture a single-chip snapshot bookmark.
    SnapshotChip,
    /// Restore a single-chip snapshot bookmark.
    RestoreChip,
    /// List stored snapshot bookmarks.
    ListSnapshots,
    /// Drain pending UART TX bytes from a chip.
    SerialRead,
    /// Push UART RX bytes to a chip.
    SerialWrite,
    /// Reset world state.
    Reset,
    /// Destroy the active world runtime.
    Destroy,
}

impl WorldAction {
    const fn as_str(self) -> &'static str {
        match self {
            Self::LoadSpec => "load_spec",
            Self::Status => "status",
            Self::Start => "start",
            Self::Stop => "stop",
            Self::RunQuanta => "run_quanta",
            Self::StepWorld => "step_world",
            Self::StepMachine => "step_machine",
            Self::StepChip => "step_chip",
            Self::PauseChip => "pause_chip",
            Self::ResumeChip => "resume_chip",
            Self::PauseMachine => "pause_machine",
            Self::ResumeMachine => "resume_machine",
            Self::PauseCluster => "pause_cluster",
            Self::ResumeCluster => "resume_cluster",
            Self::SetLinkProfile => "set_link_profile",
            Self::Snapshot => "snapshot",
            Self::Restore => "restore",
            Self::SnapshotMachine => "snapshot_machine",
            Self::RestoreMachine => "restore_machine",
            Self::SnapshotCluster => "snapshot_cluster",
            Self::RestoreCluster => "restore_cluster",
            Self::SnapshotChip => "snapshot_chip",
            Self::RestoreChip => "restore_chip",
            Self::ListSnapshots => "list_snapshots",
            Self::SerialRead => "serial_read",
            Self::SerialWrite => "serial_write",
            Self::Reset => "reset",
            Self::Destroy => "destroy",
        }
    }
}

/// Deserialize an optional nullable field while distinguishing absent (`None`) from explicit
/// `null` (`Some(None)`) and a numeric value (`Some(Some(n))`).
fn deserialize_tri_state_vlan<'de, D>(deserializer: D) -> Result<Option<Option<u16>>, D::Error>
where
    D: Deserializer<'de>,
{
    Option::<u16>::deserialize(deserializer).map(Some)
}

/// Strongly-typed parameters for the MCP v2 `world` composite tool.
///
/// Uses `#[serde(deny_unknown_fields)]` so JSON Schema emits `"additionalProperties": false`
/// and unexpected keys are rejected strictly at deserialization time.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorldArgs {
    /// World lifecycle, stepping, fault-injection, snapshot, or serial action.
    pub action: WorldAction,
    /// Inline JSON or TOML `WorldSpec`.
    #[serde(default)]
    pub spec: Option<String>,
    /// Host file path for `load_spec`, `snapshot`, or `restore`.
    #[serde(default)]
    pub path: Option<String>,
    /// Optional SLEIGH processors directory.
    #[serde(default)]
    pub sleigh_dir: Option<String>,
    /// Alias for `sleigh_dir`.
    #[serde(default)]
    pub isa_dir: Option<String>,
    /// Optional `.gisa` cache directory.
    #[serde(default)]
    pub cache_dir: Option<String>,
    /// Scheduling quanta (`0..=1000000`).
    #[serde(default)]
    #[schemars(range(min = 0, max = 1_000_000))]
    pub quanta: Option<u64>,
    /// Instruction count for `step_chip` (`1..=10000000`).
    #[serde(default)]
    #[schemars(range(min = 1, max = 10_000_000))]
    pub insns: Option<u64>,
    /// Target machine name.
    #[serde(default)]
    pub machine: Option<String>,
    /// Target cluster name.
    #[serde(default)]
    pub cluster: Option<String>,
    /// Target chip ID (`u16`) or chip name.
    #[serde(default)]
    pub chip: Option<ChipSelector>,
    /// Target network switch name.
    #[serde(default)]
    pub switch: Option<String>,
    /// Target switch port number.
    #[serde(default)]
    pub port: Option<u32>,
    /// Full [`NetLinkProfile`] override object.
    #[serde(default)]
    #[schemars(with = "Option<SchemaObject>")]
    pub profile: Option<NetLinkProfile>,
    /// Link latency in picoseconds.
    #[serde(default)]
    pub latency_ps: Option<u64>,
    /// Link jitter in picoseconds.
    #[serde(default)]
    pub jitter_ps: Option<u64>,
    /// Packet drop probability in basis points (`0..=10000`).
    #[serde(default)]
    #[schemars(range(min = 0, max = 10_000))]
    pub drop_bps: Option<u64>,
    /// Packet corruption probability in basis points (`0..=10000`).
    #[serde(default)]
    #[schemars(range(min = 0, max = 10_000))]
    pub corrupt_bps: Option<u64>,
    /// Packet duplication probability in basis points (`0..=10000`).
    #[serde(default)]
    #[schemars(range(min = 0, max = 10_000))]
    pub duplicate_bps: Option<u64>,
    /// Whether the link is partitioned.
    #[serde(default)]
    pub partitioned: Option<bool>,
    /// Optional VLAN ID (`0..=4095`) or explicit `null` to clear.
    #[serde(default, deserialize_with = "deserialize_tri_state_vlan")]
    #[schemars(range(min = 0, max = 4095))]
    pub vlan_id: Option<Option<u16>>,
    /// Snapshot bookmark name.
    #[serde(default)]
    pub name: Option<String>,
    /// UTF-8 UART RX text for `serial_write`.
    #[serde(default)]
    pub text: Option<String>,
    /// Base64-encoded UART RX bytes for `serial_write`.
    #[serde(default)]
    pub bytes_b64: Option<String>,
    /// Alias for `bytes_b64`.
    #[serde(default)]
    pub base64: Option<String>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Typed status wrapper returned by lifecycle and pause/resume actions.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct WorldStatusEnvelope {
    pub status: WorldStatus,
}

/// Typed response returned by `world(action="destroy")`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct WorldDestroyedResponse {
    pub destroyed: bool,
}

/// Typed response returned by `world(action="snapshot_machine")`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct SnapshotMachineResponse {
    pub kind: &'static str,
    pub machine: String,
    pub name: String,
}

/// Typed response returned by `world(action="snapshot_cluster")`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct SnapshotClusterResponse {
    pub kind: &'static str,
    pub machine: String,
    pub cluster: String,
    pub name: String,
}

/// Typed response returned by `world(action="snapshot_chip")`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct SnapshotChipResponse {
    pub kind: &'static str,
    pub machine: String,
    pub chip: u16,
    pub name: String,
}

/// Typed response returned by `world(action="serial_write")`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct SerialWriteResponse {
    pub written: usize,
}

/// Strongly-typed polymorphic response returned by `world` tool actions.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum WorldToolResponse {
    Status(Box<WorldStatusEnvelope>),
    Destroyed(WorldDestroyedResponse),
    StepWorld(Box<WorldStepReportDto>),
    StepMachine(Box<WorldStepMachineDto>),
    StepChip(Box<WorldStepChipDto>),
    Snapshot(WorldSnapshotDto),
    SnapshotMachine(SnapshotMachineResponse),
    SnapshotCluster(SnapshotClusterResponse),
    SnapshotChip(SnapshotChipResponse),
    ListSnapshots(WorldBookmarksListDto),
    SerialRead(WorldSerialReadDto),
    SerialWrite(SerialWriteResponse),
}

fn req_non_empty<'a>(val: Option<&'a str>, key: &str, action: &str) -> Result<&'a str, AgentError> {
    val.filter(|s| !s.trim().is_empty())
        .ok_or_else(|| AgentError::InvalidArgument(format!("world.{action} requires `{key}`")))
}

fn resolve_chip_arg(
    chip: Option<&ChipSelector>,
    default_zero: bool,
    action: &str,
) -> Result<String, AgentError> {
    match chip {
        Some(sel) => sel.to_selector_string(action),
        None if default_zero => Ok("0".to_string()),
        None => Err(AgentError::InvalidArgument(format!(
            "world.{action} requires `chip`"
        ))),
    }
}

fn build_link_profile(
    args: &WorldArgs,
    base: NetLinkProfile,
) -> Result<NetLinkProfile, AgentError> {
    if let Some(mut prof) = args.profile {
        prof.drop_bps = prof.drop_bps.min(MAX_RATE_BPS);
        prof.corrupt_bps = prof.corrupt_bps.min(MAX_RATE_BPS);
        prof.duplicate_bps = prof.duplicate_bps.min(MAX_RATE_BPS);
        if let Some(vlan) = prof.vlan_id
            && vlan > MAX_VLAN_ID
        {
            return Err(AgentError::InvalidArgument(format!(
                "world.set_link_profile `vlan_id` {vlan} exceeds {MAX_VLAN_ID}"
            )));
        }
        return Ok(prof);
    }
    let mut prof = base;
    if let Some(v) = args.latency_ps {
        prof.latency_ps = u128::from(v);
    }
    if let Some(v) = args.jitter_ps {
        prof.jitter_ps = u128::from(v);
    }
    if let Some(v) = args.drop_bps {
        prof.drop_bps = u16::try_from(v.min(u64::from(MAX_RATE_BPS))).unwrap_or(MAX_RATE_BPS);
    }
    if let Some(v) = args.corrupt_bps {
        prof.corrupt_bps = u16::try_from(v.min(u64::from(MAX_RATE_BPS))).unwrap_or(MAX_RATE_BPS);
    }
    if let Some(v) = args.duplicate_bps {
        prof.duplicate_bps = u16::try_from(v.min(u64::from(MAX_RATE_BPS))).unwrap_or(MAX_RATE_BPS);
    }
    if let Some(part) = args.partitioned {
        prof.partitioned = part;
    }
    if let Some(vlan_opt) = args.vlan_id {
        if let Some(vlan) = vlan_opt
            && vlan > MAX_VLAN_ID
        {
            return Err(AgentError::InvalidArgument(format!(
                "world.set_link_profile `vlan_id` {vlan} exceeds {MAX_VLAN_ID}"
            )));
        }
        prof.vlan_id = vlan_opt;
    }
    Ok(prof)
}

/// Dispatch the strongly-typed MCP v2 `world` tool against the workspace's active session.
pub(crate) fn handle_world_tool(
    workspace: &AgentWorkspace,
    args: &WorldArgs,
    sandbox: SandboxMode,
) -> Result<WorldToolResponse, AgentError> {
    let action_name = args.action.as_str();
    let sess = workspace.active_session();
    let effective_sandbox = crate::sandbox::strict_meet_sandbox(sandbox, sess.sandbox_mode()?);

    match args.action {
        WorldAction::LoadSpec => {
            let spec_text = if let Some(inline) = args.spec.as_deref() {
                inline.to_string()
            } else if let Some(path_str) = args.path.as_deref() {
                #[cfg(target_arch = "wasm32")]
                {
                    let _unused = (path_str, effective_sandbox);
                    return Err(AgentError::Unsupported(
                        "reading world spec files from disk is unsupported on wasm32".to_string(),
                    ));
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let bytes = read_regular_file_bounded_checked(
                        Path::new(path_str),
                        MAX_WORLD_SPEC_BYTES,
                        effective_sandbox,
                    )?;
                    String::from_utf8(bytes).map_err(|err| {
                        AgentError::InvalidArgument(format!("world spec is not valid UTF-8: {err}"))
                    })?
                }
            } else {
                return Err(AgentError::InvalidArgument(
                    "world.load_spec requires `spec` or `path`".to_string(),
                ));
            };
            let sleigh_dir = args
                .sleigh_dir
                .as_deref()
                .or(args.isa_dir.as_deref())
                .map(PathBuf::from);
            let cache_dir = args.cache_dir.as_deref().map(PathBuf::from);
            #[cfg(not(target_arch = "wasm32"))]
            {
                if let Some(ref sd) = sleigh_dir
                    && std::fs::symlink_metadata(sd).is_ok()
                {
                    effective_sandbox.check_regular_dir(sd)?;
                }
                if let Some(ref cd) = cache_dir
                    && std::fs::symlink_metadata(cd).is_ok()
                {
                    effective_sandbox.check_regular_dir(cd)?;
                }
            }
            let status = sess.world_load_spec_in_sandbox(
                &spec_text,
                sleigh_dir,
                cache_dir,
                effective_sandbox,
            )?;
            Ok(WorldToolResponse::Status(Box::new(WorldStatusEnvelope {
                status,
            })))
        }
        WorldAction::Status => Ok(WorldToolResponse::Status(Box::new(WorldStatusEnvelope {
            status: sess.world_status()?,
        }))),
        WorldAction::Start => Ok(WorldToolResponse::Status(Box::new(WorldStatusEnvelope {
            status: sess.world_start()?,
        }))),
        WorldAction::Stop => Ok(WorldToolResponse::Status(Box::new(WorldStatusEnvelope {
            status: sess.world_stop()?,
        }))),
        WorldAction::Reset => Ok(WorldToolResponse::Status(Box::new(WorldStatusEnvelope {
            status: sess.world_reset()?,
        }))),
        WorldAction::Destroy => Ok(WorldToolResponse::Destroyed(WorldDestroyedResponse {
            destroyed: sess.world_destroy()?,
        })),
        WorldAction::RunQuanta => {
            let quanta = args.quanta.unwrap_or(1).min(MAX_QUANTA);
            Ok(WorldToolResponse::StepWorld(Box::new(
                sess.world_run_quanta_dto(quanta)?,
            )))
        }
        WorldAction::StepWorld => {
            let quanta = args.quanta.unwrap_or(1).min(MAX_QUANTA);
            Ok(WorldToolResponse::StepWorld(Box::new(
                sess.world_step_world_dto(quanta)?,
            )))
        }
        WorldAction::StepMachine => {
            let machine = req_non_empty(args.machine.as_deref(), "machine", action_name)?;
            let quanta = args.quanta.unwrap_or(1).min(MAX_QUANTA);
            Ok(WorldToolResponse::StepMachine(Box::new(
                sess.world_step_machine_dto(machine, quanta)?,
            )))
        }
        WorldAction::StepChip => {
            let machine = req_non_empty(args.machine.as_deref(), "machine", action_name)?;
            let chip = resolve_chip_arg(args.chip.as_ref(), true, action_name)?;
            let insns = args.insns.unwrap_or(1).clamp(1, MAX_STEP_INSNS);
            Ok(WorldToolResponse::StepChip(Box::new(
                sess.world_step_chip_dto(machine, &chip, insns)?,
            )))
        }
        WorldAction::PauseChip => {
            let machine = req_non_empty(args.machine.as_deref(), "machine", action_name)?;
            let chip = resolve_chip_arg(args.chip.as_ref(), true, action_name)?;
            Ok(WorldToolResponse::Status(Box::new(WorldStatusEnvelope {
                status: sess.world_set_chip_paused(machine, &chip, true)?,
            })))
        }
        WorldAction::ResumeChip => {
            let machine = req_non_empty(args.machine.as_deref(), "machine", action_name)?;
            let chip = resolve_chip_arg(args.chip.as_ref(), true, action_name)?;
            Ok(WorldToolResponse::Status(Box::new(WorldStatusEnvelope {
                status: sess.world_set_chip_paused(machine, &chip, false)?,
            })))
        }
        WorldAction::PauseMachine => {
            let machine = req_non_empty(args.machine.as_deref(), "machine", action_name)?;
            Ok(WorldToolResponse::Status(Box::new(WorldStatusEnvelope {
                status: sess.world_set_machine_paused(machine, true)?,
            })))
        }
        WorldAction::ResumeMachine => {
            let machine = req_non_empty(args.machine.as_deref(), "machine", action_name)?;
            Ok(WorldToolResponse::Status(Box::new(WorldStatusEnvelope {
                status: sess.world_set_machine_paused(machine, false)?,
            })))
        }
        WorldAction::PauseCluster => {
            let machine = req_non_empty(args.machine.as_deref(), "machine", action_name)?;
            let cluster = req_non_empty(args.cluster.as_deref(), "cluster", action_name)?;
            Ok(WorldToolResponse::Status(Box::new(WorldStatusEnvelope {
                status: sess.world_set_cluster_paused(machine, cluster, true)?,
            })))
        }
        WorldAction::ResumeCluster => {
            let machine = req_non_empty(args.machine.as_deref(), "machine", action_name)?;
            let cluster = req_non_empty(args.cluster.as_deref(), "cluster", action_name)?;
            Ok(WorldToolResponse::Status(Box::new(WorldStatusEnvelope {
                status: sess.world_set_cluster_paused(machine, cluster, false)?,
            })))
        }
        WorldAction::SetLinkProfile => {
            let switch = req_non_empty(args.switch.as_deref(), "switch", action_name)?;
            let port = args.port.ok_or_else(|| {
                AgentError::InvalidArgument("world.set_link_profile requires `port`".to_string())
            })?;
            let current = sess.world_link_profile(switch, port)?.unwrap_or_default();
            let profile = build_link_profile(args, current)?;
            Ok(WorldToolResponse::Status(Box::new(WorldStatusEnvelope {
                status: sess.world_set_link_profile(switch, port, profile)?,
            })))
        }
        WorldAction::Snapshot => {
            let name = args.name.as_deref();
            let path = args.path.as_deref().map(Path::new);
            if path.is_some() {
                effective_sandbox.check_host_write("world.snapshot")?;
            }
            Ok(WorldToolResponse::Snapshot(
                sess.world_snapshot_in_sandbox_dto(name, path, effective_sandbox)?,
            ))
        }
        WorldAction::Restore => {
            let name = args.name.as_deref();
            let path = args.path.as_deref().map(Path::new);
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(p) = path {
                effective_sandbox.check_regular_input(p)?;
            }
            Ok(WorldToolResponse::Status(Box::new(WorldStatusEnvelope {
                status: sess.world_restore_in_sandbox(name, path, effective_sandbox)?,
            })))
        }
        WorldAction::SnapshotMachine => {
            let machine = req_non_empty(args.machine.as_deref(), "machine", action_name)?;
            let name = req_non_empty(args.name.as_deref(), "name", action_name)?;
            sess.world_snapshot_machine(machine, name)?;
            Ok(WorldToolResponse::SnapshotMachine(
                SnapshotMachineResponse {
                    kind: "machine",
                    machine: machine.to_string(),
                    name: name.to_string(),
                },
            ))
        }
        WorldAction::RestoreMachine => {
            let machine = req_non_empty(args.machine.as_deref(), "machine", action_name)?;
            let name = req_non_empty(args.name.as_deref(), "name", action_name)?;
            Ok(WorldToolResponse::Status(Box::new(WorldStatusEnvelope {
                status: sess.world_restore_machine(machine, name)?,
            })))
        }
        WorldAction::SnapshotCluster => {
            let machine = req_non_empty(args.machine.as_deref(), "machine", action_name)?;
            let cluster = req_non_empty(args.cluster.as_deref(), "cluster", action_name)?;
            let name = req_non_empty(args.name.as_deref(), "name", action_name)?;
            sess.world_snapshot_cluster(machine, cluster, name)?;
            Ok(WorldToolResponse::SnapshotCluster(
                SnapshotClusterResponse {
                    kind: "cluster",
                    machine: machine.to_string(),
                    cluster: cluster.to_string(),
                    name: name.to_string(),
                },
            ))
        }
        WorldAction::RestoreCluster => {
            let machine = req_non_empty(args.machine.as_deref(), "machine", action_name)?;
            let cluster = args.cluster.as_deref();
            let name = req_non_empty(args.name.as_deref(), "name", action_name)?;
            Ok(WorldToolResponse::Status(Box::new(WorldStatusEnvelope {
                status: sess.world_restore_cluster(machine, cluster, name)?,
            })))
        }
        WorldAction::SnapshotChip => {
            let machine = req_non_empty(args.machine.as_deref(), "machine", action_name)?;
            let chip = resolve_chip_arg(args.chip.as_ref(), true, action_name)?;
            let name = req_non_empty(args.name.as_deref(), "name", action_name)?;
            let cid = sess.world_snapshot_chip(machine, &chip, name)?;
            Ok(WorldToolResponse::SnapshotChip(SnapshotChipResponse {
                kind: "chip",
                machine: machine.to_string(),
                chip: cid,
                name: name.to_string(),
            }))
        }
        WorldAction::RestoreChip => {
            let machine = req_non_empty(args.machine.as_deref(), "machine", action_name)?;
            let chip = resolve_chip_arg(args.chip.as_ref(), true, action_name)?;
            let name = req_non_empty(args.name.as_deref(), "name", action_name)?;
            Ok(WorldToolResponse::Status(Box::new(WorldStatusEnvelope {
                status: sess.world_restore_chip(machine, &chip, name)?,
            })))
        }
        WorldAction::ListSnapshots => Ok(WorldToolResponse::ListSnapshots(
            sess.world_list_snapshots_dto()?,
        )),
        WorldAction::SerialRead => {
            let machine = req_non_empty(args.machine.as_deref(), "machine", action_name)?;
            let chip = resolve_chip_arg(args.chip.as_ref(), true, action_name)?;
            let max_bytes = match args.budget.max_bytes {
                Some(0) => {
                    return Err(AgentError::InvalidArgument(
                        "world.serial_read `max_bytes` must be >= 1".to_string(),
                    ));
                }
                other => other,
            };
            Ok(WorldToolResponse::SerialRead(
                sess.world_serial_read_dto(machine, &chip, max_bytes)?,
            ))
        }
        WorldAction::SerialWrite => {
            let machine = req_non_empty(args.machine.as_deref(), "machine", action_name)?;
            let chip = resolve_chip_arg(args.chip.as_ref(), true, action_name)?;
            let bytes = if let Some(b64) = args.bytes_b64.as_deref().or(args.base64.as_deref()) {
                decode_base64(b64)?
            } else if let Some(text) = args.text.as_deref() {
                text.as_bytes().to_vec()
            } else {
                return Err(AgentError::InvalidArgument(
                    "world.serial_write requires `text` or `bytes_b64`".to_string(),
                ));
            };
            let written = sess.world_serial_write(machine, &chip, &bytes)?;
            Ok(WorldToolResponse::SerialWrite(SerialWriteResponse {
                written,
            }))
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::session_world::MAX_WORLD_BOOKMARKS_PER_KIND;
    use serde_json::Value;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn make_tmp(tag: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("gndli-mcp-world-{tag}-{}-{n}", std::process::id()));
        let _rm = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    fn call_world(
        ws: &AgentWorkspace,
        raw: &str,
        sandbox: SandboxMode,
    ) -> Result<Value, AgentError> {
        let args: WorldArgs =
            serde_json::from_str(raw).map_err(|e| AgentError::InvalidArgument(e.to_string()))?;
        let resp = handle_world_tool(ws, &args, sandbox)?;
        Ok(serde_json::to_value(resp).expect("serialize"))
    }

    #[test]
    fn caller_secure_sandbox_enforced_on_standard_session_and_caps_checked() {
        let tmp = make_tmp("sandbox");
        let ws = AgentWorkspace::new();
        let sess = ws.active_session();
        assert_eq!(sess.sandbox_mode().expect("mode"), SandboxMode::Standard);

        #[cfg(unix)]
        {
            let real_dir = tmp.join("real_sleigh");
            std::fs::create_dir_all(&real_dir).expect("real_dir");
            let link_dir = tmp.join("link_sleigh");
            std::os::unix::fs::symlink(&real_dir, &link_dir).expect("symlink");
            sess.set_sleigh_dir(Some(link_dir.clone()))
                .expect("set sleigh");

            let err = call_world(
                &ws,
                r#"{"action":"load_spec","spec":"{}"}"#,
                SandboxMode::Secure,
            )
            .expect_err("must reject symlinked session sleigh_dir");
            assert!(
                err.to_string().contains("sandbox violation"),
                "unexpected err: {err}"
            );
            sess.set_sleigh_dir(None).expect("clear sleigh");
        }

        let _st = sess.world_load_spec("{}", None, None).expect("load");
        let snap_path = tmp.join("ok.wsnap");
        let _sn = sess
            .world_snapshot(Some("base"), Some(&snap_path))
            .expect("snap");
        let deny_snap = tmp.join("deny.wsnap");
        let deny_req = format!(
            r#"{{"action":"snapshot","path":{}}}"#,
            serde_json::to_string(deny_snap.to_str().unwrap()).unwrap()
        );
        let s_err = call_world(&ws, &deny_req, SandboxMode::Secure)
            .expect_err("secure snapshot write rejected");
        assert!(s_err.to_string().contains("sandbox violation"), "{s_err}");
        assert!(!deny_snap.exists());

        #[cfg(unix)]
        {
            let link_snap = tmp.join("link.wsnap");
            std::os::unix::fs::symlink(&snap_path, &link_snap).expect("symlink snap");
            let r_err = sess
                .world_restore_in_sandbox(None, Some(&link_snap), SandboxMode::Secure)
                .expect_err("secure restore symlink rejected");
            assert!(r_err.to_string().contains("sandbox violation"), "{r_err}");
        }

        let flat: WorldArgs =
            serde_json::from_str(r#"{"action":"set_link_profile","vlan_id":4096}"#).expect("parse");
        assert!(build_link_profile(&flat, NetLinkProfile::default()).is_err());
        let nested: WorldArgs =
            serde_json::from_str(r#"{"action":"set_link_profile","profile":{"vlan_id":5000}}"#)
                .expect("parse");
        assert!(build_link_profile(&nested, NetLinkProfile::default()).is_err());

        for i in 1..MAX_WORLD_BOOKMARKS_PER_KIND {
            let name = format!("b{i}");
            let _ok = sess.world_snapshot(Some(&name), None).expect("fill cap");
        }
        let orphan = tmp.join("orphan.wsnap");
        assert!(
            sess.world_snapshot(Some("overflow"), Some(&orphan))
                .is_err()
        );
        assert!(!orphan.exists(), "overflow snapshot must not write file");

        let _rm = std::fs::remove_dir_all(&tmp);
    }

    struct StubSerialDecoder {
        info: gndli_sleigh::IsaInfo,
    }

    impl StubSerialDecoder {
        fn new() -> Self {
            use gndli_core::{AddressSpaceId, AddressSpaceKind, ArchId, Endianness};
            use gndli_sleigh::{ContextState, IsaInfo, RegisterMap, SpaceDef};
            const CONST_SP: AddressSpaceId = AddressSpaceId(0);
            const RAM_SP: AddressSpaceId = AddressSpaceId(1);
            const REG_SP: AddressSpaceId = AddressSpaceId(2);
            const TEST_ARCH_TAG: u32 = 0x5345_5231;
            let info = IsaInfo {
                language_id: "stub-serial:LE:64:default".to_string(),
                arch: ArchId::Custom(TEST_ARCH_TAG),
                endian: Endianness::Little,
                addr_bits: 64,
                spaces: vec![
                    SpaceDef {
                        id: CONST_SP,
                        name: "const".to_string(),
                        kind: AddressSpaceKind::Constant,
                        addr_bytes: 8,
                        wordsize: 1,
                        is_default: false,
                        big_endian: false,
                    },
                    SpaceDef {
                        id: RAM_SP,
                        name: "ram".to_string(),
                        kind: AddressSpaceKind::Ram,
                        addr_bytes: 8,
                        wordsize: 1,
                        is_default: true,
                        big_endian: false,
                    },
                    SpaceDef {
                        id: REG_SP,
                        name: "register".to_string(),
                        kind: AddressSpaceKind::Register,
                        addr_bytes: 4,
                        wordsize: 1,
                        is_default: false,
                        big_endian: false,
                    },
                ],
                default_space: RAM_SP,
                const_space: CONST_SP,
                register_space: REG_SP,
                unique_space: REG_SP,
                registers: RegisterMap::new(REG_SP, Vec::new()),
                context_fields: Vec::new(),
                user_ops: Vec::new(),
                program_counter: None,
                stack_pointer: None,
                default_context: ContextState::ZERO,
                noflow_mask: ContextState::ZERO,
                max_inst_len: 4,
                unique_base: 0,
                unique_mask: 0,
            };
            Self { info }
        }
    }

    impl gndli_sleigh::Decoder for StubSerialDecoder {
        fn isa_info(&self) -> &gndli_sleigh::IsaInfo {
            &self.info
        }

        fn spec_digest(&self) -> [u8; 32] {
            [0x5au8; 32]
        }

        fn decode(
            &self,
            addr: gndli_core::Address,
            bytes: &[u8],
            _ctx: gndli_sleigh::ContextState,
        ) -> Result<gndli_sleigh::DecodedInst, gndli_sleigh::SleighError> {
            Err(gndli_sleigh::SleighError::NoMatch {
                addr,
                available: bytes.len(),
            })
        }
    }

    fn build_uart_world(payload: &[u8]) -> gndli_system::WorldRuntime {
        use gndli_system::trust::{AccessKind, BusTxn, SecurityState};
        use gndli_system::{
            Chip, ChipConfig, ChipId, Machine, Peripheral, Pl011Uart, WorldRuntime,
        };
        use std::sync::Arc;
        const UART_BASE: u64 = 0x0900_0000;
        const UART_IRQ: u32 = 33;
        const UART_TX_REG_SIZE: u32 = 4;

        let mut uart = Pl011Uart::new("pl011", Some(UART_IRQ));
        let txn = BusTxn::cpu(
            ChipId(0),
            0,
            UART_TX_REG_SIZE,
            AccessKind::Write,
            SecurityState::NonSecure,
            1,
        );
        for &byte in payload {
            uart.write(0, &txn, &u32::from(byte).to_le_bytes())
                .expect("write uart tx");
        }
        let dec: Arc<dyn gndli_sleigh::Decoder> = Arc::new(StubSerialDecoder::new());
        let mut chip = Chip::new(ChipConfig::new(ChipId(0), "cpu0"), dec).expect("chip");
        chip.map_peripheral(UART_BASE, Box::new(uart))
            .expect("map uart");
        let mut machine = Machine::new();
        machine.add_chip(chip).expect("add chip");
        let mut world = WorldRuntime::new();
        world.add_machine("node0", machine).expect("add machine");
        world
    }

    #[test]
    fn serial_read_enforces_max_bytes_and_rejects_invalid() {
        use crate::{McpProfile, McpServer};
        const SAMPLE: &[u8] = b"hello world!";
        const CAP_SMALL: usize = 5;
        const CAP_LARGE: usize = 64;
        const BURST_LEN: usize = 400;
        const RPC_CAP: usize = 220;

        let ws = AgentWorkspace::new();
        {
            let sess = ws.active_session();
            let mut inner = sess.lock().expect("lock");
            inner.world.runtime = Some(build_uart_world(SAMPLE));
        }

        for bad in ["0", "-1", "\"5\""] {
            let req = format!(r#"{{"action":"serial_read","machine":"node0","max_bytes":{bad}}}"#);
            let err = call_world(&ws, &req, SandboxMode::Standard)
                .expect_err("invalid max_bytes rejected");
            assert!(
                err.to_string().contains("max_bytes") || err.to_string().contains("invalid"),
                "err={err}"
            );
        }

        let capped = call_world(
            &ws,
            &format!(r#"{{"action":"serial_read","machine":"node0","max_bytes":{CAP_SMALL}}}"#),
            SandboxMode::Standard,
        )
        .expect("serial_read ok");
        assert_eq!(capped["text"], "hello");
        assert_eq!(capped["len"], CAP_SMALL);
        assert_eq!(capped["truncated"], true);
        assert_eq!(capped["total_len"], SAMPLE.len());
        assert_eq!(capped["remaining_len"], SAMPLE.len() - CAP_SMALL);
        let decoded = decode_base64(capped["bytes_b64"].as_str().expect("b64")).expect("decode");
        assert_eq!(decoded, b"hello");

        let rest = call_world(
            &ws,
            &format!(r#"{{"action":"serial_read","machine":"node0","max_bytes":{CAP_LARGE}}}"#),
            SandboxMode::Standard,
        )
        .expect("rest read ok");
        assert_eq!(rest["text"], " world!");
        assert_eq!(rest["len"], SAMPLE.len() - CAP_SMALL);
        assert!(rest.get("truncated").is_none());

        let empty = call_world(
            &ws,
            &format!(r#"{{"action":"serial_read","machine":"node0","max_bytes":{CAP_LARGE}}}"#),
            SandboxMode::Standard,
        )
        .expect("empty read ok");
        assert_eq!(empty["len"], 0);
        assert!(empty.get("truncated").is_none());

        {
            let sess = ws.active_session();
            let mut inner = sess.lock().expect("lock");
            inner.world.runtime = Some(build_uart_world(SAMPLE));
        }
        let exact = call_world(
            &ws,
            &format!(
                r#"{{"action":"serial_read","machine":"node0","max_bytes":{}}}"#,
                SAMPLE.len()
            ),
            SandboxMode::Standard,
        )
        .expect("exact read ok");
        assert_eq!(exact["text"], "hello world!");
        assert_eq!(exact["len"], SAMPLE.len());
        assert!(exact.get("truncated").is_none());

        let mut srv = McpServer::new().with_profile(McpProfile::V2Compact);
        {
            let sess = srv.workspace_mut().active_session();
            let mut inner = sess.lock().expect("lock");
            inner.world.runtime = Some(build_uart_world(&vec![b'A'; BURST_LEN]));
        }
        let req = format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"world","arguments":{{"action":"serial_read","machine":"node0","max_bytes":{RPC_CAP}}}}}}}"#
        );
        let raw_resp = srv.handle_request_str(&req).expect("rpc");
        assert!(raw_resp.len() <= RPC_CAP, "resp={raw_resp}");
    }
}
