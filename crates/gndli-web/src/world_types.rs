//! Strongly-typed JSON RPC request and response DTOs for multi-machine (`world_*`) endpoints.

#![forbid(unsafe_code)]

use gndli_system::{NetLinkProfile, WorldRunReport, WorldSpec, WorldStatus};
use serde::{Deserialize, Deserializer, Serialize};

use crate::rpc_types::{AddrInput, U128Input};

/// Chip selector accepting either a numeric chip ID or a chip name string.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum ChipSelector {
    Id(u64),
    Name(String),
}

/// Inline or text-encoded `spec` field accepted by `world_from_spec`.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum WorldSpecField {
    Text(String),
    Inline(Box<WorldSpec>),
}

/// Request parameters for `world_from_spec`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WorldFromSpecParams {
    #[serde(default)]
    pub(crate) toml: Option<String>,
    #[serde(default)]
    pub(crate) json: Option<String>,
    #[serde(default)]
    pub(crate) text: Option<String>,
    #[serde(default)]
    pub(crate) spec: Option<WorldSpecField>,
}

/// Response returned by `world_from_spec`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldActiveStatusResponse {
    pub(crate) active: bool,
    pub(crate) status: WorldStatus,
}

/// Response returned by `world_status`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldStatusResponse {
    pub(crate) active: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) stopped: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) status: Option<WorldStatus>,
}

/// Response returned by `world_start` and `world_stop`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldToggleResponse {
    pub(crate) active: bool,
    pub(crate) stopped: bool,
    pub(crate) status: WorldStatus,
}

/// Response returned by `world_reset`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldResetResponse {
    pub(crate) reset: bool,
    pub(crate) active: bool,
    pub(crate) status: WorldStatus,
}

/// Response returned by `world_destroy`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldDestroyResponse {
    pub(crate) destroyed: bool,
    pub(crate) active: bool,
}

/// Request parameters for `world_run_quanta` and `world_step_world`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WorldQuantaParams {
    #[serde(default)]
    pub(crate) quanta: Option<u64>,
}

/// Response returned by `world_run_quanta` and `world_step_world`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldRunResponse {
    pub(crate) exit: String,
    pub(crate) stopped: bool,
    pub(crate) report: WorldRunReport,
    pub(crate) status: WorldStatus,
}

/// Request parameters for `world_step_machine`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WorldStepMachineParams {
    #[serde(default)]
    pub(crate) machine: Option<String>,
    #[serde(default)]
    pub(crate) quanta: Option<u64>,
}

/// Response returned by `world_step_machine`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldStepMachineResponse {
    pub(crate) machine: String,
    pub(crate) exit: String,
    pub(crate) halted: bool,
    pub(crate) status: WorldStatus,
}

/// Request parameters for `world_step_chip`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WorldStepChipParams {
    #[serde(default)]
    pub(crate) machine: Option<String>,
    #[serde(default)]
    pub(crate) chip: Option<ChipSelector>,
    #[serde(default)]
    pub(crate) insns: Option<u64>,
    #[serde(default)]
    pub(crate) count: Option<u64>,
}

/// Response returned by `world_step_chip`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldStepChipResponse {
    pub(crate) machine: String,
    pub(crate) chip: u16,
    pub(crate) insns: u64,
    pub(crate) exit: String,
    pub(crate) status: WorldStatus,
}

/// Request parameters for `world_pause_machine` and `world_resume_machine`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WorldMachineParams {
    #[serde(default)]
    pub(crate) machine: Option<String>,
}

/// Request parameters for `world_pause_cluster` and `world_resume_cluster`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WorldClusterParams {
    #[serde(default)]
    pub(crate) machine: Option<String>,
    #[serde(default)]
    pub(crate) cluster: Option<String>,
}

/// Request parameters for `world_pause_chip`, `world_resume_chip`, `world_serial_drain`, and
/// `world_frame`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WorldChipParams {
    #[serde(default)]
    pub(crate) machine: Option<String>,
    #[serde(default)]
    pub(crate) chip: Option<ChipSelector>,
}

/// Wrapper response returning only `status` (used by pause/resume/link-profile endpoints).
#[derive(Debug, Serialize)]
pub(crate) struct WorldOnlyStatusResponse {
    pub(crate) status: WorldStatus,
}

/// Deserialize a tri-state optional `u64`: omitted -> `None`, `null` -> `Some(None)`, `n` -> `Some(Some(n))`.
fn deserialize_tristate_u64<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Option<u64>>, D::Error> {
    Option::<u64>::deserialize(deserializer).map(Some)
}

/// Request parameters for `world_set_link_profile`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WorldSetLinkProfileParams {
    #[serde(default)]
    pub(crate) switch: Option<String>,
    #[serde(default)]
    pub(crate) port: Option<u64>,
    #[serde(default)]
    pub(crate) profile: Option<NetLinkProfile>,
    #[serde(default)]
    pub(crate) latency_ps: Option<U128Input>,
    #[serde(default)]
    pub(crate) jitter_ps: Option<U128Input>,
    #[serde(default)]
    pub(crate) drop_bps: Option<u64>,
    #[serde(default)]
    pub(crate) corrupt_bps: Option<u64>,
    #[serde(default)]
    pub(crate) duplicate_bps: Option<u64>,
    #[serde(default)]
    pub(crate) partitioned: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_tristate_u64")]
    pub(crate) vlan_id: Option<Option<u64>>,
}

/// Request parameters for `world_snapshot` and `world_restore`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WorldBookmarkNameParams {
    #[serde(default)]
    pub(crate) name: Option<String>,
}

/// Response returned by `world_snapshot`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldSnapshotResponse {
    pub(crate) name: String,
    pub(crate) scope: &'static str,
    pub(crate) total_bookmarks: usize,
}

/// Response returned by `world_restore`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldRestoreResponse {
    pub(crate) name: String,
    pub(crate) restored: bool,
    pub(crate) status: WorldStatus,
}

/// Machine snapshot bookmark descriptor in `world_list_snapshots`.
#[derive(Debug, Serialize)]
pub(crate) struct MachineBookmarkSummary {
    pub(crate) name: String,
    pub(crate) machine: String,
}

/// Cluster snapshot bookmark descriptor in `world_list_snapshots`.
#[derive(Debug, Serialize)]
pub(crate) struct ClusterBookmarkSummary {
    pub(crate) name: String,
    pub(crate) machine: String,
    pub(crate) cluster: String,
}

/// Chip snapshot bookmark descriptor in `world_list_snapshots`.
#[derive(Debug, Serialize)]
pub(crate) struct ChipBookmarkSummary {
    pub(crate) name: String,
    pub(crate) machine: String,
    pub(crate) chip: u16,
}

/// Response returned by `world_list_snapshots`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldListSnapshotsResponse {
    pub(crate) world: Vec<String>,
    pub(crate) machine: Vec<MachineBookmarkSummary>,
    pub(crate) cluster: Vec<ClusterBookmarkSummary>,
    pub(crate) chip: Vec<ChipBookmarkSummary>,
    pub(crate) total: usize,
    pub(crate) max: usize,
}

/// Request parameters for `world_snapshot_machine` and `world_restore_machine`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WorldMachineBookmarkParams {
    #[serde(default)]
    pub(crate) name: Option<String>,
    #[serde(default)]
    pub(crate) machine: Option<String>,
}

/// Response returned by `world_snapshot_machine`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldSnapshotMachineResponse {
    pub(crate) name: String,
    pub(crate) scope: &'static str,
    pub(crate) machine: String,
}

/// Response returned by `world_restore_machine`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldRestoreMachineResponse {
    pub(crate) name: String,
    pub(crate) machine: String,
    pub(crate) status: WorldStatus,
}

/// Request parameters for `world_snapshot_cluster` and `world_restore_cluster`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WorldClusterBookmarkParams {
    #[serde(default)]
    pub(crate) name: Option<String>,
    #[serde(default)]
    pub(crate) machine: Option<String>,
    #[serde(default)]
    pub(crate) cluster: Option<String>,
}

/// Response returned by `world_snapshot_cluster`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldSnapshotClusterResponse {
    pub(crate) name: String,
    pub(crate) scope: &'static str,
    pub(crate) machine: String,
    pub(crate) cluster: String,
}

/// Response returned by `world_restore_cluster`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldRestoreClusterResponse {
    pub(crate) name: String,
    pub(crate) machine: String,
    pub(crate) cluster: String,
    pub(crate) status: WorldStatus,
}

/// Request parameters for `world_snapshot_chip` and `world_restore_chip`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WorldChipBookmarkParams {
    #[serde(default)]
    pub(crate) name: Option<String>,
    #[serde(default)]
    pub(crate) machine: Option<String>,
    #[serde(default)]
    pub(crate) chip: Option<ChipSelector>,
}

/// Response returned by `world_snapshot_chip`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldSnapshotChipResponse {
    pub(crate) name: String,
    pub(crate) scope: &'static str,
    pub(crate) machine: String,
    pub(crate) chip: u16,
}

/// Response returned by `world_restore_chip`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldRestoreChipResponse {
    pub(crate) name: String,
    pub(crate) machine: String,
    pub(crate) chip: u16,
    pub(crate) status: WorldStatus,
}

/// Request parameters for `world_snapshot_export`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WorldSnapshotExportParams {
    #[serde(default)]
    pub(crate) name: Option<String>,
    #[serde(default)]
    pub(crate) hex: Option<bool>,
}

/// Response returned by `world_snapshot_export`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldSnapshotExportResponse {
    pub(crate) name: String,
    pub(crate) bytes: usize,
    pub(crate) blob_ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) bytes_hex: Option<String>,
}

/// Request parameters for `world_snapshot_import`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WorldSnapshotImportParams {
    #[serde(default)]
    pub(crate) name: Option<String>,
    #[serde(default)]
    pub(crate) bytes_hex: Option<String>,
    #[serde(default)]
    pub(crate) hex: Option<String>,
    #[serde(default)]
    pub(crate) restore: Option<bool>,
}

/// Response returned by `world_snapshot_import`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldSnapshotImportResponse {
    pub(crate) name: String,
    pub(crate) bytes: usize,
    pub(crate) restored: bool,
}

/// Response returned by `world_serial_drain`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldSerialDrainResponse {
    pub(crate) machine: String,
    pub(crate) chip: u16,
    pub(crate) len: usize,
    pub(crate) bytes_hex: String,
    pub(crate) text: String,
}

/// Request parameters for `world_serial_write`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WorldSerialWriteParams {
    #[serde(default)]
    pub(crate) machine: Option<String>,
    #[serde(default)]
    pub(crate) chip: Option<ChipSelector>,
    #[serde(default)]
    pub(crate) hex: Option<String>,
    #[serde(default)]
    pub(crate) text: Option<String>,
}

/// Response returned by `world_serial_write`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldSerialWriteResponse {
    pub(crate) machine: String,
    pub(crate) chip: u16,
    pub(crate) written: usize,
}

/// Response returned by `world_frame`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldFrameResponse {
    pub(crate) frame_ready: bool,
    pub(crate) blob_ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) height: Option<u32>,
    pub(crate) bytes: usize,
}

/// Request parameters for `world_load_chip_image`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct WorldLoadChipImageParams {
    #[serde(default)]
    pub(crate) machine: Option<String>,
    #[serde(default)]
    pub(crate) chip: Option<ChipSelector>,
    #[serde(default)]
    pub(crate) load_addr: Option<AddrInput>,
    #[serde(default)]
    pub(crate) addr: Option<AddrInput>,
    #[serde(default)]
    pub(crate) bytes_hex: Option<String>,
    #[serde(default)]
    pub(crate) hex: Option<String>,
    #[serde(default)]
    pub(crate) entry: Option<AddrInput>,
    #[serde(default)]
    pub(crate) set_pc: Option<bool>,
}

/// Response returned by `world_load_chip_image`.
#[derive(Debug, Serialize)]
pub(crate) struct WorldLoadChipImageResponse {
    pub(crate) machine: String,
    pub(crate) chip: u16,
    pub(crate) load_addr: String,
    pub(crate) bytes: usize,
}
