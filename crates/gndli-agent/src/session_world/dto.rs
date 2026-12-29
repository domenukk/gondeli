//! Strongly-typed DTO structs for [`crate::session_world`].

use gndli_system::{RunReport, SysExit, WorldRunReport, WorldStatus};
use serde::{Deserialize, Serialize};

/// Machine snapshot bookmark entry inside [`WorldBookmarksListDto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachineBookmarkDto {
    /// Bookmark name.
    pub name: String,
    /// Owning machine name.
    pub machine: String,
}

/// Cluster snapshot bookmark entry inside [`WorldBookmarksListDto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterBookmarkDto {
    /// Bookmark name.
    pub name: String,
    /// Owning machine name.
    pub machine: String,
    /// Owning cluster name.
    pub cluster: String,
}

/// Chip snapshot bookmark entry inside [`WorldBookmarksListDto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChipBookmarkDto {
    /// Bookmark name.
    pub name: String,
    /// Owning machine name.
    pub machine: String,
    /// Target numeric chip ID.
    pub chip: u16,
}

/// Deterministic listing of all stored world/machine/cluster/chip snapshot bookmarks.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldBookmarksListDto {
    /// Stored world-level bookmark names.
    pub world: Vec<String>,
    /// Stored machine-level bookmarks.
    pub machine: Vec<MachineBookmarkDto>,
    /// Stored cluster-level bookmarks.
    pub cluster: Vec<ClusterBookmarkDto>,
    /// Stored chip-level bookmarks.
    pub chip: Vec<ChipBookmarkDto>,
}

/// Combined world run/step report and post-step status.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorldStepReportDto {
    /// Execution run report.
    pub report: WorldRunReport,
    /// Updated world status.
    pub status: WorldStatus,
}

/// Combined single-machine isolated step report and post-step world status.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorldStepMachineDto {
    /// Isolated machine run report.
    pub report: RunReport,
    /// Updated world status.
    pub status: WorldStatus,
}

/// Combined single-chip isolated step outcome and world status.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorldStepChipDto {
    /// Single-chip execution exit reason.
    pub exit: SysExit,
    /// Updated world status.
    pub status: WorldStatus,
}

/// Summary returned after capturing a world snapshot bookmark or file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldSnapshotDto {
    /// Snapshot granularity (`"world"`).
    pub kind: String,
    /// Optional stored bookmark name.
    pub name: Option<String>,
    /// Optional output path written.
    pub path: Option<String>,
    /// Serialized byte count written to disk, if any.
    pub bytes: Option<usize>,
    /// Lowercase hex 256-bit world state digest.
    pub digest_hex: String,
}

/// Payload returned when draining UART TX bytes from a world `(machine, chip)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldSerialReadDto {
    /// Machine name.
    pub machine: String,
    /// Numeric chip ID.
    pub chip: u16,
    /// Lossy UTF-8 decoded UART text.
    pub text: String,
    /// Base64-encoded raw UART bytes.
    pub bytes_b64: String,
    /// Number of returned bytes.
    pub len: usize,
    /// Present and `true` when additional buffered UART bytes remain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncated: Option<bool>,
    /// Total buffered byte count (returned + remaining) when truncated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_len: Option<usize>,
    /// Remaining buffered byte count when truncated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_len: Option<usize>,
}

/// Per-machine summary inside [`WorldRunDto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldRunNodeDto {
    /// Machine node name.
    pub name: String,
    /// Board preset name.
    pub board: String,
    /// Retired instructions per chip ID.
    pub chip_insns: std::collections::BTreeMap<u16, u64>,
    /// Captured primary UART output.
    pub uart: String,
    /// Captured secondary coprocessor UART output, if any.
    pub coproc_uart: Option<String>,
    /// `true` iff this machine executed with zero stubbed/unmodeled fidelity hits.
    pub valid_for_memory_corruption_poc: bool,
}

/// Strongly-typed summary returned by [`crate::ProjectSession::world_run_dto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldRunDto {
    /// Stop reason label.
    pub exit: String,
    /// Scheduling quanta completed.
    pub quanta_executed: u64,
    /// Simulated virtual time in picoseconds.
    pub sim_time_ps: u128,
    /// Lowercase hex 256-bit world state digest at exit.
    pub state_digest: String,
    /// Whether deterministic TTD is supported on this world.
    pub ttd_supported: bool,
    /// `true` iff every node executed with zero stubbed/unmodeled fidelity hits.
    pub valid_for_memory_corruption_poc: bool,
    /// Ordered per-node execution summaries.
    pub nodes: Vec<WorldRunNodeDto>,
}
