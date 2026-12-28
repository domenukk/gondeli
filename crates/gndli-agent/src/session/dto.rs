//! Strongly-typed DTO structs for [`crate::session::ProjectSession`].

use serde::{Deserialize, Serialize};

/// Serialized ISA feature profile attached to [`ProjectInfoDto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IsaFeaturesDto {
    /// Raw ISA feature bitmask.
    pub bits: u32,
    /// Ordered human-readable feature names.
    pub names: Vec<String>,
    /// Canonical display string.
    pub display: String,
}

/// Entity counts attached to [`ProjectInfoDto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectCountsDto {
    /// Mapped memory segments.
    pub segments: usize,
    /// Seeded or discovered functions.
    pub functions: usize,
    /// Symbols in the program database.
    pub symbols: usize,
    /// Interned types.
    pub types: usize,
    /// Annotations and comments.
    pub annotations: usize,
    /// Relocations.
    pub relocations: usize,
    /// Indirect control-flow edges.
    pub indirect_edges: usize,
}

/// Emulation and full-system fidelity summary attached to [`ProjectInfoDto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectFidelityDto {
    /// Cumulative user-mode emulator fidelity hit count.
    pub emu_fidelity_hits: u64,
    /// Active full-system board preset name, if booted.
    pub sys_board: Option<String>,
    /// Whether the active full-system machine fidelity report is clean for memory-corruption PoCs.
    pub sys_valid_for_memory_corruption_poc: Option<bool>,
}

/// Loaded project payload inside [`ProjectInfoDto::Loaded`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadedProjectInfoDto {
    /// Always `true`.
    pub loaded: bool,
    /// Current committed `ProgramDb` revision sequence.
    pub revision: u64,
    /// Lowercase hex 256-bit revision digest.
    pub digest: String,
    /// Target architecture string.
    pub arch: String,
    /// Target endianness string.
    pub endian: String,
    /// ISA feature profile summary.
    pub isa_features: IsaFeaturesDto,
    /// Detected binary container format string.
    pub format: String,
    /// Base load address (hex), if recorded at load time.
    pub base_addr: Option<String>,
    /// Entry point addresses (hex).
    pub entry_points: Vec<String>,
    /// Whether an ISA is currently compiled/attached.
    pub isa_loaded: bool,
    /// Active SLEIGH language identifier, if loaded.
    pub language_id: Option<String>,
    /// Entity counts across the active revision.
    pub counts: ProjectCountsDto,
    /// Emulation and full-system fidelity disclosure.
    pub fidelity: ProjectFidelityDto,
    /// Cached CWE findings count for the active revision, if computed.
    pub cached_findings: Option<usize>,
    /// Whether a TTD recording is currently active.
    pub ttd_active: bool,
    /// Number of named CoW emulator snapshots stored.
    pub snapshots: usize,
}

/// Strongly-typed summary returned by [`crate::session::ProjectSession::project_info_dto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ProjectInfoDto {
    /// Session has no loaded binary yet.
    Unloaded {
        /// Always `false`.
        loaded: bool,
        /// Whether an ISA has been loaded independently.
        isa_loaded: bool,
        /// Active SLEIGH language identifier, if loaded.
        language_id: Option<String>,
    },
    /// Session has an active loaded `ProgramDb`.
    Loaded(Box<LoadedProjectInfoDto>),
}
