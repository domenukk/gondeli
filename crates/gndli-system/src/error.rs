//! Typed errors and deterministic execution-exit reasons for `gndli-system`.

#![forbid(unsafe_code)]

use core::fmt;

use gndli_core::Address;
use gndli_emu::{EmuError, EmuExit};
use gndli_jit::JitError;
use serde::{Deserialize, Serialize};

use crate::bus::BusError;
use crate::time::ChipId;
use crate::trust::{InitiatorId, SecurityState};

/// Deterministic reason a [`crate::Machine`] or [`crate::Chip`] execution stopped.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SysExit {
    /// Every chip in the machine has halted (or the stepped chip halted).
    Halted,
    /// The requested virtual-time quantum or instruction budget completed normally.
    QuantumLimit,
    /// The machine is paused (or all non-halted chips are paused).
    Paused,
    /// A chip hit a registered software/hardware breakpoint.
    Breakpoint {
        /// Chip that encountered the breakpoint.
        chip: ChipId,
        /// Guest program counter of the breakpoint.
        addr: Address,
    },
    /// Guest accessed an unmodeled peripheral or `CALLOTHER` without a stub override.
    UnmodeledAccess {
        /// Chip that performed the access.
        chip: ChipId,
        /// Physical address (or instruction address for userops).
        addr: u64,
        /// Access size in bytes (`0` for non-memory userops).
        size: u32,
        /// Component or userop name.
        component: String,
    },
    /// Bus routing, decoding, or peripheral error (unmapped address, overflow, device fault).
    BusFault {
        /// Chip that issued the failing transaction.
        chip: ChipId,
        /// Physical address of the failing transaction.
        addr: u64,
        /// Human-readable fault reason.
        reason: String,
    },
    /// Security boundary, bus firewall, TrustZone, SAU, PMP, or SMM violation.
    TrustViolation {
        /// Chip that originated the access.
        chip: ChipId,
        /// Physical address of the rejected transaction.
        addr: u64,
        /// Bus initiator identity.
        initiator: InitiatorId,
        /// Security state of the rejected transaction.
        security: SecurityState,
        /// Human-readable violation detail.
        reason: String,
    },
    /// IOMMU (`SmmuV3`) rejected a DMA translation or access.
    IommuFault {
        /// Originating DMA stream identifier.
        stream_id: u32,
        /// Faulting I/O virtual address.
        iova: u64,
        /// Human-readable fault detail.
        reason: String,
    },
    /// Underlying [`gndli_emu::Emulator`] stopped with a non-bus exit.
    EmuExit {
        /// Chip whose emulator exited.
        chip: ChipId,
        /// Raw emulator exit.
        exit: EmuExit,
    },
    /// Host trap (e.g., unhandled `SMC`/`HVC`, explicit abort, or plugin panic).
    HostTrap {
        /// Chip associated with the trap (if any).
        chip: Option<ChipId>,
        /// Diagnostic message.
        reason: String,
    },
}

impl fmt::Display for SysExit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Halted => f.write_str("halted"),
            Self::QuantumLimit => f.write_str("quantum_limit"),
            Self::Paused => f.write_str("paused"),
            Self::Breakpoint { chip, addr } => write!(f, "breakpoint on {chip} at {addr}"),
            Self::UnmodeledAccess {
                chip,
                addr,
                size,
                component,
            } => write!(
                f,
                "unmodeled access on {chip} to `{component}` at {addr:#x} ({size}B)"
            ),
            Self::BusFault { chip, addr, reason } => {
                write!(f, "bus fault on {chip} at {addr:#x}: {reason}")
            }
            Self::TrustViolation {
                chip,
                addr,
                initiator,
                security,
                reason,
            } => write!(
                f,
                "trust violation on {chip} at {addr:#x} (initiator={initiator}, state={security}): {reason}"
            ),
            Self::IommuFault {
                stream_id,
                iova,
                reason,
            } => write!(
                f,
                "IOMMU fault on stream {stream_id} at IOVA {iova:#x}: {reason}"
            ),
            Self::EmuExit { chip, exit } => write!(f, "emulator exit on {chip}: {exit}"),
            Self::HostTrap { chip, reason } => match chip {
                Some(id) => write!(f, "host trap on {id}: {reason}"),
                None => write!(f, "host trap: {reason}"),
            },
        }
    }
}

/// Configuration, orchestration, plugin, snapshot, and debugger errors for `gndli-system`.
#[derive(Debug, thiserror::Error)]
pub enum SysError {
    /// Underlying bus or peripheral error.
    #[error("bus error: {0}")]
    Bus(#[from] BusError),
    /// Underlying emulator error.
    #[error("emulator error: {0}")]
    Emu(#[from] EmuError),
    /// Underlying JIT engine error.
    #[error("jit error: {0}")]
    Jit(#[from] JitError),
    /// Invalid configuration or argument.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    /// Attempted to register a chip with a duplicate [`ChipId`].
    #[error("duplicate chip id {0}")]
    DuplicateChip(ChipId),
    /// Referenced an unknown [`ChipId`].
    #[error("unknown chip id {0}")]
    UnknownChip(ChipId),
    /// Referenced an unknown SMMU identifier.
    #[error("unknown SMMU `{0}`")]
    UnknownSmmu(String),
    /// Machine entered a poisoned state after a partial or failed `restore()`.
    #[error("machine is poisoned: {0} (call reset() or a clean restore() to recover)")]
    Poisoned(String),
    /// Snapshot serialization, deserialization, or compatibility error.
    #[error("snapshot error: {0}")]
    Snapshot(String),
    /// Dynamic or static `GndliPluginV1` ABI validation or load error.
    #[error("plugin error: {0}")]
    Plugin(String),
    /// GDB RSP framing, transport, or command error.
    #[error("gdb error: {0}")]
    Gdb(String),
    /// Fuzzing bridge error.
    #[error("fuzz error: {0}")]
    Fuzz(String),
    /// Standard I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
