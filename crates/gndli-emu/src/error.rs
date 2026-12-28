//! Typed error and execution-exit definitions for `gndli-emu`.

use core::fmt;

use gndli_core::{AddrRange, Address, AddressSpaceId, ProgramError};
use gndli_lift::LiftError;
use gndli_sleigh::{SleighError, UserOpId};
use serde::{Deserialize, Serialize};

/// Specific reason a guest memory access failed inside [`crate::SoftMmu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MemFaultKind {
    /// Target address is not backed by a mapped page.
    Unmapped,
    /// Page lacks `READ` permission.
    NoRead,
    /// Page lacks `WRITE` permission.
    NoWrite,
    /// Page lacks `EXEC` permission.
    NoExec,
    /// Read touched an uninitialized byte while `check_uninit` (MSan-lite) was enabled.
    Uninitialized,
    /// Mapping or protection change violated strict `W^X` policy.
    WxViolation,
    /// Address arithmetic or word-size scaling overflowed `u64`.
    AddressOverflow,
    /// Access violated required alignment.
    Misaligned,
    /// Target address space is invalid or not backed by memory (e.g. `Constant`).
    InvalidSpace,
    /// Access size was invalid (e.g. zero-length integer read/write).
    InvalidSize,
    /// Guest MMU/translator rejected the access due to page permissions (e.g. RO write, NX).
    PermissionDenied,
    /// MTE-lite pointer tag did not match the target 16-byte allocation granule tag.
    TagMismatch,
}

impl fmt::Display for MemFaultKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Unmapped => "unmapped",
            Self::NoRead => "no_read",
            Self::NoWrite => "no_write",
            Self::NoExec => "no_exec",
            Self::Uninitialized => "uninitialized",
            Self::WxViolation => "wx_violation",
            Self::AddressOverflow => "address_overflow",
            Self::Misaligned => "misaligned",
            Self::InvalidSpace => "invalid_space",
            Self::InvalidSize => "invalid_size",
            Self::PermissionDenied => "permission_denied",
            Self::TagMismatch => "tag_mismatch",
        };
        f.write_str(label)
    }
}

/// Failure returned directly by [`crate::SoftMmu`] access helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error, Serialize, Deserialize)]
pub enum MemAccessFault {
    /// Architectural or policy memory fault.
    #[error("memory fault ({kind}) at {addr}")]
    Fault {
        /// Faulting guest address.
        addr: Address,
        /// Fault classification.
        kind: MemFaultKind,
    },
    /// Access hit a byte marked `READ_WATCH` or `WRITE_WATCH`.
    #[error("watchpoint ({}) at {addr}", if *.is_write { "write" } else { "read" })]
    Watchpoint {
        /// Watched guest address.
        addr: Address,
        /// `true` for a write watchpoint, `false` for a read watchpoint.
        is_write: bool,
    },
}

impl MemAccessFault {
    /// Convert this memory access failure into an [`EmuExit`].
    #[must_use]
    pub const fn into_emu_exit(self) -> EmuExit {
        match self {
            Self::Fault { addr, kind } => EmuExit::MemFault { addr, kind },
            Self::Watchpoint { addr, is_write } => EmuExit::Watchpoint { addr, is_write },
        }
    }
}

/// Sanitizer violation category reported by [`EmuExit::SanitizerTrap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SanitizerKind {
    /// MSan-lite read of an uninitialized byte.
    MsanUninit,
    /// ASan-lite access inside a heap redzone.
    AsanOutOfBounds,
    /// ASan-lite access inside a freed/quarantined heap allocation.
    AsanUseAfterFree,
    /// ASan-lite duplicate free of an already freed allocation.
    AsanDoubleFree,
    /// ASan-lite free of a pointer not corresponding to a live allocation.
    AsanInvalidFree,
    /// Shadow call stack return address mismatch (potential ROP/stack smash).
    ShadowStackMismatch,
    /// Return executed when the shadow call stack was empty.
    ShadowStackUnderflow,
    /// Call exceeded configured maximum shadow call stack depth.
    ShadowStackOverflow,
    /// MTE-lite pointer tag did not match the allocation granule tag.
    TagMismatch,
}

impl fmt::Display for SanitizerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::MsanUninit => "msan_uninit",
            Self::AsanOutOfBounds => "asan_oob",
            Self::AsanUseAfterFree => "asan_uaf",
            Self::AsanDoubleFree => "asan_double_free",
            Self::AsanInvalidFree => "asan_invalid_free",
            Self::ShadowStackMismatch => "shadow_stack_mismatch",
            Self::ShadowStackUnderflow => "shadow_stack_underflow",
            Self::ShadowStackOverflow => "shadow_stack_overflow",
            Self::TagMismatch => "tag_mismatch",
        };
        f.write_str(label)
    }
}

/// Deterministic reason a call to [`crate::Emulator::step_insn`] or
/// [`crate::Emulator::run`] returned control to the host.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EmuExit {
    /// Guest executed a halt instruction (e.g. `HLT`) or was explicitly halted.
    Halted,
    /// Requested instruction/iteration step budget completed normally.
    StepLimit,
    /// Guest hit a registered breakpoint address or software trap instruction.
    Breakpoint(Address),
    /// Guest executed a `CALLOTHER` userop without an implemented handler.
    UnmodeledOp {
        /// Resolved SLEIGH userop identifier.
        user_op: UserOpId,
        /// Human-readable userop name (or fallback identifier).
        name: String,
        /// Guest instruction address containing the userop.
        addr: Address,
    },
    /// Guest memory access failed (instruction state was rolled back).
    MemFault {
        /// Faulting guest address.
        addr: Address,
        /// Fault classification.
        kind: MemFaultKind,
    },
    /// Guest mutated a byte marked `IN_CODE_CACHE` while `stop_on_smc` was enabled.
    SelfModifyingCode {
        /// Modified address range.
        range: AddrRange,
    },
    /// Instruction fetch/decode failed at `addr`.
    DecodeError {
        /// Failing instruction address.
        addr: Address,
        /// Human-readable diagnostic.
        msg: String,
    },
    /// Integer division or remainder by zero, or signed `INT_MIN / -1` overflow.
    DivideByZero {
        /// Faulting instruction address.
        addr: Address,
    },
    /// Inline sanitizer detected a memory-safety or CFI violation.
    SanitizerTrap {
        /// Violation category.
        kind: SanitizerKind,
        /// Relevant guest address (access address or instruction PC).
        addr: Address,
        /// Human-readable diagnostic.
        detail: String,
    },
    /// Guest access triggered a byte-granular read or write watchpoint.
    Watchpoint {
        /// Watched guest address.
        addr: Address,
        /// `true` for a write watchpoint, `false` for a read watchpoint.
        is_write: bool,
    },
    /// Guest exited cleanly via a user-mode `exit`/`exit_group` syscall.
    SyscallExit(i32),
    /// Host callback or overlay handler aborted execution with a diagnostic.
    HostTrap(String),
}

impl fmt::Display for EmuExit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Halted => f.write_str("halted"),
            Self::StepLimit => f.write_str("step_limit"),
            Self::Breakpoint(addr) => write!(f, "breakpoint at {addr}"),
            Self::UnmodeledOp {
                user_op,
                name,
                addr,
            } => write!(f, "unmodeled userop `{name}` ({user_op}) at {addr}"),
            Self::MemFault { addr, kind } => write!(f, "memory fault ({kind}) at {addr}"),
            Self::SelfModifyingCode { range } => write!(f, "self-modifying code in {range}"),
            Self::DecodeError { addr, msg } => write!(f, "decode error at {addr}: {msg}"),
            Self::DivideByZero { addr } => write!(f, "divide by zero at {addr}"),
            Self::SanitizerTrap { kind, addr, detail } => {
                write!(f, "sanitizer trap ({kind}) at {addr}: {detail}")
            }
            Self::Watchpoint { addr, is_write } => write!(
                f,
                "{} watchpoint at {addr}",
                if *is_write { "write" } else { "read" }
            ),
            Self::SyscallExit(code) => write!(f, "syscall exit ({code})"),
            Self::HostTrap(msg) => write!(f, "host trap: {msg}"),
        }
    }
}

/// Configuration, setup, serialization, and TTD errors for `gndli-emu`.
#[derive(Debug, thiserror::Error)]
pub enum EmuError {
    /// Underlying SLEIGH error.
    #[error("sleigh error: {0}")]
    Sleigh(#[from] SleighError),
    /// Underlying lifter error.
    #[error("lift error: {0}")]
    Lift(#[from] LiftError),
    /// Underlying `ProgramDb` error.
    #[error("program db error: {0}")]
    Program(#[from] ProgramError),
    /// SoftMMU access failure during host setup.
    #[error("memory error: {0}")]
    Memory(#[from] MemAccessFault),
    /// Named register was not found in the active ISA.
    #[error("unknown register `{0}`")]
    UnknownRegister(String),
    /// Unknown address space identifier.
    #[error("unknown address space {0}")]
    UnknownSpace(AddressSpaceId),
    /// Value width outside `1..=64` bytes (or unsupported for the operation).
    #[error("invalid value width {width} byte(s): {reason}")]
    InvalidWidth {
        /// Requested width in bytes.
        width: usize,
        /// Explanation.
        reason: String,
    },
    /// Invalid emulator or SoftMMU configuration parameter.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    /// Unsupported floating-point opcode or width.
    #[error("unsupported floating-point operation: {0}")]
    UnsupportedFloatOp(String),
    /// Time-travel log failed magic, version, framing, or BLAKE3 integrity verification.
    #[error("corrupt TTD log: {0}")]
    TtdCorrupt(String),
    /// Requested TTD cursor is outside the recorded execution range.
    #[error("TTD cursor out of range: {0}")]
    TtdCursorOutOfRange(String),
    /// TTD replay diverged from recorded execution or non-deterministic event log.
    #[error("TTD replay mismatch: {0}")]
    TtdReplayMismatch(String),
    /// Snapshot serialization or deserialization failure.
    #[error("codec error: {0}")]
    Codec(String),
    /// Host filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
