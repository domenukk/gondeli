//! Error types and exit-code mapping for `gndli-cli`.

use thiserror::Error;

/// Process exit code returned when a command succeeds.
pub const EXIT_OK: i32 = 0;

/// Process exit code returned on a runtime, I/O, or analysis failure.
pub const EXIT_RUNTIME: i32 = 1;

/// Process exit code returned on invalid CLI arguments or invocation.
pub const EXIT_USAGE: i32 = 2;

/// Typed errors produced by `gndli-cli` parsing, commands, and embedded servers.
#[derive(Debug, Error)]
pub enum CliError {
    /// Invalid command-line arguments, flags, or usage.
    #[error("usage error: {0}")]
    Usage(String),

    /// Filesystem, socket, or stdio I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Binary container loading failure.
    #[error("loader error: {0}")]
    Loader(#[from] gndli_loader::LoaderError),

    /// Core `ProgramDb` or WAL error.
    #[error("program error: {0}")]
    Program(#[from] gndli_core::ProgramError),

    /// Agent session, analysis, or MCP server error.
    #[error("agent error: {0}")]
    Agent(#[from] gndli_agent::AgentError),

    /// General runtime or protocol error.
    #[error("{0}")]
    Runtime(String),

    /// Guest program terminated with a non-zero exit status (propagated silently without error text).
    #[error("guest exited with status {0}")]
    ExitCode(i32),
}

impl CliError {
    /// Construct a [`CliError::Usage`] value.
    #[must_use]
    pub fn usage(msg: impl Into<String>) -> Self {
        Self::Usage(msg.into())
    }

    /// Construct a [`CliError::Runtime`] value.
    #[must_use]
    pub fn runtime(msg: impl Into<String>) -> Self {
        Self::Runtime(msg.into())
    }

    /// Map this error to the canonical CLI process exit code (`2` for usage, `1` for runtime).
    #[must_use]
    pub const fn exit_code(&self) -> i32 {
        match self {
            Self::Usage(_) => EXIT_USAGE,
            Self::ExitCode(code) => *code,
            Self::Io(_)
            | Self::Json(_)
            | Self::Loader(_)
            | Self::Program(_)
            | Self::Agent(_)
            | Self::Runtime(_) => EXIT_RUNTIME,
        }
    }

    /// Return a stable lowercase category tag for structured JSON error output.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Usage(_) => "usage",
            Self::Io(_) => "io",
            Self::Json(_) => "json",
            Self::Loader(_) => "loader",
            Self::Program(_) => "program",
            Self::Agent(_) => "agent",
            Self::Runtime(_) => "runtime",
            Self::ExitCode(_) => "exit_code",
        }
    }
}
