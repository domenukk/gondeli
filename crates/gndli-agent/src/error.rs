//! Typed errors returned by `gndli-agent` sessions, autonomous helpers, and MCP dispatch.

use thiserror::Error;

/// Canonical error type for all `gndli-agent` operations.
#[derive(Debug, Error)]
pub enum AgentError {
    /// Operation requires a loaded program database, but none is active.
    #[error("no project loaded; call load_binary first")]
    NoProjectLoaded,

    /// Operation requires a compiled ISA decoder, and none could be resolved.
    #[error("no compiled ISA loaded: {0}")]
    NoIsaLoaded(String),

    /// Requested session, function, symbol, snapshot, or resource was not found.
    #[error("{kind} not found: {id}")]
    NotFound {
        /// Entity category (e.g., `"function"`, `"session"`, `"snapshot"`).
        kind: &'static str,
        /// Caller-supplied identifier.
        id: String,
    },

    /// Caller supplied an invalid or missing parameter.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Hexadecimal string could not be decoded.
    #[error("invalid hex input: {0}")]
    InvalidHex(String),

    /// Base64 string could not be decoded.
    #[error("invalid base64 input: {0}")]
    InvalidBase64(String),

    /// Address string could not be parsed.
    #[error("invalid address `{0}`")]
    InvalidAddress(String),

    /// Type specification string or object is malformed.
    #[error("invalid type spec: {0}")]
    InvalidTypeSpec(String),

    /// Anti-gaming guard rejected assigning `void *` to a dereferenced pointer.
    #[error(
        "synthetic void* dereference rejected on {target} ({subject}) at offset {offset}: {detail}"
    )]
    SyntheticVoidPtrDeref {
        /// Function or symbol identifier.
        target: String,
        /// Parameter index, stack slot, or symbol name.
        subject: String,
        /// Constant byte offset where dereference occurs.
        offset: i64,
        /// Detailed diagnostic citing the offending load/store.
        detail: String,
    },

    /// Atomic `batch_mutate` failed on operation `index` and rolled back completely.
    #[error("batch_mutate rolled back at op {index}: {reason}")]
    BatchRollback {
        /// Zero-based index of the failing operation.
        index: usize,
        /// Failure cause that triggered rollback.
        reason: String,
    },

    /// Incoming NDJSON RPC frame exceeded the configured byte ceiling.
    #[error("request line exceeds maximum size of {max_bytes} bytes")]
    LineTooLarge {
        /// Maximum permitted line length in bytes.
        max_bytes: usize,
    },

    /// Internal mutex was poisoned by a panic on another thread.
    #[error("internal session lock poisoned: {0}")]
    LockPoisoned(String),

    /// Requested full-system board preset is not recognized.
    #[error(
        "unsupported board `{0}` (expected aarch64_virt|arm_virt|riscv64_virt|cortex_m33_tz|dual_chip_soc|x86_64_pc)"
    )]
    UnsupportedBoard(String),

    /// Wavefront claim token is unknown, expired, or already completed.
    #[error("invalid or expired claim token `{0}`")]
    InvalidClaim(String),

    /// Emulator operation requested before an emulator instance was initialized.
    #[error("no active emulator instance; call emu_run first")]
    NoEmulator,

    /// TTD seek/reverse operation requested without an active TTD recording.
    #[error("no active TTD session; call emu_run with record_ttd=true first")]
    NoTtdSession,

    /// Requested operation is unsupported on the current compilation target (e.g. `wasm32`).
    #[error("unsupported operation: {0}")]
    Unsupported(String),

    /// Host filesystem or stream I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Underlying `gndli-core` database error.
    #[error("core error: {0}")]
    Core(#[from] gndli_core::ProgramError),

    /// Underlying `gndli-loader` error.
    #[error("loader error: {0}")]
    Loader(#[from] gndli_loader::LoaderError),

    /// Underlying `gndli-sleigh` error.
    #[error("sleigh error: {0}")]
    Sleigh(#[from] gndli_sleigh::SleighError),

    /// Underlying `gndli-lift` error.
    #[error("lift error: {0}")]
    Lift(#[from] gndli_lift::LiftError),

    /// Underlying `gndli-ir` error.
    #[error("ir error: {0}")]
    Ir(#[from] gndli_ir::IrError),

    /// Underlying `gndli-decomp` error.
    #[error("decomp error: {0}")]
    Decomp(#[from] gndli_decomp::DecompError),

    /// Underlying `gndli-emu` error.
    #[error("emu error: {0}")]
    Emu(#[from] gndli_emu::EmuError),

    /// Underlying `gndli-system` error.
    #[error("sys error: {0}")]
    Sys(#[from] gndli_system::SysError),

    /// Underlying `gndli-query` error.
    #[error("query error: {0}")]
    Query(#[from] gndli_query::QueryError),
}

impl AgentError {
    /// Return a short, stable machine-readable error code string.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::NoProjectLoaded => "no_project_loaded",
            Self::NoIsaLoaded(_) => "no_isa_loaded",
            Self::NotFound { .. } => "not_found",
            Self::InvalidArgument(msg) if is_sandbox_violation_bytes(msg.as_bytes()) => {
                "sandbox_violation"
            }
            Self::InvalidArgument(_) => "invalid_argument",
            Self::InvalidHex(_) => "invalid_hex",
            Self::InvalidBase64(_) => "invalid_base64",
            Self::InvalidAddress(_) => "invalid_address",
            Self::InvalidTypeSpec(_) => "invalid_type_spec",
            Self::SyntheticVoidPtrDeref { .. } => "synthetic_void_ptr_deref",
            Self::BatchRollback { .. } => "batch_rollback",
            Self::LineTooLarge { .. } => "line_too_large",
            Self::LockPoisoned(_) => "lock_poisoned",
            Self::UnsupportedBoard(_) => "unsupported_board",
            Self::InvalidClaim(_) => "invalid_claim",
            Self::NoEmulator => "no_emulator",
            Self::NoTtdSession => "no_ttd_session",
            Self::Unsupported(_) => "unsupported",
            Self::Io(_) => "io_error",
            Self::Json(_) => "json_error",
            Self::Core(gndli_core::ProgramError::PolicyDenied(_)) => "policy_denied",
            Self::Core(_) => "core_error",
            Self::Loader(_) => "loader_error",
            Self::Sleigh(_) => "sleigh_error",
            Self::Lift(_) => "lift_error",
            Self::Ir(_) => "ir_error",
            Self::Decomp(_) => "decomp_error",
            Self::Emu(_) => "emu_error",
            Self::Sys(gndli_system::SysError::Jit(_)) => "jit_error",
            Self::Sys(_) => "sys_error",
            Self::Query(_) => "query_error",
        }
    }

    /// Return a short, actionable recovery hint suitable for MCP JSON error payloads
    /// (defaults to [`crate::McpProfile::V2Compact`] tool naming).
    #[must_use]
    pub fn hint(&self) -> Option<String> {
        self.hint_for_profile(crate::mcp_v2::McpProfile::V2Compact)
    }

    /// Return a short, actionable recovery hint tailored to `profile`, covering every
    /// [`AgentError`] variant exhaustively.
    #[must_use]
    pub fn hint_for_profile(&self, profile: crate::mcp_v2::McpProfile) -> Option<String> {
        use crate::mcp_v2::McpProfile;
        let msg = match self {
            Self::NoProjectLoaded => match profile {
                McpProfile::V2Compact => {
                    "Call `project` with `action: \"load\"` and one of `path`, `hex`, or `base64` first."
                }
                McpProfile::Full => {
                    "Call `load_binary` with one of `path`, `hex`, or `base64` first."
                }
                McpProfile::GhidraCompat => {
                    "Call `load_program` (or `open_program`) with `path`, `hex`, or `base64` first."
                }
            },
            Self::NoIsaLoaded(_) => match profile {
                McpProfile::V2Compact => {
                    "Pass `sleigh_dir` (or set `GONDELI_GHIDRA_SLA_DIR`), supply `arch`/`endian` on `project.load`, or inspect `agents` with `action: \"loader_plan\"`."
                }
                McpProfile::Full => {
                    "Pass `sleigh_dir` (or set `GONDELI_GHIDRA_SLA_DIR`), supply `arch`/`endian` on `load_binary`, or call `loader_agent_analyze`."
                }
                McpProfile::GhidraCompat => {
                    "Pass `sleigh_dir` (or set `GONDELI_GHIDRA_SLA_DIR`) and `arch`/`endian` on `load_program`."
                }
            },
            Self::NotFound {
                kind: "function", ..
            } => match profile {
                McpProfile::V2Compact => {
                    "Call `inspect` with `action: \"functions\"` (or `project` with `action: \"dossier\"`) to list available function names and entry addresses."
                }
                McpProfile::Full => {
                    "Call `list_functions` to list available function names and entry addresses."
                }
                McpProfile::GhidraCompat => {
                    "Call `list_functions_by_name` or `list_methods` to list available functions."
                }
            },
            Self::NotFound { kind: "symbol", .. } => match profile {
                McpProfile::V2Compact => {
                    "Call `inspect` with `action: \"symbols\"` to list available symbol names and addresses."
                }
                McpProfile::Full => {
                    "Call `list_symbols` to list available symbol names and addresses."
                }
                McpProfile::GhidraCompat => {
                    "Call `search_symbols` or `get_symbol_at` to list available symbols."
                }
            },
            Self::NotFound {
                kind: "target" | "session",
                ..
            } => match profile {
                McpProfile::V2Compact => {
                    "Call `project` with `action: \"list_targets\"` to inspect existing targets, or create one with `action: \"create_target\"`."
                }
                McpProfile::Full => {
                    "Switch to `--profile=v2` to manage multiple targets or verify the active session ID."
                }
                McpProfile::GhidraCompat => {
                    "Call `list_programs` to inspect open programs before calling `switch_program`."
                }
            },
            Self::NotFound { kind: "tool", .. } => {
                "Call `tools/list` to inspect enabled tools for the active `--profile` and `--tools` filter."
            }
            Self::NotFound {
                kind: "source_mount",
                ..
            } => match profile {
                McpProfile::V2Compact => {
                    "Call `source` with `action: \"list\"` to check registered source mount IDs."
                }
                McpProfile::Full | McpProfile::GhidraCompat => {
                    "Verify the registered source mount ID (managed via `--profile=v2` `source` tool)."
                }
            },
            Self::NotFound { .. } => {
                "Verify the identifier against the corresponding list/inspect tool in `tools/list`."
            }
            Self::InvalidArgument(text) if is_sandbox_violation_bytes(text.as_bytes()) => {
                "Blocked by `--secure` mode; disable JIT/external SMT/plugins/Lua/host writes, pass a regular non-symlink path, or rerun without `--secure` for trusted inputs."
            }
            Self::InvalidArgument(text) if text.contains("conflict `") => {
                "Call `project` with `action: \"vcs_conflicts\"` to inspect valid unresolved `conflict_id` values."
            }
            Self::InvalidArgument(text) if text.contains("requires `action`") => {
                "Supply a valid `action` string from the tool's `inputSchema.properties.action.enum`."
            }
            Self::InvalidArgument(text) if text.contains("symlink") => {
                "Provide the canonical path to a regular non-symlink file or directory."
            }
            Self::InvalidArgument(_) => {
                "Check required parameter names and types via `tools/list`."
            }
            Self::InvalidHex(_) => {
                "Supply an even-length hexadecimal string (optional `0x` prefix, digits `0-9a-fA-F`)."
            }
            Self::InvalidBase64(_) => "Supply standard padded RFC 4648 base64 without stray text.",
            Self::InvalidAddress(_) => {
                "Pass an unsigned integer or hex address string such as `\"0x401000\"` (optionally space-qualified like `\"s0:0x401000\"`)."
            }
            Self::InvalidTypeSpec(_) => match profile {
                McpProfile::V2Compact => {
                    "Use a valid C-like type string (e.g. `\"uint32_t\"`, `\"const char *\"`) or import headers via `project` `action: \"import_types\"`."
                }
                McpProfile::Full | McpProfile::GhidraCompat => {
                    "Use a valid C-like type string (e.g. `\"uint32_t\"`, `\"const char *\"`)."
                }
            },
            Self::SyntheticVoidPtrDeref { .. } => {
                "Assign a concrete primitive or struct pointer type (e.g. `uint8_t *` or `struct Foo *`) instead of dereferencing `void *`."
            }
            Self::BatchRollback { .. } => {
                "Fix the failing operation at `index` and retry; earlier operations in the batch were rolled back atomically."
            }
            Self::LineTooLarge { .. } => {
                "Split the request or pass large binary payloads via `path` instead of inline `hex`/`base64`."
            }
            Self::LockPoisoned(_) => {
                "A previous operation panicked while holding the session mutex; recreate the session or restart the MCP server."
            }
            Self::UnsupportedBoard(_) => {
                "Use one of: `aarch64_virt`, `arm_virt`, `riscv64_virt`, `cortex_m33_tz`, `dual_chip_soc`, or `x86_64_pc`."
            }
            Self::InvalidClaim(_) => match profile {
                McpProfile::V2Compact => {
                    "Acquire a fresh lease token with `agents` `action: \"wavefront_next\"`."
                }
                McpProfile::Full | McpProfile::GhidraCompat => {
                    "Acquire a fresh lease token with `wavefront_next`."
                }
            },
            Self::NoEmulator => match profile {
                McpProfile::V2Compact => {
                    "Call `emu` with `action: \"run\"` first to initialize an emulator instance."
                }
                McpProfile::Full => "Call `emu_run` first to initialize an emulator instance.",
                McpProfile::GhidraCompat => {
                    "Call `emulate_function` first to initialize an emulator instance."
                }
            },
            Self::NoTtdSession => match profile {
                McpProfile::V2Compact => {
                    "Call `emu` with `action: \"run\"` and `record_ttd: true` before seeking TTD."
                }
                McpProfile::Full | McpProfile::GhidraCompat => {
                    "Call `emu_run` with `record_ttd: true` before seeking TTD."
                }
            },
            Self::Unsupported(text) if text.contains("vcs-jj") => {
                "Rebuild with `--features vcs-jj` on a native (non-wasm32) target to enable VCS actions."
            }
            Self::Unsupported(text) if text.contains("lua") || text.contains("Lua") => {
                "Rebuild with `--features lua` (or remove `lua_script`/`lua_path`) to run Lua hooks."
            }
            Self::Unsupported(_) => {
                "This operation is unavailable on the current build target or feature set."
            }
            Self::Io(err) if err.kind() == std::io::ErrorKind::NotFound => {
                "Verify the referenced file or directory path exists and is readable."
            }
            Self::Io(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {
                "Check filesystem read/write permissions for the referenced path."
            }
            Self::Io(_) => {
                "Check filesystem permissions, available disk space, and path validity, then retry."
            }
            Self::Json(_) => {
                "Verify the JSON payload is well-formed and matches the expected field types in `tools/list`."
            }
            Self::Core(gndli_core::ProgramError::PolicyDenied(_)) => match profile {
                McpProfile::V2Compact => {
                    "Blocked by active `AnalysisPolicy` (e.g. `--no-decompile`); use `inspect`, `disasm`, `query`, or `export` `action: \"sarif\"` instead."
                }
                McpProfile::Full => {
                    "Blocked by active `AnalysisPolicy` (e.g. `--no-decompile`); use `list_functions`, `disasm`, `run_gndql`, or `cwe_scan` instead."
                }
                McpProfile::GhidraCompat => {
                    "Blocked by active `AnalysisPolicy` (e.g. `--no-decompile`); use `list_functions_by_name`, `disassemble_function`, `run_query`, or `export_sarif` instead."
                }
            },
            Self::Core(_) => {
                "Verify addresses, IDs, and types are valid for the current `ProgramDb` revision."
            }
            Self::Loader(_) => {
                "Confirm the input is a supported ELF/PE/Mach-O/Raw image, or specify explicit `arch`, `endian`, and `base`."
            }
            Self::Sleigh(_) => {
                "Check `sleigh_dir` / `GONDELI_GHIDRA_SLA_DIR`, `.gisa` cache compatibility, or `arch`/`endian` selection."
            }
            Self::Lift(_) => {
                "Verify the target address lies inside an executable segment with valid instruction encoding for the loaded ISA."
            }
            Self::Ir(_) => {
                "Inspect the raw P-Code or disassembly for malformed control flow or unsupported instructions at the target address."
            }
            Self::Decomp(_) => {
                "Inspect the function's disassembly/IR (`disasm`) or refine its prototype/types before retrying decompilation."
            }
            Self::Emu(_) => {
                "Verify the entry address, mapped segments, stack/register setup, and `max_insns` bound for emulation."
            }
            Self::Sys(gndli_system::SysError::Jit(_)) => {
                "Retry with `use_jit: false` to run on the deterministic Tier-0 interpreter, or check `--secure`."
            }
            Self::Sys(_) => {
                "Check the selected `board`, `load_addr`, `entry`, `quanta`, and peripheral/plugin configuration."
            }
            Self::Query(_) => {
                "Verify GNDQL syntax and query budgets (`limit`, `max_iterations`, `max_facts`)."
            }
        };
        Some(msg.to_string())
    }
}

/// Prefix used for [`SandboxMode::Secure`](crate::SandboxMode::Secure) rejections.
pub(crate) const SANDBOX_VIOLATION_PREFIX: &str = "sandbox violation: ";

const fn is_sandbox_violation_bytes(a: &[u8]) -> bool {
    let b = SANDBOX_VIOLATION_PREFIX.as_bytes();
    if a.len() < b.len() {
        return false;
    }
    let mut i = 0;
    while i < b.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

impl From<gndli_jit::JitError> for AgentError {
    fn from(err: gndli_jit::JitError) -> Self {
        Self::Sys(gndli_system::SysError::Jit(err))
    }
}
