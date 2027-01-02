// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strongly-typed `serde` request/response DTOs for `gndli-ffi` (zero `json!`, `Value`, or `Map`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_agent::gndli_emu::{MockNetEvent, SyscallTraceEntry};
use gndli_agent::gndli_loader::{MigrationOptions, PackerInfo};
use gndli_agent::gndli_sleigh::DisasmInsn;
use gndli_agent::{AgentError, DisasmLine, parse_address};
use gndli_core::Function;
use serde::de::{self, DeserializeOwned, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use crate::error::FfiError;

/// Deserialize a present JSON field (including explicit `null`) into `Some(T)`.
fn deserialize_some<'de, T, D>(deserializer: D) -> Result<Option<T>, D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    T::deserialize(deserializer).map(Some)
}

/// Serialize any typed DTO to a compact JSON string.
pub(crate) fn encode_dto<T: Serialize>(value: &T) -> Result<String, FfiError> {
    serde_json::to_string(value)
        .map_err(|err| FfiError::runtime_error(format!("failed to serialize JSON: {err}")))
}

/// Map a [`serde_json::Error`] into `InvalidArg` for schema/type mismatches or `ParseError`
/// for malformed JSON syntax.
fn map_json_err(arg_name: &str, err: serde_json::Error) -> FfiError {
    if err.is_data() {
        FfiError::invalid_arg(format!("invalid `{arg_name}`: {err}"))
    } else {
        FfiError::parse_error(format!("invalid JSON in `{arg_name}`: {err}"))
    }
}

/// Parse an optional JSON object string (`None`, whitespace-only, or JSON `null` -> `T::default()`).
pub(crate) fn parse_opt_dto<T>(raw: Option<&str>, arg_name: &str) -> Result<T, FfiError>
where
    T: Default + DeserializeOwned,
{
    let Some(text) = raw else {
        return Ok(T::default());
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(T::default());
    }
    let parsed: Option<T> =
        serde_json::from_str(trimmed).map_err(|err| map_json_err(arg_name, err))?;
    Ok(parsed.unwrap_or_default())
}

/// Parse a required non-empty JSON object string into `T`.
pub(crate) fn parse_req_dto<T>(raw: &str, arg_name: &str) -> Result<T, FfiError>
where
    T: DeserializeOwned,
{
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(FfiError::invalid_arg(format!(
            "`{arg_name}` must be a non-empty JSON object"
        )));
    }
    serde_json::from_str(trimmed).map_err(|err| map_json_err(arg_name, err))
}

/// JSON value accepting either an unsigned 64-bit integer or an address string (`"0x1000"`).
#[derive(Debug)]
pub(crate) enum JsonAddr {
    /// Unsigned integer literal.
    Num(u64),
    /// Hexadecimal or decimal address string.
    Str(String),
}

impl<'de> Deserialize<'de> for JsonAddr {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct JsonAddrVisitor;

        impl Visitor<'_> for JsonAddrVisitor {
            type Value = JsonAddr;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("an unsigned 64-bit integer or address string")
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(JsonAddr::Num(v))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                u64::try_from(v)
                    .map(JsonAddr::Num)
                    .map_err(|_ov| E::custom("expected unsigned 64-bit integer"))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(JsonAddr::Str(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(JsonAddr::Str(v))
            }
        }

        deserializer.deserialize_any(JsonAddrVisitor)
    }
}

impl JsonAddr {
    /// Resolve into a concrete `u64` address.
    pub(crate) fn into_u64(self, map_err: fn(AgentError) -> FfiError) -> Result<u64, FfiError> {
        match self {
            Self::Num(n) => Ok(n),
            Self::Str(s) => parse_address(&s).map_err(map_err),
        }
    }

    /// Resolve into a concrete `u64` address without requiring `AgentError` mapping.
    pub(crate) fn into_u64_basic(self, field: &str) -> Result<u64, FfiError> {
        match self {
            Self::Num(n) => Ok(n),
            Self::Str(s) => {
                let trimmed = s.trim();
                let parsed = if let Some(hex) = trimmed
                    .strip_prefix("0x")
                    .or_else(|| trimmed.strip_prefix("0X"))
                {
                    u64::from_str_radix(hex, 16)
                } else {
                    trimmed.parse::<u64>()
                };
                parsed.map_err(|err| {
                    FfiError::invalid_arg(format!("invalid `{field}` `{trimmed}`: {err}"))
                })
            }
        }
    }
}

/// JSON value accepting either an unsigned 128-bit integer or a hex/decimal string.
#[derive(Debug)]
pub(crate) enum JsonU128 {
    /// Unsigned 128-bit integer literal.
    Num(u128),
    /// Hexadecimal (`0x...`) or decimal numeric string.
    Str(String),
}

impl<'de> Deserialize<'de> for JsonU128 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct JsonU128Visitor;

        impl Visitor<'_> for JsonU128Visitor {
            type Value = JsonU128;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("an unsigned integer or numeric string")
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(JsonU128::Num(u128::from(v)))
            }

            fn visit_u128<E>(self, v: u128) -> Result<Self::Value, E> {
                Ok(JsonU128::Num(v))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                u128::try_from(v)
                    .map(JsonU128::Num)
                    .map_err(|_ov| E::custom("expected unsigned integer"))
            }

            fn visit_i128<E>(self, v: i128) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                u128::try_from(v)
                    .map(JsonU128::Num)
                    .map_err(|_ov| E::custom("expected unsigned integer"))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(JsonU128::Str(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(JsonU128::Str(v))
            }
        }

        deserializer.deserialize_any(JsonU128Visitor)
    }
}

impl JsonU128 {
    /// Resolve into a concrete `u128` value.
    pub(crate) fn into_u128(self, field: &str) -> Result<u128, FfiError> {
        match self {
            Self::Num(n) => Ok(n),
            Self::Str(s) => {
                let trimmed = s.trim();
                let parsed = if let Some(hex) = trimmed
                    .strip_prefix("0x")
                    .or_else(|| trimmed.strip_prefix("0X"))
                {
                    u128::from_str_radix(hex, 16)
                } else {
                    trimmed.parse::<u128>()
                };
                parsed.map_err(|err| {
                    FfiError::invalid_arg(format!("invalid `{field}` `{trimmed}`: {err}"))
                })
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Session request & response DTOs
// ---------------------------------------------------------------------------

/// Typed options for `gndli_load_bytes`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct FfiLoadOptions {
    pub(crate) sleigh_dir: Option<String>,
    pub(crate) cache_dir: Option<String>,
    pub(crate) base: Option<JsonAddr>,
    pub(crate) arch: Option<String>,
    pub(crate) endian: Option<String>,
    pub(crate) load_dwarf: Option<bool>,
    pub(crate) auto_isa: Option<bool>,
}

/// Typed load report serialized by `gndli_load_bytes`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiLoadReport {
    pub(crate) format: String,
    pub(crate) arch: String,
    pub(crate) endian: String,
    pub(crate) base_addr: String,
    pub(crate) entry_points: Vec<String>,
    pub(crate) segments: usize,
    pub(crate) symbols: usize,
    pub(crate) functions: usize,
    pub(crate) relocations: usize,
    pub(crate) packer: PackerInfo,
    pub(crate) diagnostics: usize,
    pub(crate) revision: u64,
    pub(crate) digest: String,
    pub(crate) isa_loaded: bool,
    pub(crate) isa_note: Option<String>,
}

/// One function summary row serialized by `gndli_list_functions_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiFunctionItem {
    pub(crate) id: u64,
    pub(crate) name: String,
    pub(crate) entry: String,
    pub(crate) size: Option<u64>,
    pub(crate) is_thunk: bool,
    pub(crate) is_noreturn: bool,
    pub(crate) signature: Option<String>,
}

impl FfiFunctionItem {
    pub(crate) fn from_func(f: &Function, entry: String, signature: Option<String>) -> Self {
        Self {
            id: f.id.0,
            name: f.name.clone(),
            entry,
            size: f.size,
            is_thunk: f.is_thunk,
            is_noreturn: f.is_noreturn,
            signature,
        }
    }
}

/// Paginated response serialized by `gndli_list_functions_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiFunctionListResponse {
    pub(crate) items: Vec<FfiFunctionItem>,
    pub(crate) total: usize,
    pub(crate) offset: usize,
    pub(crate) limit: usize,
    pub(crate) next_offset: Option<usize>,
    pub(crate) truncated: bool,
}

/// Response serialized by `gndli_disasm_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiSessionDisasmResponse {
    pub(crate) count: usize,
    pub(crate) instructions: Vec<DisasmLine>,
}

/// Decompilation quality metrics serialized inside `gndli_decompile_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiDecompileMetrics {
    pub(crate) loc: u32,
    pub(crate) goto_count: u32,
    pub(crate) cyclomatic_complexity: u32,
    pub(crate) cast_count: u32,
    pub(crate) void_ptr_deref_count: u32,
    pub(crate) spurious_abi_temp_ratio: f64,
    pub(crate) collapsed_empty: bool,
}

/// Compact `[line, "0xaddr"]` source-map tuple serialized inside `gndli_decompile_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiSourceMapEntry(pub(crate) u32, pub(crate) String);

/// Response serialized by `gndli_decompile_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiDecompileResponse<'a, T: Serialize> {
    pub(crate) func: String,
    pub(crate) entry: String,
    pub(crate) format: &'a str,
    pub(crate) trivial_kind: T,
    pub(crate) code: &'a str,
    pub(crate) metrics: FfiDecompileMetrics,
    pub(crate) source_map: Vec<FfiSourceMapEntry>,
}

/// One CWE finding row serialized by `gndli_cwe_scan_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiCweFindingItem {
    pub(crate) id: String,
    pub(crate) rule_id: String,
    pub(crate) cwe: Option<String>,
    pub(crate) title: String,
    pub(crate) severity: String,
    pub(crate) fidelity: String,
    pub(crate) func_addr: String,
    pub(crate) site_addr: String,
    pub(crate) message: String,
    pub(crate) evidence: Vec<String>,
}

/// Response serialized by `gndli_cwe_scan_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiCweScanResponse {
    pub(crate) items: Vec<FfiCweFindingItem>,
    pub(crate) total: usize,
}

/// One GNDQL relation result serialized inside `gndli_run_gndql_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiGndqlResultItem {
    pub(crate) columns: Vec<String>,
    pub(crate) row_count: usize,
    pub(crate) rows: Vec<Vec<String>>,
}

/// Response serialized by `gndli_run_gndql_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiGndqlResponse {
    pub(crate) iterations: usize,
    pub(crate) facts_derived: usize,
    pub(crate) strata: usize,
    pub(crate) results: Vec<FfiGndqlResultItem>,
}

/// Typed options for `gndli_emu_run_json`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct FfiEmuOptions {
    pub(crate) hex: Option<String>,
    pub(crate) base: Option<JsonAddr>,
    pub(crate) arch: Option<String>,
    pub(crate) entry: Option<JsonAddr>,
    pub(crate) regs: Option<BTreeMap<String, JsonAddr>>,
    pub(crate) max_insns: Option<u64>,
    pub(crate) record_ttd: Option<bool>,
    pub(crate) reset: Option<bool>,
    pub(crate) linux_user: Option<bool>,
    pub(crate) stdin_hex: Option<String>,
}

/// Response serialized by `gndli_format_ir_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiFormatIrResponse<S: Serialize> {
    pub(crate) func: String,
    pub(crate) entry: String,
    pub(crate) mode: String,
    pub(crate) text: String,
    pub(crate) structured: S,
}

/// Typed options for `gndli_diff_bsim_json`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct FfiDiffOptions {
    pub(crate) mode: Option<String>,
}

/// Typed options for `gndli_apply_migration_json`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct FfiMigrateOptions {
    pub(crate) dry_run: Option<bool>,
    pub(crate) options: Option<MigrationOptions>,
}

/// Typed JSON-RPC 2.0 `tools/call` envelope for workspace `diff` / `migrate` dispatch.
#[derive(Debug, Serialize)]
pub(crate) struct McpToolsCallRequest<'a, T: Serialize> {
    pub(crate) jsonrpc: &'a str,
    pub(crate) id: u64,
    pub(crate) method: &'a str,
    pub(crate) params: McpToolsCallParams<'a, T>,
}

/// Parameters object for [`McpToolsCallRequest`].
#[derive(Debug, Serialize)]
pub(crate) struct McpToolsCallParams<'a, T: Serialize> {
    pub(crate) name: &'a str,
    pub(crate) arguments: T,
}

/// Typed arguments for MCP `diff` action `"diff"`.
#[derive(Debug, Serialize)]
pub(crate) struct McpDiffToolArgs<'a> {
    pub(crate) action: &'a str,
    pub(crate) mode: String,
    pub(crate) target_a: &'a str,
    pub(crate) target_b: &'a str,
}

/// Typed arguments for MCP `diff` action `"migrate"`.
#[derive(Debug, Serialize)]
pub(crate) struct McpMigrateToolArgs<'a> {
    pub(crate) action: &'a str,
    pub(crate) mode: &'a str,
    pub(crate) target_a: &'a str,
    pub(crate) target_b: &'a str,
    pub(crate) dry_run: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) options: Option<MigrationOptions>,
}

/// Minimal typed JSON-RPC 2.0 response returned by `McpServer::handle_request_str`.
#[derive(Debug, Deserialize)]
pub(crate) struct McpToolsCallResponse {
    pub(crate) error: Option<McpRpcError>,
    pub(crate) result: Option<McpToolResult>,
}

/// Error object in a JSON-RPC 2.0 response.
#[derive(Debug, Deserialize)]
pub(crate) struct McpRpcError {
    pub(crate) message: Option<String>,
}

/// Result object in a JSON-RPC 2.0 `tools/call` response.
#[derive(Debug, Deserialize)]
pub(crate) struct McpToolResult {
    #[serde(default)]
    pub(crate) content: Vec<McpContentItem>,
    #[serde(rename = "isError", default)]
    pub(crate) is_error: bool,
}

/// Content entry inside [`McpToolResult`].
#[derive(Debug, Deserialize)]
pub(crate) struct McpContentItem {
    pub(crate) text: Option<String>,
}

// ---------------------------------------------------------------------------
// Standalone Emulator DTOs
// ---------------------------------------------------------------------------

/// Typed sanitizer configuration parsed by `gndli_emu_set_sanitizers_json`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct FfiSanitizerOptions {
    pub(crate) msan_uninit: Option<bool>,
    pub(crate) asan_heap: Option<bool>,
    pub(crate) shadow_call_stack: Option<bool>,
    pub(crate) shadow_stack_max_depth: Option<u64>,
    pub(crate) asan_redzone: Option<u64>,
    pub(crate) asan_quarantine_limit: Option<u64>,
}

/// Canonical safe-mode & untrusted execution configuration parsed by
/// `gndli_emu_set_safe_mode_json`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct FfiSafeModeOptions {
    pub(crate) safe_mode: Option<bool>,
    pub(crate) rootfs: Option<String>,
    pub(crate) rootfs_tar_hex: Option<String>,
    pub(crate) net_mode: Option<String>,
    pub(crate) host_fs: Option<bool>,
    pub(crate) sysroot: Option<String>,
    pub(crate) max_steps: Option<u64>,
    pub(crate) timeout_ms: Option<u64>,
    pub(crate) max_ram_mb: Option<u64>,
    pub(crate) max_vfs_mb: Option<u64>,
    pub(crate) max_fds: Option<usize>,
    pub(crate) max_procs: Option<usize>,
    pub(crate) max_output_bytes: Option<usize>,
    pub(crate) deterministic: Option<bool>,
    pub(crate) clear_env: Option<bool>,
    pub(crate) lua_script: Option<String>,
    pub(crate) lua_fuel: Option<u64>,
    pub(crate) lua_memfs: Option<bool>,
}

/// Typed Linux-user ELF load options parsed by `gndli_emu_load_elf`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct FfiLoadElfOptions {
    pub(crate) argv: Option<Vec<String>>,
    pub(crate) envp: Option<Vec<String>>,
    pub(crate) stdin_hex: Option<String>,
    pub(crate) stack_size: Option<u64>,
    pub(crate) safe_mode: Option<bool>,
    pub(crate) rootfs: Option<String>,
    pub(crate) rootfs_tar_hex: Option<String>,
    pub(crate) net_mode: Option<String>,
    pub(crate) host_fs: Option<bool>,
    pub(crate) sysroot: Option<String>,
    pub(crate) max_steps: Option<u64>,
    pub(crate) timeout_ms: Option<u64>,
    pub(crate) max_ram_mb: Option<u64>,
    pub(crate) max_vfs_mb: Option<u64>,
    pub(crate) max_fds: Option<usize>,
    pub(crate) max_procs: Option<usize>,
    pub(crate) max_output_bytes: Option<usize>,
    pub(crate) deterministic: Option<bool>,
    pub(crate) clear_env: Option<bool>,
    pub(crate) lua_script: Option<String>,
    pub(crate) lua_fuel: Option<u64>,
    pub(crate) lua_memfs: Option<bool>,
}

impl FfiLoadElfOptions {
    pub(crate) fn safe_mode_options(&self) -> FfiSafeModeOptions {
        FfiSafeModeOptions {
            safe_mode: self.safe_mode,
            rootfs: self.rootfs.clone(),
            rootfs_tar_hex: self.rootfs_tar_hex.clone(),
            net_mode: self.net_mode.clone(),
            host_fs: self.host_fs,
            sysroot: self.sysroot.clone(),
            max_steps: self.max_steps,
            timeout_ms: self.timeout_ms,
            max_ram_mb: self.max_ram_mb,
            max_vfs_mb: self.max_vfs_mb,
            max_fds: self.max_fds,
            max_procs: self.max_procs,
            max_output_bytes: self.max_output_bytes,
            deterministic: self.deterministic,
            clear_env: self.clear_env,
            lua_script: self.lua_script.clone(),
            lua_fuel: self.lua_fuel,
            lua_memfs: self.lua_memfs,
        }
    }
}

/// Typed ELF load report serialized by `gndli_emu_load_elf`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiLoadElfReport {
    pub(crate) arch: String,
    pub(crate) base: u64,
    pub(crate) entry: u64,
    pub(crate) stack_top: u64,
    pub(crate) stack_size: u64,
}

/// Typed Linux-user stdio snapshot serialized by `gndli_emu_linux_stdio_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiLinuxStdioReport {
    pub(crate) stdout_hex: String,
    pub(crate) stderr_hex: String,
    pub(crate) stdout: String,
    pub(crate) stderr: String,
    pub(crate) exit_code: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) lua_output: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) mock_net_events: Vec<MockNetEvent>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) syscalls: Vec<SyscallTraceEntry>,
}

/// Typed JIT statistics serialized when the JIT engine has been initialized.
#[derive(Debug, Serialize)]
pub(crate) struct FfiJitStatsInitialized {
    pub(crate) enabled: bool,
    pub(crate) tier0_insns: u64,
    pub(crate) tier1_entries: u64,
    pub(crate) tier1_insns: u64,
    pub(crate) tier2_entries: u64,
    pub(crate) tier2_insns: u64,
    pub(crate) tier1_compiles: u64,
    pub(crate) tier2_compiles: u64,
    pub(crate) cache_hits: u64,
    pub(crate) cache_misses: u64,
    pub(crate) chain_links: u64,
    pub(crate) promotions: u64,
    pub(crate) bailouts: u64,
    pub(crate) smc_invalidations: u64,
    pub(crate) flushes: u64,
    pub(crate) active_slots: usize,
    pub(crate) host_simd_tier: &'static str,
}

/// Typed JIT statistics serialized before the JIT engine is initialized.
#[derive(Debug, Serialize)]
pub(crate) struct FfiJitStatsUninitialized {
    pub(crate) enabled: bool,
    pub(crate) initialized: bool,
}

/// Typed step/run outcome serialized by `gndli_emu_step` and `gndli_emu_run`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiEmuStepReport {
    pub(crate) exit: String,
    pub(crate) exit_code: Option<i32>,
    pub(crate) hook_rc: Option<i32>,
    pub(crate) pc: u64,
    pub(crate) icount: u64,
    pub(crate) retired: u64,
    pub(crate) tier: &'static str,
}

// ---------------------------------------------------------------------------
// Machine / Chip / World DTOs
// ---------------------------------------------------------------------------

/// Typed options for `gndli_machine_add_chip`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct FfiAddChipOptions {
    pub(crate) cache_dir: Option<String>,
    pub(crate) cspec: Option<String>,
    pub(crate) clock_hz: Option<u64>,
    pub(crate) use_jit: Option<bool>,
    pub(crate) security: Option<String>,
    pub(crate) irq_vector: Option<u64>,
}

/// One register initializer object inside `FfiChipResetOptions::init_regs`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FfiRegInitEntry {
    pub(crate) name: String,
    pub(crate) value: JsonU128,
}

/// Polymorphic `init_regs` representation: array of `{name, value}` or `{name: value}` map.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum FfiInitRegs {
    /// Array of explicit `{name, value}` objects.
    List(Vec<FfiRegInitEntry>),
    /// Ordered mapping of register names to numeric/hex values.
    Map(BTreeMap<String, JsonU128>),
}

/// Typed options for `gndli_machine_chip_reset_ex`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct FfiChipResetOptions {
    pub(crate) entry_pc: Option<JsonU128>,
    pub(crate) clear_registers: Option<bool>,
    pub(crate) reset_peripherals: Option<bool>,
    pub(crate) flush_jit: Option<bool>,
    pub(crate) reset_security: Option<String>,
    #[serde(default, deserialize_with = "deserialize_some")]
    pub(crate) reset_priv_level: Option<Option<u8>>,
    pub(crate) init_regs: Option<FfiInitRegs>,
}

/// Typed response serialized by `gndli_machine_chip_ids_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiChipIdsReport<'a> {
    pub(crate) chip_ids: Vec<u32>,
    pub(crate) board: &'a Option<String>,
}

/// One bus mapping entry inside `gndli_machine_chip_info_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiBusMappingInfo {
    pub(crate) base: u64,
    pub(crate) size: u64,
    pub(crate) name: String,
    pub(crate) fidelity: String,
}

/// Typed response serialized by `gndli_machine_chip_info_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiChipInfoReport<'a> {
    pub(crate) id: u16,
    pub(crate) name: &'a str,
    pub(crate) arch: String,
    pub(crate) clock_hz: u64,
    pub(crate) pc: u64,
    pub(crate) icount: u64,
    pub(crate) cycles: u64,
    pub(crate) halted: bool,
    pub(crate) security: String,
    pub(crate) priv_level: u8,
    pub(crate) state_digest: String,
    pub(crate) mappings: Vec<FfiBusMappingInfo>,
    pub(crate) uart_tx: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) stateless_mmio_warning: Option<&'static str>,
}

/// Typed run report serialized by `gndli_machine_run_quanta` and `gndli_world_step_machine`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiRunReport {
    pub(crate) exit: String,
    pub(crate) sim_time_ps: String,
    pub(crate) sim_time_ps_u64: u64,
    pub(crate) quanta_executed: u64,
    pub(crate) chip_insns: BTreeMap<String, u64>,
    pub(crate) ttd_supported: bool,
    pub(crate) state_digest: String,
}

/// Typed single-chip step exit serialized by `gndli_machine_chip_step` / `gndli_world_step_chip`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiStepExit {
    pub(crate) exit: String,
    pub(crate) pc: u64,
    pub(crate) icount: u64,
    pub(crate) cycles: u64,
}

/// Typed TTD cursor report serialized by `gndli_machine_ttd_info_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiTtdInfoReport {
    pub(crate) min_time_ps: u64,
    pub(crate) max_time_ps: u64,
    pub(crate) current_time_ps: u64,
    pub(crate) current_quantum: u64,
    pub(crate) max_quantum: u64,
    pub(crate) checkpoint_count: usize,
}

/// Typed world run report serialized by `gndli_world_run_quanta` / `gndli_world_step_world`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiWorldRunReport {
    pub(crate) exit: String,
    pub(crate) sim_time_ps: String,
    pub(crate) sim_time_ps_u64: u64,
    pub(crate) quanta_executed: u64,
    pub(crate) machine_insns: BTreeMap<String, BTreeMap<String, u64>>,
    pub(crate) user_node_insns: BTreeMap<String, u64>,
    pub(crate) switch_forwarded: u64,
    pub(crate) state_digest: String,
}

/// Typed world reverse-quantum report serialized by `gndli_world_reverse_quantum_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiWorldReverseReport {
    pub(crate) exit: String,
    pub(crate) sim_time_ps: String,
    pub(crate) sim_time_ps_u64: u64,
    pub(crate) quanta_executed: u64,
    pub(crate) current_quantum: u64,
    pub(crate) max_quantum: u64,
    pub(crate) machine_insns: BTreeMap<String, BTreeMap<String, u64>>,
    pub(crate) user_node_insns: BTreeMap<String, u64>,
    pub(crate) switch_forwarded: u64,
    pub(crate) state_digest: String,
}

/// Typed options for `gndli_machine_boot_linux`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct FfiBootLinuxOptions {
    pub(crate) arch: Option<String>,
    pub(crate) cmdline: Option<String>,
    pub(crate) ram_base: Option<JsonAddr>,
    pub(crate) ram_size: Option<JsonAddr>,
    pub(crate) boot_el2: Option<bool>,
    pub(crate) num_cpus: Option<u32>,
}

/// Typed boot report serialized by `gndli_machine_boot_linux`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiBootLinuxReport {
    pub(crate) arch: &'static str,
    pub(crate) num_cpus: u32,
    pub(crate) entry_pc: u64,
    pub(crate) kernel_addr: u64,
    pub(crate) kernel_size: u64,
    pub(crate) boot_param_addr: Option<u64>,
    pub(crate) initrd_range: Option<[u64; 2]>,
}

/// Typed options for `gndli_machine_chip_introspect_json`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct FfiChipIntrospectOptions {
    pub(crate) regs: Option<Vec<String>>,
}

const fn default_min_count() -> u32 {
    1
}

/// One live allocation descriptor passed to `gndli_machine_chip_scan_kmemleak_json`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FfiKmemleakAllocSpec {
    pub(crate) addr: JsonAddr,
    pub(crate) size: u64,
    #[serde(default)]
    pub(crate) alloc_pc: Option<JsonAddr>,
    #[serde(default = "default_min_count")]
    pub(crate) min_count: u32,
}

/// One memory root range passed to `gndli_machine_chip_scan_kmemleak_json`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FfiKmemleakRootSpec {
    pub(crate) start: JsonAddr,
    pub(crate) len: u64,
}

/// Typed options for `gndli_machine_chip_scan_kmemleak_json`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct FfiKmemleakScanOptions {
    pub(crate) ptr_bytes: Option<u8>,
    #[serde(rename = "virtual")]
    pub(crate) virtual_mode: Option<bool>,
    pub(crate) allocs: Vec<FfiKmemleakAllocSpec>,
    pub(crate) roots: Vec<FfiKmemleakRootSpec>,
    pub(crate) reg_roots: Vec<JsonAddr>,
}

// ---------------------------------------------------------------------------
// Standalone Disassembler & Pattern Scanner DTOs
// ---------------------------------------------------------------------------

/// Typed options for `gndli_disasm_bytes_json`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct FfiDisasmOptions {
    pub(crate) count: Option<usize>,
    pub(crate) detail: Option<bool>,
    pub(crate) include_pcode: Option<bool>,
    pub(crate) syntax: Option<String>,
    pub(crate) skip_data: Option<bool>,
    pub(crate) mode: Option<u32>,
    pub(crate) lowercase: Option<bool>,
}

/// Typed response serialized by `gndli_disasm_bytes_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiDisasmBytesResponse {
    pub(crate) count: usize,
    pub(crate) instructions: Vec<DisasmInsn>,
}

/// Typed options for `gndli_pattern_scan_json` and `gndli_pattern_scan_bytes_json`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct FfiScanOptions {
    pub(crate) executable_only: Option<bool>,
    pub(crate) max_matches: Option<usize>,
    pub(crate) align: Option<usize>,
}

/// One memory match entry serialized by `gndli_pattern_scan_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiPatternMatchItem {
    pub(crate) pattern_id: usize,
    pub(crate) addr: String,
    pub(crate) addr_u64: u64,
    pub(crate) space: u16,
    pub(crate) len: usize,
}

/// Response serialized by `gndli_pattern_scan_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiPatternScanResponse {
    pub(crate) count: usize,
    pub(crate) pattern_len: usize,
    pub(crate) matches: Vec<FfiPatternMatchItem>,
}

/// One raw byte-slice match entry serialized by `gndli_pattern_scan_bytes_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiBytePatternMatchItem {
    pub(crate) offset: usize,
    pub(crate) addr: String,
    pub(crate) addr_u64: u64,
    pub(crate) len: usize,
}

/// Response serialized by `gndli_pattern_scan_bytes_json`.
#[derive(Debug, Serialize)]
pub(crate) struct FfiPatternScanBytesResponse {
    pub(crate) count: usize,
    pub(crate) pattern_len: usize,
    pub(crate) matches: Vec<FfiBytePatternMatchItem>,
}
