//! Shared observability flags (`EmuObservabilityFlags`) flattened across `emu` and `sys`.

use std::io::Write;
use std::path::PathBuf;

use gndli_agent::AgentError;
use gndli_agent::sandbox::parse_strict_bool;

use crate::args::{parse_u64, take_val};
use crate::dto::GdbListeningDto;
use crate::error::CliError;

/// Default per-invocation Lua instruction/backedge fuel cap (`1_000_000`).
pub const DEFAULT_LUA_FUEL: u64 = 1_000_000;

/// Inline dynamic sanitizer selector for `--sanitize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SanitizeMode {
    /// AddressSanitizer-lite (heap redzone/quarantine).
    Asan,
    /// MemorySanitizer-lite (uninitialized-byte reads).
    Msan,
    /// AArch64 Memory Tagging Extension (MTE-lite).
    Mte,
    /// Shadow Call Stack (return-address integrity).
    Scs,
    /// ThreadSanitizer 4-byte-granule data-race detector (`TSan4B`).
    Tsan,
    /// UndefinedBehaviorSanitizer checker (`UBSan`).
    Ubsan,
    /// LeakSanitizer conservative post-run heap leak scanner (`LSan`).
    Lsan,
}

impl SanitizeMode {
    /// Parse a `--sanitize` mode string (`asan`, `msan`, `mte`, `scs`, `tsan`, `ubsan`, `lsan`).
    pub fn parse(raw: &str) -> Result<Self, CliError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "asan" => Ok(Self::Asan),
            "msan" => Ok(Self::Msan),
            "mte" => Ok(Self::Mte),
            "scs" => Ok(Self::Scs),
            "tsan" => Ok(Self::Tsan),
            "ubsan" => Ok(Self::Ubsan),
            "lsan" => Ok(Self::Lsan),
            other => Err(CliError::usage(format!(
                "invalid --sanitize `{other}` (expected asan, msan, mte, scs, tsan, ubsan, or lsan)"
            ))),
        }
    }

    /// Parse a comma-separated list of `--sanitize` modes (e.g. `asan,lsan`, `asan,ubsan`).
    pub fn parse_list(raw: &str) -> Result<Vec<Self>, CliError> {
        let mut out = Vec::new();
        for part in raw.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                return Err(CliError::usage(format!(
                    "empty entry in --sanitize `{raw}` (expected comma-separated asan, msan, mte, scs, tsan, ubsan, lsan)"
                )));
            }
            let mode = Self::parse(trimmed)?;
            if !out.contains(&mode) {
                out.push(mode);
            }
        }
        if out.is_empty() {
            return Err(CliError::usage(
                "--sanitize requires at least one sanitizer mode",
            ));
        }
        Ok(out)
    }

    /// Return the canonical lowercase identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Asan => "asan",
            Self::Msan => "msan",
            Self::Mte => "mte",
            Self::Scs => "scs",
            Self::Tsan => "tsan",
            Self::Ubsan => "ubsan",
            Self::Lsan => "lsan",
        }
    }
}

/// Shared execution observability options accepted by both `gndli emu` and `gndli sys`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EmuObservabilityFlags {
    /// Enable syscall tracing (`raw`, `decode`, or `summary`; bare `--strace` selects `summary`).
    pub strace: Option<String>,
    /// Record and report executed basic-block ranges.
    pub trace_blocks: bool,
    /// Write a standard DrCov v2 coverage file to this path.
    pub drcov: Option<PathBuf>,
    /// Report cumulative JIT execution/cache counters.
    pub jit_stats: bool,
    /// Record execution inside a time-travel debugging (TTD) session.
    pub record_ttd: bool,
    /// `true` when `--record-ttd=false` was explicitly passed (checked by `sys --gdb`).
    pub record_ttd_explicit_false: bool,
    /// Enable Tier-0 taint propagation tracking.
    pub taint: bool,
    /// Register names seeded as `BitExact` taint sources before execution (`--taint-reg`).
    pub taint_regs: Vec<String>,
    /// Register names checked as `BitExact` taint sinks after execution (`--taint-sink-reg`).
    pub taint_sink_regs: Vec<String>,
    /// Primary (first) dynamic sanitizer when `--sanitize` is supplied.
    pub sanitize: Option<SanitizeMode>,
    /// Ordered unique list of dynamic sanitizers from comma-separated `--sanitize`.
    pub sanitize_modes: Vec<SanitizeMode>,
    /// Optional allocator hook policy (`native`, `redzone`, `guard`, or `guard-underflow`).
    pub alloc_mode: Option<String>,
    /// Enable Tier-2 stripped-binary allocator heuristic discovery (`--deep-alloc-detect`).
    pub deep_alloc_detect: bool,
    /// Repeatable `--alloc-fn <symbol|0xaddr>=<kind>[:<family>]` overrides.
    pub alloc_fns: Vec<String>,
    /// Enable pointer-alignment checks in UBSan (`--ubsan-align`).
    pub ubsan_align: bool,
    /// Trap synchronously on the first UBSan violation (`--ubsan-trap`).
    pub ubsan_trap: bool,
    /// Record library/PLT import call sites encountered during execution (`--ltrace`).
    pub ltrace: bool,
    /// Report unvisited branch-target frontier addresses (`--frontiers`).
    pub frontiers: bool,
    /// Dump executed basic-block ranges and summary (`--dump-blocks`).
    pub dump_blocks: bool,
    /// Emit extended JIT tier/cache diagnostic counters (`--jit-debug`).
    pub jit_debug: bool,
    /// Optional vulnerability-class or `G19` microarchitectural focus tag (`--attack MODE`).
    pub attack: Option<String>,
    /// Optional sandboxed Lua 5.4 script path (`--lua-script PATH` or `--lua-path PATH`).
    ///
    /// Allowed under `--secure` when built with non-JIT `--features lua` (rejected under
    /// `--features lua-jit`).
    pub lua_script: Option<PathBuf>,
    /// Optional per-invocation Lua fuel cap (`--lua-fuel N`, defaults to [`DEFAULT_LUA_FUEL`]).
    pub lua_fuel: Option<u64>,
    /// Enable `cit-lua`'s pure in-memory virtual filesystem and `coroutine` (`--lua-memfs`).
    pub lua_memfs: bool,
    /// Optional host directory confining Lua `io.*` and `require(...)` (`--lua-dir DIR`).
    ///
    /// Rejected under `--secure`.
    pub lua_dir: Option<PathBuf>,
}

impl EmuObservabilityFlags {
    /// Return the configured `--lua-fuel` cap or [`DEFAULT_LUA_FUEL`] (`1_000_000`).
    #[must_use]
    pub const fn effective_lua_fuel(&self) -> u64 {
        match self.lua_fuel {
            Some(fuel) => fuel,
            None => DEFAULT_LUA_FUEL,
        }
    }

    /// Validate mutual consistency of `--lua-script`, `--lua-fuel`, `--lua-memfs`, and `--lua-dir`.
    pub fn validate_lua_flags(&self) -> Result<(), CliError> {
        if self.lua_fuel.is_some() && self.lua_script.is_none() {
            return Err(CliError::usage(
                "--lua-fuel requires --lua-script or --lua-path",
            ));
        }
        if self.lua_memfs && self.lua_script.is_none() {
            return Err(CliError::usage(
                "--lua-memfs requires --lua-script or --lua-path",
            ));
        }
        if self.lua_dir.is_some() && self.lua_script.is_none() {
            return Err(CliError::usage(
                "--lua-dir requires --lua-script or --lua-path",
            ));
        }
        if self.lua_memfs && self.lua_dir.is_some() {
            return Err(CliError::usage(
                "--lua-memfs and --lua-dir are mutually exclusive",
            ));
        }
        Ok(())
    }

    /// Resolve the configured [`gndli_agent::lua_bridge::LuaIoMode`].
    #[cfg(feature = "lua")]
    #[must_use]
    pub fn lua_io_mode(&self) -> gndli_agent::lua_bridge::LuaIoMode {
        if let Some(ref dir) = self.lua_dir {
            gndli_agent::lua_bridge::LuaIoMode::ScopedDir(dir.clone())
        } else if self.lua_memfs {
            gndli_agent::lua_bridge::LuaIoMode::Memory
        } else {
            gndli_agent::lua_bridge::LuaIoMode::Sandboxed
        }
    }

    /// Return the comma-joined `--sanitize` specification, if any modes are active.
    #[must_use]
    pub fn sanitize_csv(&self) -> Option<String> {
        if !self.sanitize_modes.is_empty() {
            let parts: Vec<&'static str> = self.sanitize_modes.iter().map(|m| m.as_str()).collect();
            return Some(parts.join(","));
        }
        self.sanitize.map(|m| m.as_str().to_string())
    }
}

/// Attempt to consume one observability flag into `obs`.
///
/// Returns `Ok(true)` if `flag` matched an observability option, `Ok(false)` otherwise.
pub(crate) fn try_parse_obs_flag(
    obs: &mut EmuObservabilityFlags,
    flag: &str,
    inline: Option<&str>,
    iter: &mut std::slice::Iter<'_, String>,
) -> Result<bool, CliError> {
    match flag {
        "--strace" => {
            let mode = match inline {
                None => "summary".to_string(),
                Some(raw) => {
                    let lower = raw.trim().to_ascii_lowercase();
                    if !matches!(lower.as_str(), "raw" | "decode" | "summary") {
                        return Err(CliError::usage(format!(
                            "invalid --strace mode `{raw}` (expected raw, decode, or summary)"
                        )));
                    }
                    lower
                }
            };
            obs.strace = Some(mode);
            Ok(true)
        }
        "--trace-blocks" => {
            obs.trace_blocks = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
            Ok(true)
        }
        "--drcov" => {
            obs.drcov = Some(PathBuf::from(take_val(flag, inline, iter)?));
            Ok(true)
        }
        "--jit-stats" => {
            obs.jit_stats = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
            Ok(true)
        }
        "--record-ttd" => {
            let val = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
            obs.record_ttd = val;
            obs.record_ttd_explicit_false = !val;
            Ok(true)
        }
        "--taint" => {
            obs.taint = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
            Ok(true)
        }
        "--taint-reg" => {
            let raw = take_val(flag, inline, iter)?;
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(CliError::usage(
                    "--taint-reg requires a non-empty register name",
                ));
            }
            obs.taint_regs.push(trimmed.to_string());
            Ok(true)
        }
        "--taint-sink-reg" => {
            let raw = take_val(flag, inline, iter)?;
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(CliError::usage(
                    "--taint-sink-reg requires a non-empty register name",
                ));
            }
            obs.taint_sink_regs.push(trimmed.to_string());
            Ok(true)
        }
        "--sanitize" => {
            let modes = SanitizeMode::parse_list(&take_val(flag, inline, iter)?)?;
            for m in modes {
                if !obs.sanitize_modes.contains(&m) {
                    obs.sanitize_modes.push(m);
                }
            }
            obs.sanitize = obs.sanitize_modes.first().copied();
            Ok(true)
        }
        "--alloc-mode" => {
            let mode = take_val(flag, inline, iter)?.trim().to_ascii_lowercase();
            if !matches!(
                mode.as_str(),
                "native" | "redzone" | "guard" | "guard-underflow" | "guard_underflow"
            ) {
                return Err(CliError::usage(format!(
                    "invalid --alloc-mode `{mode}` (expected native, redzone, guard, or guard-underflow)"
                )));
            }
            obs.alloc_mode = Some(if mode == "guard_underflow" {
                "guard-underflow".to_string()
            } else {
                mode
            });
            Ok(true)
        }
        "--deep-alloc-detect" => {
            obs.deep_alloc_detect = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
            Ok(true)
        }
        "--alloc-fn" => {
            let raw = take_val(flag, inline, iter)?;
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(CliError::usage(
                    "--alloc-fn requires a non-empty `<symbol|0xaddr>=<kind>[:<family>]` spec",
                ));
            }
            obs.alloc_fns.push(trimmed.to_string());
            Ok(true)
        }
        "--ubsan-align" => {
            obs.ubsan_align = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
            Ok(true)
        }
        "--ubsan-trap" => {
            obs.ubsan_trap = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
            Ok(true)
        }
        "--ltrace" => {
            obs.ltrace = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
            Ok(true)
        }
        "--frontiers" => {
            obs.frontiers = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
            Ok(true)
        }
        "--dump-blocks" => {
            obs.dump_blocks = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
            Ok(true)
        }
        "--jit-debug" => {
            obs.jit_debug = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
            if obs.jit_debug {
                obs.jit_stats = true;
            }
            Ok(true)
        }
        "--attack" => {
            let mode = take_val(flag, inline, iter)?
                .trim()
                .to_ascii_lowercase()
                .replace('_', "-");
            if !matches!(
                mode.as_str(),
                "none"
                    | "overflow"
                    | "uaf"
                    | "fmt"
                    | "cfi"
                    | "spectre"
                    | "speculation"
                    | "spectre-v1"
                    | "spectre-v2"
                    | "spectre-v4"
                    | "bhi"
                    | "ghostrace"
                    | "lvi"
                    | "mds"
                    | "sls"
                    | "dmp"
                    | "tiktag"
                    | "rowhammer"
                    | "glitch"
                    | "dma-toctou"
                    | "weakmem"
                    | "stale-iotlb"
                    | "ct"
                    | "revizor"
            ) {
                return Err(CliError::usage(format!(
                    "invalid --attack `{mode}` (expected none, rowhammer, weakmem, glitch, ct, spectre, speculation, dma-toctou, stale-iotlb, or revizor)"
                )));
            }
            obs.attack = Some(mode);
            Ok(true)
        }
        "--lua-script" | "--lua-path" => {
            let raw = take_val(flag, inline, iter)?;
            if raw.trim().is_empty() {
                return Err(CliError::usage(format!("{flag} requires a non-empty path")));
            }
            if obs.lua_script.is_some() {
                return Err(CliError::usage(
                    "specify at most one of --lua-script or --lua-path",
                ));
            }
            obs.lua_script = Some(PathBuf::from(raw));
            Ok(true)
        }
        "--lua-fuel" => {
            let raw = take_val(flag, inline, iter)?;
            let fuel = parse_u64(&raw, flag)?;
            if fuel == 0 {
                return Err(CliError::usage("--lua-fuel must be > 0"));
            }
            obs.lua_fuel = Some(fuel);
            Ok(true)
        }
        "--lua-memfs" => {
            obs.lua_memfs = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
            Ok(true)
        }
        "--lua-dir" => {
            let raw = take_val(flag, inline, iter)?;
            if raw.trim().is_empty() {
                return Err(CliError::usage("--lua-dir requires a non-empty directory"));
            }
            if obs.lua_dir.is_some() {
                return Err(CliError::usage("specify at most one --lua-dir"));
            }
            obs.lua_dir = Some(PathBuf::from(raw));
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub(crate) fn emit_gdb_bound<W: Write, E: Write>(
    bound: std::net::SocketAddr,
    is_loopback: bool,
    json_mode: bool,
    out: &mut W,
    err: &mut E,
) -> Result<(), AgentError> {
    if !is_loopback {
        writeln!(
            err,
            "warning: GDB RSP server bound to non-loopback address {bound}"
        )?;
        err.flush()?;
    }
    if json_mode {
        let dto = GdbListeningDto {
            status: "listening",
            protocol: "gdb-rsp",
            bind: bound.to_string(),
            loopback: is_loopback,
        };
        serde_json::to_writer(&mut *out, &dto)?;
        writeln!(out)?;
    } else {
        writeln!(out, "gdb listening on {bound}")?;
    }
    out.flush()?;
    Ok(())
}
