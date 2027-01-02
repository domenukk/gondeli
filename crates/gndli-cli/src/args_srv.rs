// SPDX-License-Identifier: MIT OR Apache-2.0
//! Argument parsers for `sys` and server subcommands (`mcp`, `collab`, `web`).

#![forbid(unsafe_code)]

use std::path::PathBuf;

use gndli_agent::sandbox::parse_strict_bool;
use gndli_agent::{DecompilePolicy, McpProfile, SandboxMode, ToolGroup};

use crate::args::{
    CliCommand, CollabArgs, DEFAULT_MCP_MAX_BYTES, DEFAULT_SYS_QUANTA, EmuObservabilityFlags,
    McpArgs, WebArgs, parse_hex_u64, parse_u64, parse_usize, reject_extra, split_flag,
    take_positional, take_val,
};
use crate::args_sub::GlobalPolicy;
use crate::error::CliError;
use crate::obs::try_parse_obs_flag;
use crate::web_srv::{DEFAULT_STATIC_DIR, DEFAULT_WEB_BIND};
use crate::ws_relay::{DEFAULT_BIND_ADDR, DEFAULT_MAX_CLIENTS};

/// Default display width when `gndli sys --workbench-ws` is enabled without `--display`.
pub const DEFAULT_DISPLAY_WIDTH: u32 = 640;

/// Default display height when `gndli sys --workbench-ws` is enabled without `--display`.
pub const DEFAULT_DISPLAY_HEIGHT: u32 = 480;

/// Maximum supported `gndli sys --display` width in pixels.
pub const MAX_DISPLAY_WIDTH: u32 = 1_920;

/// Maximum supported `gndli sys --display` height in pixels.
pub const MAX_DISPLAY_HEIGHT: u32 = 1_080;

/// Parsed `WxH` display resolution for `gndli sys --display`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplaySize {
    /// Width in pixels (`1..=1920`).
    pub width: u32,
    /// Height in pixels (`1..=1080`).
    pub height: u32,
}

impl Default for DisplaySize {
    fn default() -> Self {
        Self {
            width: DEFAULT_DISPLAY_WIDTH,
            height: DEFAULT_DISPLAY_HEIGHT,
        }
    }
}

/// Supported full-system board presets for the `sys` subcommand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysBoard {
    /// AArch64 virt machine (EL1).
    Aarch64Virt,
    /// AArch64 virt hypervisor machine (EL2 + Stage-2 + vGIC).
    Aarch64VirtEl2,
    /// ARMv7-A 32-bit virt machine.
    ArmVirt,
    /// RISC-V 64-bit virt machine.
    Riscv64Virt,
    /// ARM Cortex-M33 with TrustZone.
    CortexM33Tz,
    /// Dual-chip SoC preset.
    DualChipSoc,
    /// x86_64 PC preset (RAM, NS16550A/COM1, LAPIC, I/O APIC, paging, SMM).
    X86_64Pc,
}

impl SysBoard {
    pub(crate) fn parse(raw: &str) -> Result<Self, CliError> {
        match raw.to_ascii_lowercase().as_str() {
            "aarch64_virt" => Ok(Self::Aarch64Virt),
            "aarch64_virt_el2" => Ok(Self::Aarch64VirtEl2),
            "arm_virt" => Ok(Self::ArmVirt),
            "riscv64_virt" => Ok(Self::Riscv64Virt),
            "cortex_m33_tz" => Ok(Self::CortexM33Tz),
            "dual_chip_soc" => Ok(Self::DualChipSoc),
            "x86_64_pc" => Ok(Self::X86_64Pc),
            other => Err(CliError::usage(format!(
                "unknown board `{other}` (expected aarch64_virt, aarch64_virt_el2, arm_virt, riscv64_virt, cortex_m33_tz, dual_chip_soc, or x86_64_pc)"
            ))),
        }
    }

    /// Return the canonical board identifier expected by `gndli-agent` / `gndli-system`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Aarch64Virt => "aarch64_virt",
            Self::Aarch64VirtEl2 => "aarch64_virt_el2",
            Self::ArmVirt => "arm_virt",
            Self::Riscv64Virt => "riscv64_virt",
            Self::CortexM33Tz => "cortex_m33_tz",
            Self::DualChipSoc => "dual_chip_soc",
            Self::X86_64Pc => "x86_64_pc",
        }
    }
}

/// Options for `gndli sys`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SysArgs {
    /// Board preset to boot.
    pub board: SysBoard,
    /// Optional raw image file loaded into the board.
    pub image: Option<PathBuf>,
    /// Optional Linux kernel image (`--kernel PATH`).
    pub kernel: Option<PathBuf>,
    /// Optional Linux initrd/initramfs image (`--initrd PATH`).
    pub initrd: Option<PathBuf>,
    /// Optional Linux kernel command line (`--cmdline STR`).
    pub cmdline: Option<String>,
    /// Optional custom Flattened Device Tree (`.dtb`) path (`--dtb PATH`).
    pub dtb: Option<PathBuf>,
    /// Optional SMP vCPU count (`--smp N`, `1..=64`).
    pub smp: Option<u32>,
    /// Optional execution mode override (`--exec-mode el1|el2` or `--el2`).
    pub exec_mode: Option<String>,
    /// Optional entry address override.
    pub entry: Option<u64>,
    /// Number of execution quanta to run (`0` runs unbounded in interactive mode).
    pub quanta: u64,
    /// Optional total instruction step budget across all chips (`--max-steps N`).
    pub max_steps: Option<u64>,
    /// Optional wall-clock execution timeout in milliseconds (`--timeout-ms MS`).
    pub timeout_ms: Option<u64>,
    /// Optional guest RAM cap in MiB (`--max-ram-mb MB`).
    pub max_ram_mb: Option<u64>,
    /// Optional host TAP interface (`--tap IFACE`; forbidden under `--secure`).
    pub tap: Option<String>,
    /// Enable host SLIRP network egress (`--slirp`; forbidden under `--secure`).
    pub slirp: bool,
    /// Optional host 9p directory share (`--share-9p DIR[:ro|:rw]`; forbidden under `--secure`).
    pub share_9p: Option<String>,
    /// Enable Tier-1/2 JIT (`ChipConfig::use_jit`) on the board chips.
    pub jit: bool,
    /// Optional TCP bind address (`<host:port>`, default loopback) for GDB RSP + TTD over MMIO.
    pub gdb: Option<String>,
    /// Optional output directory for synthetic DWARF source sidecars (`.c` + `.debug.elf` + `load.gdb`).
    pub gdb_source: Option<PathBuf>,
    /// Optional native `GndliPluginV1` `cdylib` peripheral plugin specs (`PATH` or `PATH@0xADDR`).
    pub plugins: Vec<String>,
    /// Optional loopback bind address (`HOST:PORT`) exposing `/workbench/ws` for live `VirtioGpu`
    /// `GDFB` frames, serial `GDTX`, and `GDKB`/`GDPT` input (default `640x480`; forbidden under `--secure`).
    pub workbench_ws: Option<String>,
    /// Run interactively in short slices until guest halt/shutdown, sleeping briefly when idle on WFI.
    pub interactive: bool,
    /// Optional display resolution (`WxH`, defaults to `640x480` when `--workbench-ws` or `--simplefb` is set).
    pub display: Option<DisplaySize>,
    /// Also attach/poll a RAM-backed `SimpleFb` framebuffer (XRGB8888 -> RGBA8888).
    pub simplefb: bool,
    /// Optional SLEIGH processor directory override.
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory.
    pub cache: Option<PathBuf>,
    /// Shared observability flags.
    pub obs: EmuObservabilityFlags,
    /// Enable kernel AddressSanitizer (`--kasan`) shadow-byte checks on guest RAM accesses.
    pub kasan: bool,
    /// Enable kernel MemorySanitizer (`--kmsan`) uninitialized-read checks on guest RAM accesses.
    pub kmsan: bool,
    /// Enable kernel ThreadSanitizer (`--ktsan`) cross-chip data-race detection.
    pub ktsan: bool,
    /// Enable kernel memory leak scanner (`--kmemleak`) sweep at boot completion.
    pub kmemleak: bool,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
    /// Active decompilation policy (`--no-decompile`), gating `--gdb-source` and `monitor decomp`.
    pub decompile_policy: DecompilePolicy,
}

fn parse_display_size(raw: &str) -> Result<DisplaySize, CliError> {
    let trimmed = raw.trim();
    let Some((w_str, h_str)) = trimmed.split_once(['x', 'X']) else {
        return Err(CliError::usage(format!(
            "invalid --display `{raw}` (expected WxH, e.g. 640x480)"
        )));
    };
    let width: u32 = w_str
        .parse()
        .map_err(|_err| CliError::usage(format!("invalid --display width `{w_str}`")))?;
    let height: u32 = h_str
        .parse()
        .map_err(|_err| CliError::usage(format!("invalid --display height `{h_str}`")))?;
    if width == 0 || height == 0 || width > MAX_DISPLAY_WIDTH || height > MAX_DISPLAY_HEIGHT {
        return Err(CliError::usage(format!(
            "--display {width}x{height} out of range (1..={MAX_DISPLAY_WIDTH} x 1..={MAX_DISPLAY_HEIGHT})"
        )));
    }
    Ok(DisplaySize { width, height })
}

const MAX_SYS_SMP_CPUS: u32 = 64;

pub(crate) fn parse_sys(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut image = None;
    let mut kernel = None;
    let mut initrd = None;
    let mut cmdline = None;
    let mut dtb = None;
    let mut smp = None;
    let mut exec_mode = None;
    let mut el2 = false;
    let mut entry = None;
    let mut quanta = DEFAULT_SYS_QUANTA;
    let mut max_steps = None;
    let mut timeout_ms = None;
    let mut max_ram_mb = None;
    let mut tap = None;
    let mut slirp = false;
    let mut share_9p = None;
    let mut jit = false;
    let mut gdb = None;
    let mut gdb_source = None;
    let mut plugins = Vec::new();
    let mut workbench_ws = None;
    let mut interactive = false;
    let mut display = None;
    let mut simplefb = false;
    let mut sleigh_dir = None;
    let mut cache = None;
    let mut obs = EmuObservabilityFlags::default();
    let mut kasan = false;
    let mut kmsan = false;
    let mut ktsan = false;
    let mut kmemleak = false;
    let mut pos = Vec::new();
    let mut literal = false;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if !literal && arg == "--" {
            literal = true;
            continue;
        }
        if !literal && arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--image" => image = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--kernel" => kernel = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--initrd" => initrd = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--cmdline" => cmdline = Some(take_val(flag, inline, &mut iter)?),
                "--dtb" => dtb = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--el2" => el2 = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--smp" => {
                    let raw = parse_u64(&take_val(flag, inline, &mut iter)?, flag)?;
                    let n = match u32::try_from(raw) {
                        Ok(v) if (1..=MAX_SYS_SMP_CPUS).contains(&v) => v,
                        Ok(_oob) => {
                            return Err(CliError::usage(format!(
                                "--smp must be in 1..={MAX_SYS_SMP_CPUS} (got {raw})"
                            )));
                        }
                        Err(_overflow) => {
                            return Err(CliError::usage(format!(
                                "--smp must be in 1..={MAX_SYS_SMP_CPUS} (got {raw})"
                            )));
                        }
                    };
                    smp = Some(n);
                }
                "--exec-mode" => {
                    let raw = take_val(flag, inline, &mut iter)?
                        .trim()
                        .to_ascii_lowercase();
                    if !matches!(raw.as_str(), "el1" | "el2") {
                        return Err(CliError::usage(format!(
                            "invalid --exec-mode `{raw}` (expected el1 or el2)"
                        )));
                    }
                    exec_mode = Some(raw);
                }
                "--entry" => {
                    entry = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?);
                }
                "--quanta" => quanta = parse_u64(&take_val(flag, inline, &mut iter)?, flag)?,
                "--max-steps" => {
                    let v = parse_u64(&take_val(flag, inline, &mut iter)?, flag)?;
                    if v == 0 {
                        return Err(CliError::usage("--max-steps must be > 0"));
                    }
                    max_steps = Some(v);
                }
                "--timeout-ms" => {
                    let v = parse_u64(&take_val(flag, inline, &mut iter)?, flag)?;
                    if v == 0 {
                        return Err(CliError::usage("--timeout-ms must be > 0"));
                    }
                    timeout_ms = Some(v);
                }
                "--max-ram-mb" => {
                    let v = parse_u64(&take_val(flag, inline, &mut iter)?, flag)?;
                    if v == 0 {
                        return Err(CliError::usage("--max-ram-mb must be > 0"));
                    }
                    max_ram_mb = Some(v);
                }
                "--tap" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    if raw.trim().is_empty() {
                        return Err(CliError::usage("--tap requires a non-empty interface name"));
                    }
                    tap = Some(raw);
                }
                "--slirp" => slirp = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--share-9p" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    if raw.trim().is_empty() {
                        return Err(CliError::usage(
                            "--share-9p requires a non-empty directory spec (DIR[:ro|:rw])",
                        ));
                    }
                    share_9p = Some(raw);
                }
                "--jit" => jit = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--gdb" => gdb = Some(take_val(flag, inline, &mut iter)?),
                "--gdb-source" => {
                    gdb_source = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--plugin" => plugins.push(take_val(flag, inline, &mut iter)?),
                "--workbench-ws" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    if raw.trim().is_empty() {
                        return Err(CliError::usage(
                            "--workbench-ws requires a non-empty HOST:PORT",
                        ));
                    }
                    workbench_ws = Some(raw);
                }
                "--interactive" => {
                    interactive = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--display" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    display = Some(parse_display_size(&raw)?);
                }
                "--simplefb" => {
                    simplefb = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--sleigh-dir" => {
                    sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--cache" => cache = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--kasan" => kasan = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--kmsan" => kmsan = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--ktsan" => ktsan = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--kmemleak" => {
                    kmemleak = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    if !try_parse_obs_flag(&mut obs, flag, inline, &mut iter)? {
                        return Err(CliError::usage(format!("unknown option `{flag}` for sys")));
                    }
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    obs.validate_lua_flags()?;
    let mut it = pos.into_iter();
    let mut board = SysBoard::parse(&take_positional(&mut it, "board")?)?;
    reject_extra(&mut it)?;
    if el2 {
        if exec_mode.as_deref() == Some("el1") {
            return Err(CliError::usage("--el2 conflicts with --exec-mode el1"));
        }
        match board {
            SysBoard::Aarch64Virt => board = SysBoard::Aarch64VirtEl2,
            SysBoard::Aarch64VirtEl2 => {}
            other => {
                return Err(CliError::usage(format!(
                    "--el2 requires board `aarch64_virt` or `aarch64_virt_el2` (got `{}`)",
                    other.as_str()
                )));
            }
        }
        exec_mode = Some("el2".to_string());
    }
    Ok(CliCommand::Sys(SysArgs {
        board,
        image,
        kernel,
        initrd,
        cmdline,
        dtb,
        smp,
        exec_mode,
        entry,
        quanta,
        max_steps,
        timeout_ms,
        max_ram_mb,
        tap,
        slirp,
        share_9p,
        jit,
        gdb,
        gdb_source,
        plugins,
        workbench_ws,
        interactive,
        display,
        simplefb,
        sleigh_dir,
        cache,
        obs,
        kasan,
        kmsan,
        ktsan,
        kmemleak,
        json,
        sandbox: policy.sandbox,
        decompile_policy: policy.decompile,
    }))
}

pub(crate) fn parse_mcp(rest: &[String], policy: GlobalPolicy) -> Result<CliCommand, CliError> {
    parse_mcp_with_default(rest, McpProfile::Full, policy)
}

pub(crate) fn parse_mcp_with_default(
    rest: &[String],
    mut profile: McpProfile,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut max_bytes = DEFAULT_MCP_MAX_BYTES;
    let mut sleigh_dir = None;
    let mut cache = None;
    let mut lift_cache_dir = None;
    let mut tools = None;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--max-bytes" => {
                    let v = parse_usize(&take_val(flag, inline, &mut iter)?, flag)?;
                    if v == 0 {
                        return Err(CliError::usage("--max-bytes must be > 0"));
                    }
                    max_bytes = v;
                }
                "--sleigh-dir" => {
                    sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--cache" => cache = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--lift-cache-dir" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    if raw.trim().is_empty() {
                        return Err(CliError::usage("--lift-cache-dir must not be empty"));
                    }
                    lift_cache_dir = Some(PathBuf::from(raw));
                }
                "--profile" => {
                    profile = McpProfile::parse(&take_val(flag, inline, &mut iter)?)
                        .map_err(CliError::usage)?;
                }
                "--tools" => {
                    tools = Some(
                        ToolGroup::parse_list(&take_val(flag, inline, &mut iter)?)
                            .map_err(CliError::usage)?,
                    );
                }
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => return Err(CliError::usage(format!("unknown option `{flag}` for mcp"))),
            }
        } else {
            return Err(CliError::usage(format!("unexpected argument `{arg}`")));
        }
    }
    Ok(CliCommand::Mcp(McpArgs {
        max_bytes,
        sleigh_dir,
        cache,
        lift_cache_dir,
        profile,
        tools,
        sandbox: policy.sandbox,
        decompile_policy: policy.decompile,
    }))
}

pub(crate) fn parse_collab(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut bind = DEFAULT_BIND_ADDR.to_string();
    let mut max_clients = DEFAULT_MAX_CLIENTS;
    let mut project = None;
    let mut token = None;
    let mut allow_origins = Vec::new();
    let mut require_origin = false;
    let mut allow_non_loopback = false;
    let mut max_payload = None;
    let mut rate_limit_per_sec = None;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--bind" => bind = take_val(flag, inline, &mut iter)?,
                "--project" => project = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--token" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    if raw.trim().is_empty() {
                        return Err(CliError::usage("--token must not be empty"));
                    }
                    token = Some(raw);
                }
                "--allow-origin" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    if raw.trim().is_empty() {
                        return Err(CliError::usage("--allow-origin must not be empty"));
                    }
                    allow_origins.push(raw);
                }
                "--require-origin" => {
                    require_origin = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--allow-non-loopback" => {
                    allow_non_loopback =
                        parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--max-payload" => {
                    let v = parse_usize(&take_val(flag, inline, &mut iter)?, flag)?;
                    if v == 0 {
                        return Err(CliError::usage("--max-payload must be > 0"));
                    }
                    max_payload = Some(v);
                }
                "--rate-limit-per-sec" => {
                    let v = parse_u64(&take_val(flag, inline, &mut iter)?, flag)?;
                    let rate = match u32::try_from(v) {
                        Ok(n) if n > 0 => n,
                        Ok(_) => {
                            return Err(CliError::usage(
                                "--rate-limit-per-sec must be in 1..=u32::MAX",
                            ));
                        }
                        Err(_ov) => {
                            return Err(CliError::usage(
                                "--rate-limit-per-sec must be in 1..=u32::MAX",
                            ));
                        }
                    };
                    rate_limit_per_sec = Some(rate);
                }
                "--max-clients" => {
                    let v = parse_usize(&take_val(flag, inline, &mut iter)?, flag)?;
                    if v == 0 {
                        return Err(CliError::usage("--max-clients must be > 0"));
                    }
                    max_clients = v;
                }
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for collab"
                    )));
                }
            }
        } else {
            return Err(CliError::usage(format!("unexpected argument `{arg}`")));
        }
    }
    Ok(CliCommand::Collab(CollabArgs {
        bind,
        max_clients,
        project,
        token,
        allow_origins,
        require_origin,
        allow_non_loopback,
        max_payload,
        rate_limit_per_sec,
        json,
        sandbox: policy.sandbox,
    }))
}

pub(crate) fn parse_web(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut bind = DEFAULT_WEB_BIND.to_string();
    let mut static_dir = PathBuf::from(DEFAULT_STATIC_DIR);
    let mut wasm = None;
    let mut isa_dir = None;
    let mut isa_cache_dir = None;
    let mut kernels_dir = None;
    let mut allow_non_loopback = false;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--bind" => bind = take_val(flag, inline, &mut iter)?,
                "--static-dir" => {
                    static_dir = PathBuf::from(take_val(flag, inline, &mut iter)?);
                }
                "--wasm" => wasm = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--isa-dir" => isa_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--isa-cache-dir" => {
                    isa_cache_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--kernels-dir" => {
                    kernels_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--allow-non-loopback" => {
                    allow_non_loopback =
                        parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => return Err(CliError::usage(format!("unknown option `{flag}` for web"))),
            }
        } else {
            return Err(CliError::usage(format!("unexpected argument `{arg}`")));
        }
    }
    Ok(CliCommand::Web(WebArgs {
        bind,
        static_dir,
        wasm,
        isa_dir,
        isa_cache_dir,
        kernels_dir,
        allow_non_loopback,
        decompile_policy: policy.decompile,
        json,
        sandbox: policy.sandbox,
    }))
}
