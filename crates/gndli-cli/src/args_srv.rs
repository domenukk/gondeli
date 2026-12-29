// SPDX-License-Identifier: MIT OR Apache-2.0
//! Argument parsers for `sys` and server subcommands (`mcp`, `collab`, `web`).

#![forbid(unsafe_code)]

use std::path::PathBuf;

use gndli_agent::sandbox::parse_strict_bool;
use gndli_agent::{McpProfile, ToolGroup};

use crate::args::{
    CliCommand, CollabArgs, DEFAULT_MCP_MAX_BYTES, DEFAULT_SYS_QUANTA, DisplaySize,
    EmuObservabilityFlags, MAX_DISPLAY_HEIGHT, MAX_DISPLAY_WIDTH, McpArgs, SysArgs, SysBoard,
    WebArgs, parse_hex_u64, parse_u64, parse_usize, reject_extra, split_flag, take_positional,
    take_val,
};
use crate::args_sub::GlobalPolicy;
use crate::error::CliError;
use crate::obs::try_parse_obs_flag;
use crate::web_srv::{DEFAULT_STATIC_DIR, DEFAULT_WEB_BIND};
use crate::ws_relay::{DEFAULT_BIND_ADDR, DEFAULT_MAX_CLIENTS};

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
    if obs.lua_fuel.is_some() && obs.lua_script.is_none() {
        return Err(CliError::usage(
            "--lua-fuel requires --lua-script or --lua-path",
        ));
    }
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
