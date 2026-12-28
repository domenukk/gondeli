// SPDX-License-Identifier: MIT OR Apache-2.0
//! Hand-rolled CLI argument parser (zero external dependencies).

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;

use gndli_plat_sdk::{MAX_GDAU_CHANNELS, PlatformId};

use crate::CliError;
use crate::server::ServerConfig;

/// Default loopback bind address for `/workbench/ws`.
pub const DEFAULT_BIND: &str = "127.0.0.1:8766";
/// Default streaming frame rate in frames per second.
pub const DEFAULT_FPS: u32 = 60;
/// Maximum allowed streaming frame rate.
pub const MAX_FPS: u32 = 240;
/// Maximum allowed frame count in `--headless` mode.
pub const MAX_HEADLESS_FRAMES: u32 = 36_000;

/// Usage banner printed for `--help` / `-h`.
pub const USAGE_TEXT: &str = "\
gndli-plat-cli — Gondeli clean-room platform runner

USAGE:
  gndli-plat-cli --list
  gndli-plat-cli --rom <path> [--platform <id>] --headless --frames <N> --out-ppm <path> [--audio-channels <ch>]
  gndli-plat-cli --rom <path> [--platform <id>] [--bind <ip:port> | --port <port>] [--fps <1..=240>] [--max-frames <N>] [--audio-channels <ch>]

OPTIONS:
  --list                   List all 38 cataloged platforms with maturity counts
  --rom <path>             Path to ROM image (symlinks rejected)
  --platform <id>          Platform slug, display name, or enum ID (optional if auto-detected)
  --headless               Run headless and write a binary P6 PPM image
  --frames <N>             Number of frames to step in headless mode (1..=36000)
  --out-ppm <path>         Destination path for binary P6 PPM (symlinks rejected)
  --bind <ip:port>         Loopback bind address (default: 127.0.0.1:8766)
  --port <port>            Loopback IPv4 port shorthand for 127.0.0.1:<port>
  --fps <N>                Target frame rate for WS server (default: 60, range 1..=240)
  --max-frames <N>         Stop WS server cleanly after stepping N frames
  --audio-channels <ch>    Override GDAU channel count (default: platform spec)
  -h, --help               Show this help text
";

/// Parsed configuration for `--headless` execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadlessConfig {
    /// Input ROM file path.
    pub rom_path: PathBuf,
    /// Optional explicit platform override.
    pub platform: Option<PlatformId>,
    /// Number of frames to step (`1..=MAX_HEADLESS_FRAMES`).
    pub frames: u32,
    /// Output binary `P6` PPM path.
    pub out_ppm: PathBuf,
    /// Optional `GDAU` audio channel count override.
    pub audio_channels: Option<u16>,
}

/// Top-level command parsed from command-line arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliCommand {
    /// Print usage text.
    Help,
    /// Print the 38-platform catalog and maturity summary.
    List,
    /// Run headless and dump a PPM image.
    Headless(HeadlessConfig),
    /// Run the loopback `/workbench/ws` server.
    Serve {
        /// Input ROM file path.
        rom_path: PathBuf,
        /// Optional explicit platform override.
        platform: Option<PlatformId>,
        /// Loopback server configuration.
        config: ServerConfig,
    },
}

fn normalize_key(raw: &str) -> String {
    raw.bytes()
        .filter(u8::is_ascii_alphanumeric)
        .map(|b| (b as char).to_ascii_lowercase())
        .collect()
}

/// Resolves a platform identifier from slug, display name, or canonical `PlatformId` name.
pub fn resolve_platform(raw: &str) -> Result<PlatformId, CliError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CliError::new("platform identifier must not be empty"));
    }
    if let Some(id) = PlatformId::from_slug(trimmed) {
        return Ok(id);
    }
    let needle = normalize_key(trimmed);
    for id in PlatformId::ALL {
        let spec = id.spec();
        if spec.name.eq_ignore_ascii_case(trimmed)
            || normalize_key(spec.name) == needle
            || normalize_key(&format!("{id:?}")) == needle
        {
            return Ok(id);
        }
    }
    Err(CliError::new(format!(
        "unknown platform `{trimmed}` (run --list to inspect valid slugs)"
    )))
}

fn next_value(flag: &str, iter: &mut std::vec::IntoIter<String>) -> Result<String, CliError> {
    iter.next()
        .ok_or_else(|| CliError::new(format!("missing value for {flag}")))
}

fn parse_loopback_bind(raw: &str) -> Result<SocketAddr, CliError> {
    let addr: SocketAddr = raw
        .parse()
        .map_err(|err| CliError::new(format!("invalid --bind address `{raw}`: {err}")))?;
    if !addr.ip().is_loopback() {
        return Err(CliError::new(format!(
            "refusing non-loopback bind address `{addr}` (only 127.0.0.0/8 and ::1 are allowed)"
        )));
    }
    Ok(addr)
}

/// Parses command-line arguments (excluding `argv[0]`) into a validated [`CliCommand`].
pub fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<CliCommand, CliError> {
    let collected: Vec<String> = args.into_iter().collect();
    if collected.is_empty() {
        return Err(CliError::new(
            "no arguments provided (pass --help, --list, or --rom <path>)",
        ));
    }

    let mut list = false;
    let mut headless = false;
    let mut rom_path: Option<PathBuf> = None;
    let mut platform: Option<PlatformId> = None;
    let mut frames: Option<u32> = None;
    let mut out_ppm: Option<PathBuf> = None;
    let mut bind: Option<SocketAddr> = None;
    let mut port: Option<u16> = None;
    let mut fps = DEFAULT_FPS;
    let mut max_frames: Option<u64> = None;
    let mut audio_channels: Option<u16> = None;

    let mut iter = collected.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(CliCommand::Help),
            "--list" => list = true,
            "--headless" => headless = true,
            "--rom" => {
                let val = next_value("--rom", &mut iter)?;
                rom_path = Some(PathBuf::from(val));
            }
            "--platform" => {
                let val = next_value("--platform", &mut iter)?;
                platform = Some(resolve_platform(&val)?);
            }
            "--frames" => {
                let val = next_value("--frames", &mut iter)?;
                let parsed: u32 = val
                    .parse()
                    .map_err(|err| CliError::new(format!("invalid --frames `{val}`: {err}")))?;
                if parsed == 0 || parsed > MAX_HEADLESS_FRAMES {
                    return Err(CliError::new(format!(
                        "--frames must be in 1..={MAX_HEADLESS_FRAMES}, got {parsed}"
                    )));
                }
                frames = Some(parsed);
            }
            "--out-ppm" => {
                let val = next_value("--out-ppm", &mut iter)?;
                out_ppm = Some(PathBuf::from(val));
            }
            "--bind" => {
                let val = next_value("--bind", &mut iter)?;
                bind = Some(parse_loopback_bind(&val)?);
            }
            "--port" => {
                let val = next_value("--port", &mut iter)?;
                let parsed: u16 = val
                    .parse()
                    .map_err(|err| CliError::new(format!("invalid --port `{val}`: {err}")))?;
                port = Some(parsed);
            }
            "--fps" => {
                let val = next_value("--fps", &mut iter)?;
                let parsed: u32 = val
                    .parse()
                    .map_err(|err| CliError::new(format!("invalid --fps `{val}`: {err}")))?;
                if parsed == 0 || parsed > MAX_FPS {
                    return Err(CliError::new(format!(
                        "--fps must be in 1..={MAX_FPS}, got {parsed}"
                    )));
                }
                fps = parsed;
            }
            "--max-frames" => {
                let val = next_value("--max-frames", &mut iter)?;
                let parsed: u64 = val
                    .parse()
                    .map_err(|err| CliError::new(format!("invalid --max-frames `{val}`: {err}")))?;
                if parsed == 0 {
                    return Err(CliError::new("--max-frames must be >= 1"));
                }
                max_frames = Some(parsed);
            }
            "--audio-channels" => {
                let val = next_value("--audio-channels", &mut iter)?;
                let parsed: u16 = val.parse().map_err(|err| {
                    CliError::new(format!("invalid --audio-channels `{val}`: {err}"))
                })?;
                if parsed == 0 || parsed > MAX_GDAU_CHANNELS {
                    return Err(CliError::new(format!(
                        "--audio-channels must be in 1..={MAX_GDAU_CHANNELS}, got {parsed}"
                    )));
                }
                audio_channels = Some(parsed);
            }
            other => {
                return Err(CliError::new(format!(
                    "unknown argument `{other}` (pass --help for usage)"
                )));
            }
        }
    }

    if list {
        return Ok(CliCommand::List);
    }

    let rom = rom_path.ok_or_else(|| CliError::new("missing required --rom <path>"))?;

    if headless {
        let count = frames.ok_or_else(|| CliError::new("--headless requires --frames <N>"))?;
        let ppm = out_ppm.ok_or_else(|| CliError::new("--headless requires --out-ppm <path>"))?;
        return Ok(CliCommand::Headless(HeadlessConfig {
            rom_path: rom,
            platform,
            frames: count,
            out_ppm: ppm,
            audio_channels,
        }));
    }

    if bind.is_some() && port.is_some() {
        return Err(CliError::new("specify either --bind or --port, not both"));
    }
    let bind_addr = if let Some(addr) = bind {
        addr
    } else if let Some(p) = port {
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), p)
    } else {
        parse_loopback_bind(DEFAULT_BIND)?
    };

    Ok(CliCommand::Serve {
        rom_path: rom,
        platform,
        config: ServerConfig {
            bind_addr,
            fps,
            audio_channels,
            max_frames,
        },
    })
}
