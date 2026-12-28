// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-external-dependency CLI runner and loopback `/workbench/ws` streamer for
//! Gondeli's decoupled `platforms/` sub-workspace.
//!
//! Supports listing all 38 cataloged platforms (`--list`), stepping a ROM headless
//! and dumping a binary `P6` PPM framebuffer (`--headless --frames N --out-ppm`),
//! and streaming live `GDFB`/`GDAU` binary frames while receiving `GDIN` input over
//! a loopback-only RFC 6455 `/workbench/ws` endpoint.

#![forbid(unsafe_code)]

use std::fmt;
use std::io::{self, Write};
use std::path::Path;

use gndli_plat_registry::{all_specs, create_machine, detect_rom};
use gndli_plat_sdk::{GdauFrame, MAX_GDAU_CHANNELS, PlatformId, PlatformMachine, PlatformMaturity};

mod args;
mod io_safe;
mod ppm;
mod server;
mod sha1;
mod ws;

pub use args::{
    CliCommand, DEFAULT_BIND, DEFAULT_FPS, HeadlessConfig, MAX_FPS, MAX_HEADLESS_FRAMES,
    USAGE_TEXT, parse_args, resolve_platform,
};
pub use io_safe::{MAX_ROM_FILE_BYTES, read_rom_safe};
pub use ppm::{encode_ppm_p6, write_ppm_safe};
pub use server::{
    MAX_WORKBENCH_FRAME_BYTES, MAX_WORKBENCH_RX_BYTES, ServerConfig, ServerHandle,
    WORKBENCH_PROTOCOL, WORKBENCH_WS_PATH, start_server,
};
pub use sha1::{base64_encode, sha1, websocket_accept};
pub use ws::{OP_BIN, OP_CLOSE, OP_PING, OP_PONG, OP_TEXT, WsFrame, write_raw_frame};

/// Error returned by CLI argument parsing, file I/O, emulation, or server operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliError {
    message: String,
}

impl CliError {
    /// Creates a new [`CliError`] carrying `message`.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Returns the human-readable error message.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CliError {}

/// Formats the complete 38-platform catalog with honest maturity counts.
#[must_use]
pub fn format_platform_list() -> String {
    let specs = all_specs();
    let mut full = 0usize;
    let mut core_only = 0usize;
    let mut catalog_only = 0usize;
    let mut out = String::with_capacity(2_048);
    for spec in specs {
        match spec.maturity {
            PlatformMaturity::Full => full += 1,
            PlatformMaturity::CoreOnly => core_only += 1,
            PlatformMaturity::CatalogOnly => catalog_only += 1,
        }
        let line = format!(
            "{:<14} {:<12} {:>4}x{:<4} {:>6} Hz {}ch  {}\n",
            spec.id.slug(),
            spec.maturity.as_str(),
            spec.width,
            spec.height,
            spec.audio_hz,
            spec.audio_channels,
            spec.name,
        );
        out.push_str(&line);
    }
    let summary = format!(
        "Total: {} (Full: {full}, CoreOnly: {core_only}, CatalogOnly: {catalog_only})\n",
        specs.len()
    );
    out.push_str(&summary);
    out
}

/// Summary returned after a successful headless execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadlessSummary {
    /// Executed platform identifier.
    pub platform: PlatformId,
    /// Number of frames stepped.
    pub frames: u32,
    /// Total CPU cycles executed across all frames.
    pub cycles: u64,
    /// Output framebuffer width in pixels.
    pub width: u32,
    /// Output framebuffer height in pixels.
    pub height: u32,
    /// Total interleaved audio samples produced across all frames.
    pub audio_samples: usize,
    /// Audio channel count validated for `GDAU` framing.
    pub audio_channels: u16,
}

/// Loads a ROM image safely and constructs its runnable [`PlatformMachine`].
pub fn load_machine(
    rom_path: &Path,
    explicit_platform: Option<PlatformId>,
) -> Result<Box<dyn PlatformMachine>, CliError> {
    let rom = read_rom_safe(rom_path)?;
    let platform = match explicit_platform {
        Some(id) => id,
        None => detect_rom(&rom).map(|meta| meta.platform).map_err(|err| {
            CliError::new(format!(
                "could not auto-detect platform ({err}); pass --platform <id>"
            ))
        })?,
    };
    let mut machine = create_machine(platform)
        .map_err(|err| CliError::new(format!("cannot create machine: {err}")))?;
    machine
        .load_rom(&rom)
        .map_err(|err| CliError::new(format!("failed to load ROM: {err}")))?;
    Ok(machine)
}

/// Executes a platform machine headless for `config.frames` frames and writes a `P6` PPM.
pub fn run_headless(config: &HeadlessConfig) -> Result<HeadlessSummary, CliError> {
    let mut machine = load_machine(&config.rom_path, config.platform)?;
    let channels = config
        .audio_channels
        .unwrap_or_else(|| machine.audio_channels());
    if channels == 0 || channels > MAX_GDAU_CHANNELS {
        return Err(CliError::new(format!(
            "audio channels {channels} out of range 1..={MAX_GDAU_CHANNELS}"
        )));
    }
    let spec = *machine.spec();
    let mut total_cycles = 0u64;
    let mut total_samples = 0usize;
    for _ in 0..config.frames {
        let cycles = machine
            .step_frame()
            .map_err(|err| CliError::new(format!("emulation error: {err}")))?;
        total_cycles = total_cycles.saturating_add(cycles);
        let pcm = machine.drain_audio_i16();
        let aligned = pcm.len() - (pcm.len() % usize::from(channels));
        if aligned > 0 {
            let _encoded = GdauFrame::encode_slice(spec.audio_hz, channels, &pcm[..aligned])
                .map_err(|err| CliError::new(format!("invalid GDAU frame: {err}")))?;
            total_samples = total_samples.saturating_add(aligned);
        }
    }
    write_ppm_safe(
        &config.out_ppm,
        spec.width,
        spec.height,
        machine.framebuffer_rgba(),
    )?;
    Ok(HeadlessSummary {
        platform: spec.id,
        frames: config.frames,
        cycles: total_cycles,
        width: spec.width,
        height: spec.height,
        audio_samples: total_samples,
        audio_channels: channels,
    })
}

/// Parses CLI arguments and executes the selected command, writing normal output to stdout.
pub fn run_args<I: IntoIterator<Item = String>>(args: I) -> Result<(), CliError> {
    let cmd = parse_args(args)?;
    let mut stdout = io::stdout();
    match cmd {
        CliCommand::Help => {
            stdout
                .write_all(USAGE_TEXT.as_bytes())
                .and_then(|()| stdout.flush())
                .map_err(|err| CliError::new(format!("stdout write failed: {err}")))?;
            Ok(())
        }
        CliCommand::List => {
            let listing = format_platform_list();
            stdout
                .write_all(listing.as_bytes())
                .and_then(|()| stdout.flush())
                .map_err(|err| CliError::new(format!("stdout write failed: {err}")))?;
            Ok(())
        }
        CliCommand::Headless(cfg) => {
            let summary = run_headless(&cfg)?;
            let line = format!(
                "rendered {} frame(s) of {} ({}x{}, {} cycles, {} audio samples @ {}ch) -> {}\n",
                summary.frames,
                summary.platform.slug(),
                summary.width,
                summary.height,
                summary.cycles,
                summary.audio_samples,
                summary.audio_channels,
                cfg.out_ppm.display(),
            );
            stdout
                .write_all(line.as_bytes())
                .and_then(|()| stdout.flush())
                .map_err(|err| CliError::new(format!("stdout write failed: {err}")))?;
            Ok(())
        }
        CliCommand::Serve {
            rom_path,
            platform,
            config,
        } => {
            let machine = load_machine(&rom_path, platform)?;
            let slug = machine.spec().id.slug();
            let handle = start_server(machine, config)?;
            let line = format!(
                "listening ws://{}{WORKBENCH_WS_PATH} ({slug})\n",
                handle.addr()
            );
            stdout
                .write_all(line.as_bytes())
                .and_then(|()| stdout.flush())
                .map_err(|err| CliError::new(format!("stdout write failed: {err}")))?;
            handle.join()
        }
    }
}
