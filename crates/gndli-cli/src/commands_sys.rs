// SPDX-License-Identifier: MIT OR Apache-2.0
//! Full-system boot handler (`gndli sys`) with fail-closed observability checks, interactive
//! slice-by-slice execution, and optional `/workbench/ws` streaming (`GDFB`, `GDTX`, `GDKB`, `GDPT`).

#![forbid(unsafe_code)]

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[cfg(feature = "lua")]
use gndli_agent::LuaRunReport;
use gndli_agent::gndli_system::SimpleFbConfig;
use gndli_agent::gndli_system::sys_sanitizers::{SysSanitizerConfig, SysSanitizerReport};
use gndli_agent::{
    DEFAULT_SECURE_SYS_MAX_RAM_MB, DEFAULT_SECURE_SYS_MAX_STEPS, DEFAULT_SECURE_SYS_TIMEOUT_MS,
    GpuFrame, MAX_LOAD_BYTES, ProjectSession, SysBootRequest, SysGpuSpec, SysInputBatch,
    SysInteractiveConfig, SysInteractiveHooks, SysKeyEvent, SysPointerEvent, SysPointerKind,
    SysSliceStatus,
};
use gndli_loader::LoadOptions;

use crate::args::{DisplaySize, SysArgs, resolve_sleigh_dir_for};
use crate::commands::read_regular_file_bounded_checked;
use crate::commands_v2::check_lua_cli_allowed;
#[cfg(feature = "lua")]
use crate::commands_v2::{load_cli_lua_script, write_lua_text_report};
use crate::dto::{SysJsonOutput, WorkbenchListeningDto};
use crate::error::CliError;
use crate::fs_safe::create_dir_private;
use crate::gdb_source::{
    build_gdb_monitor_handler, emit_gdb_source_sidecars, sys_board_default_load,
};
use crate::obs::{EmuObservabilityFlags, ObsSupport, emit_gdb_bound};
use crate::web_srv::{DEFAULT_STATIC_DIR, WebConfig, WebHandle, WebServer};
use crate::workbench_ws::{
    MAX_SERIAL_FRAME_BYTES, MAX_WORKBENCH_FRAME_BYTES, WorkbenchHub, WorkbenchPointerKind,
};

static SYS_WS_SEQ: AtomicU64 = AtomicU64::new(0);
const IDLE_WFI_SLEEP: Duration = Duration::from_millis(2);

fn reject_unsupported_sys_obs(obs: &EmuObservabilityFlags, has_gdb: bool) -> Result<(), CliError> {
    ObsSupport::SYS.validate(
        obs,
        "gndli sys",
        has_gdb,
        "refusing to ignore or emit a 0-BB trace; use `gndli emu` for user-mode observability",
    )?;
    if let Some(ref atk) = obs.attack
        && !matches!(
            atk.as_str(),
            "none"
                | "glitch"
                | "rowhammer"
                | "weakmem"
                | "spectre"
                | "speculation"
                | "dma-toctou"
                | "stale-iotlb"
                | "revizor"
        )
    {
        return Err(CliError::usage(format!(
            "--attack `{atk}` is not executed by `gndli sys` (supported: none, glitch, rowhammer, weakmem, spectre, dma-toctou, stale-iotlb, revizor)"
        )));
    }
    Ok(())
}

struct EphemeralWeb {
    handle: Option<WebHandle>,
    temp_static: Option<PathBuf>,
    ws_url: Option<String>,
    ui_url: Option<String>,
}

impl EphemeralWeb {
    fn is_stopped(&self) -> bool {
        self.handle.as_ref().is_some_and(|h| !h.is_running())
    }
}

impl Drop for EphemeralWeb {
    fn drop(&mut self) {
        self.handle = None;
        if let Some(ref p) = self.temp_static {
            let _rm = std::fs::remove_dir_all(p);
        }
    }
}

struct PreparedWorkbench {
    hub: Option<Arc<WorkbenchHub>>,
    guard: EphemeralWeb,
}

fn prepare_workbench(
    args: &SysArgs,
    attached_hub: Option<Arc<WorkbenchHub>>,
) -> Result<PreparedWorkbench, CliError> {
    if let Some(h) = attached_hub {
        return Ok(PreparedWorkbench {
            hub: Some(h),
            guard: EphemeralWeb {
                handle: None,
                temp_static: None,
                ws_url: None,
                ui_url: None,
            },
        });
    }
    let Some(ref bind) = args.workbench_ws else {
        return Ok(PreparedWorkbench {
            hub: None,
            guard: EphemeralWeb {
                handle: None,
                temp_static: None,
                ws_url: None,
                ui_url: None,
            },
        });
    };
    let h = Arc::new(WorkbenchHub::new(MAX_WORKBENCH_FRAME_BYTES));
    let default_dir = PathBuf::from(DEFAULT_STATIC_DIR);
    let (static_dir, temp_static) = if default_dir.is_dir() {
        (default_dir, None)
    } else {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        let seq = SYS_WS_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            ".gndli-system-ws-{}-{seq}-{nanos}",
            std::process::id()
        ));
        create_dir_private(&p)?;
        (p.clone(), Some(p))
    };
    let wh = match WebServer::start(
        bind,
        WebConfig {
            static_dir,
            sandbox: args.sandbox,
            workbench_hub: Some(Arc::clone(&h)),
            ..WebConfig::default()
        },
    ) {
        Ok(wh) => wh,
        Err(err) => {
            if let Some(ref p) = temp_static {
                let _rm = std::fs::remove_dir_all(p);
            }
            return Err(err);
        }
    };
    let addr = wh.local_addr();
    let ws_url = format!("ws://{addr}/workbench/ws");
    let ui_url = format!("http://{addr}/");
    Ok(PreparedWorkbench {
        hub: Some(h),
        guard: EphemeralWeb {
            handle: Some(wh),
            temp_static,
            ws_url: Some(ws_url),
            ui_url: Some(ui_url),
        },
    })
}

fn publish_gpu_frame(hub: &WorkbenchHub, frame: &GpuFrame) {
    if let Err(err) = hub.publish_gdfb(frame.width, frame.height, &frame.rgba) {
        tracing::warn!("gndli sys publish_gdfb: {err}");
    }
}

fn publish_serial_tx(hub: &WorkbenchHub, bytes: &[u8]) {
    for chunk in bytes.chunks(MAX_SERIAL_FRAME_BYTES) {
        if let Err(err) = hub.publish_gdtx(chunk) {
            tracing::warn!("gndli sys publish_gdtx: {err}");
        }
    }
}

fn emit_workbench_urls<W: Write, E: Write>(
    ws_url: &str,
    ui_url: &str,
    json_mode: bool,
    out: &mut W,
    err: &mut E,
) -> Result<(), CliError> {
    if json_mode {
        // Keep stdout as a single valid JSON document by emitting live startup metadata to stderr.
        let dto = WorkbenchListeningDto {
            status: "listening",
            workbench_ws: ws_url,
            workbench_ui: ui_url,
        };
        serde_json::to_writer(&mut *err, &dto)?;
        writeln!(err)?;
        err.flush()?;
    } else {
        writeln!(out, "wb_ws:   {ws_url}")?;
        writeln!(out, "wb_ui:   {ui_url}")?;
        out.flush()?;
    }
    Ok(())
}

struct WorkbenchHooks<'a> {
    hub: Option<&'a WorkbenchHub>,
    guard: &'a EphemeralWeb,
    stop: Option<&'a AtomicBool>,
}

impl SysInteractiveHooks for WorkbenchHooks<'_> {
    fn poll_input(&mut self) -> SysInputBatch {
        let Some(hub) = self.hub else {
            return SysInputBatch::default();
        };
        let keys = hub
            .drain_keys()
            .into_iter()
            .map(|ev| SysKeyEvent {
                code: ev.code,
                value: ev.value,
            })
            .collect();
        let pointers = hub
            .drain_pointers()
            .into_iter()
            .map(|ev| SysPointerEvent {
                kind: match ev.kind {
                    WorkbenchPointerKind::Rel => SysPointerKind::Rel,
                    WorkbenchPointerKind::Abs => SysPointerKind::Abs,
                    WorkbenchPointerKind::Button => SysPointerKind::Button,
                    WorkbenchPointerKind::Wheel => SysPointerKind::Wheel,
                },
                button: ev.button,
                pressed: ev.pressed,
                x: ev.x,
                y: ev.y,
            })
            .collect();
        let serial_rx = hub.drain_serial_rx();
        SysInputBatch {
            keys,
            pointers,
            serial_rx,
        }
    }

    fn on_frame(&mut self, frame: &GpuFrame) {
        if let Some(hub) = self.hub {
            publish_gpu_frame(hub, frame);
        }
    }

    fn on_serial_tx(&mut self, bytes: &[u8]) {
        if let Some(hub) = self.hub {
            publish_serial_tx(hub, bytes);
        }
    }

    fn should_stop(&mut self, status: SysSliceStatus) -> bool {
        if self.guard.is_stopped() {
            return true;
        }
        if self.stop.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return true;
        }
        let has_pending = self.hub.is_some_and(WorkbenchHub::has_pending_input);
        if status.waiting_for_irq && !has_pending {
            thread::sleep(IDLE_WFI_SLEEP);
        }
        false
    }
}

pub(crate) fn cmd_sys<W: Write, E: Write>(
    args: &SysArgs,
    out: &mut W,
    err: &mut E,
) -> Result<(), CliError> {
    cmd_sys_with_hub_and_stop(args, None, None, out, err)
}

/// Boot `gndli sys` with an optional shared [`WorkbenchHub`] receiving `VirtioGpu` `GDFB`
/// framebuffer frames and `GDTX` serial output (or start one when `args.workbench_ws` is set).
pub fn cmd_sys_with_hub<W: Write, E: Write>(
    args: &SysArgs,
    attached_hub: Option<Arc<WorkbenchHub>>,
    out: &mut W,
    err: &mut E,
) -> Result<(), CliError> {
    cmd_sys_with_hub_and_stop(args, attached_hub, None, out, err)
}

/// Boot `gndli sys` with an optional shared [`WorkbenchHub`] and cooperative `stop` flag.
pub fn cmd_sys_with_hub_and_stop<W: Write, E: Write>(
    args: &SysArgs,
    attached_hub: Option<Arc<WorkbenchHub>>,
    stop: Option<Arc<AtomicBool>>,
    out: &mut W,
    err: &mut E,
) -> Result<(), CliError> {
    if args.jit {
        args.sandbox.check_jit()?;
    }
    if !args.plugins.is_empty() {
        args.sandbox.check_dynamic_plugins()?;
    }
    if args.gdb.is_some() && args.sandbox.is_secure() {
        return Err(CliError::runtime(
            "sandbox violation: --gdb TCP listener is forbidden in --secure mode",
        ));
    }
    if args.gdb.is_some() && args.obs.record_ttd_explicit_false {
        return Err(CliError::usage(
            "--gdb cannot be combined with --record-ttd=false",
        ));
    }
    if (args.workbench_ws.is_some() || attached_hub.is_some()) && args.sandbox.is_secure() {
        return Err(CliError::runtime(
            "sandbox violation: --workbench-ws is forbidden in --secure mode",
        ));
    }
    if args.sandbox.is_secure() {
        if args.tap.is_some() {
            return Err(CliError::runtime(
                "sandbox violation: host TAP interface (--tap) is forbidden in --secure mode",
            ));
        }
        if args.slirp {
            return Err(CliError::runtime(
                "sandbox violation: host SLIRP network egress (--slirp) is forbidden in --secure mode",
            ));
        }
        if args.share_9p.is_some() {
            return Err(CliError::runtime(
                "sandbox violation: host 9p share (--share-9p) is forbidden in --secure mode",
            ));
        }
    }
    args.obs.check_sandbox(args.sandbox)?;
    if args.gdb_source.is_some() {
        args.decompile_policy.check("gdb-source")?;
        args.sandbox.check_host_write("--gdb-source")?;
    }
    if args.obs.has_lua()
        && (args.interactive
            || args.display.is_some()
            || args.simplefb
            || args.quanta == 0
            || args.workbench_ws.is_some()
            || attached_hub.is_some())
    {
        return Err(CliError::usage(
            "--lua/--lua-script/--lua-path cannot be combined with --interactive, --display, --simplefb, --quanta 0, or --workbench-ws",
        ));
    }
    if let Some(label) = args.obs.lua_label() {
        check_lua_cli_allowed(&label, args.obs.lua_dir.is_some(), args.sandbox)?;
    }
    reject_unsupported_sys_obs(&args.obs, args.gdb.is_some())?;
    #[cfg(feature = "lua")]
    let loaded_lua = load_cli_lua_script(&args.obs, args.gdb.is_some(), args.sandbox)?;

    if let Some(ref atk) = args.obs.attack
        && atk != "none"
        && (args.gdb.is_some() || args.interactive || args.quanta == 0 || args.obs.has_lua())
    {
        return Err(CliError::usage(format!(
            "--attack `{atk}` cannot be combined with `--gdb`, `--interactive`, `--quanta 0`, or `--lua-script`"
        )));
    }
    let prepared = prepare_workbench(args, attached_hub)?;
    let hub = prepared.hub;
    let web_guard = prepared.guard;

    // Emit the live workbench WebSocket and UI URLs *before* starting the boot loop so clients
    // can connect immediately (especially in `--interactive` mode).
    let wb_url = web_guard.ws_url.clone();
    let ui_url = web_guard.ui_url.clone();
    if let (Some(ws), Some(ui)) = (&wb_url, &ui_url) {
        emit_workbench_urls(ws, ui, args.json, out, err)?;
    }

    let session = ProjectSession::with_paths(
        resolve_sleigh_dir_for(args.sleigh_dir.as_deref(), args.sandbox),
        args.cache.clone(),
    );
    session.set_sandbox_mode(args.sandbox)?;
    session.set_decompile_policy(args.decompile_policy)?;
    let image = match &args.image {
        Some(path) => read_regular_file_bounded_checked(path, MAX_LOAD_BYTES, args.sandbox)?,
        None => Vec::new(),
    };
    if !image.is_empty() && (args.gdb_source.is_some() || args.gdb.is_some()) {
        let defaults = sys_board_default_load(args.board);
        let opts = LoadOptions {
            base_addr: Some(args.entry.unwrap_or(defaults.base)),
            arch: Some(defaults.arch),
            ..LoadOptions::default()
        };
        let load_res = session.load_binary_bytes(&image, &opts, true);
        if args.gdb_source.is_some() {
            let _loaded = load_res?;
        }
    }
    if let Some(ref out_dir) = args.gdb_source {
        let _summary =
            emit_gdb_source_sidecars(&session, out_dir, args.sandbox, args.decompile_policy)?;
    }
    let kernel = match &args.kernel {
        Some(path) => Some(read_regular_file_bounded_checked(
            path,
            MAX_LOAD_BYTES,
            args.sandbox,
        )?),
        None => None,
    };
    let initrd = match &args.initrd {
        Some(path) => Some(read_regular_file_bounded_checked(
            path,
            MAX_LOAD_BYTES,
            args.sandbox,
        )?),
        None => None,
    };
    let dtb = match &args.dtb {
        Some(path) => Some(read_regular_file_bounded_checked(
            path,
            MAX_LOAD_BYTES,
            args.sandbox,
        )?),
        None => None,
    };
    let effective_max_steps = if args.sandbox.is_secure() {
        Some(args.max_steps.unwrap_or(DEFAULT_SECURE_SYS_MAX_STEPS))
    } else {
        args.max_steps
    };
    let effective_timeout_ms = if args.sandbox.is_secure() {
        Some(args.timeout_ms.unwrap_or(DEFAULT_SECURE_SYS_TIMEOUT_MS))
    } else {
        args.timeout_ms
    };
    let effective_max_ram_mb = if args.sandbox.is_secure() {
        Some(args.max_ram_mb.unwrap_or(DEFAULT_SECURE_SYS_MAX_RAM_MB))
    } else {
        args.max_ram_mb
    };
    let req = SysBootRequest {
        board: args.board.as_str().to_string(),
        image,
        entry: args.entry,
        quanta: args.quanta,
        use_jit: args.jit,
        plugins: args.plugins.clone(),
        attack: args.obs.attack.clone(),
        kernel,
        initrd,
        cmdline: args.cmdline.clone(),
        dtb,
        num_cpus: args.smp,
        exec_mode: args.exec_mode.clone(),
        max_steps: effective_max_steps,
        timeout_ms: effective_timeout_ms,
        max_ram_mb: effective_max_ram_mb,
        record_ttd: args.obs.record_ttd,
        tap: args.tap.clone(),
        slirp: args.slirp,
        share_9p: args.share_9p.clone(),
        ..SysBootRequest::default()
    };
    let san_cfg = SysSanitizerConfig::from_flags(args.kasan, args.kmsan, args.ktsan, args.kmemleak);
    let any_san = san_cfg.any_enabled();
    if let Some(ref bind) = args.gdb {
        let json_mode = args.json;
        let shared = Arc::new(session);
        let monitor = build_gdb_monitor_handler(Arc::clone(&shared), args.decompile_policy);
        let _bound = shared.sys_serve_gdb_with_options(
            &req,
            bind,
            Some(monitor),
            any_san.then_some(san_cfg),
            |bound, is_loopback| emit_gdb_bound(bound, is_loopback, json_mode, out, err),
        )?;
        return Ok(());
    }

    let unbounded = args.interactive || args.quanta == 0;
    let wants_display = hub.is_some() || args.display.is_some() || args.simplefb;
    let use_interactive_loop = unbounded || wants_display;
    if any_san && (use_interactive_loop || args.obs.attack.as_deref().is_some_and(|a| a != "none"))
    {
        return Err(CliError::usage(
            "--kasan/--kmsan/--ktsan/--kmemleak cannot be combined with --interactive, --display, --simplefb, --quanta 0, --workbench-ws, or --attack",
        ));
    }
    if use_interactive_loop
        && let Some(ref atk) = args.obs.attack
        && atk != "none"
    {
        return Err(CliError::usage(format!(
            "--attack `{atk}` cannot be combined with interactive/display/workbench modes"
        )));
    }
    let dims = args.display.unwrap_or_default();
    let interactive_cfg = build_interactive_config(dims, wants_display, args.simplefb, unbounded);

    let mut san_report: Option<SysSanitizerReport> = None;
    #[cfg(feature = "lua")]
    let mut lua_report: Option<LuaRunReport> = None;
    #[cfg(feature = "lua")]
    let summary = if let Some(script) = loaded_lua.as_ref() {
        let outcome = if any_san {
            session.sys_boot_with_lua_and_sanitizers(req, script, san_cfg)?
        } else {
            session.sys_boot_with_lua(req, script)?
        };
        lua_report = Some(outcome.lua);
        san_report = outcome.sanitizers;
        if let Some(h) = hub.as_ref()
            && let Some(frame) = session.sys_virtio_gpu_framebuffer()?
        {
            publish_gpu_frame(h, &frame);
        }
        outcome.summary
    } else if any_san {
        let outcome = session.sys_boot_with_sanitizers(req, san_cfg)?;
        san_report = Some(outcome.sanitizers);
        outcome.summary
    } else if use_interactive_loop {
        let mut hooks = WorkbenchHooks {
            hub: hub.as_deref(),
            guard: &web_guard,
            stop: stop.as_deref(),
        };
        let s = session.sys_boot_interactive(req, interactive_cfg, &mut hooks)?;
        if let Some(h) = hub.as_ref()
            && let Some(frame) = session.sys_virtio_gpu_framebuffer()?
        {
            publish_gpu_frame(h, &frame);
        }
        s
    } else {
        session.sys_boot(req)?
    };
    #[cfg(not(feature = "lua"))]
    let summary = if any_san {
        let outcome = session.sys_boot_with_sanitizers(req, san_cfg)?;
        san_report = Some(outcome.sanitizers);
        outcome.summary
    } else if use_interactive_loop {
        let mut hooks = WorkbenchHooks {
            hub: hub.as_deref(),
            guard: &web_guard,
            stop: stop.as_deref(),
        };
        let s = session.sys_boot_interactive(req, interactive_cfg, &mut hooks)?;
        if let Some(h) = hub.as_ref()
            && let Some(frame) = session.sys_virtio_gpu_framebuffer()?
        {
            publish_gpu_frame(h, &frame);
        }
        s
    } else {
        session.sys_boot(req)?
    };

    drop(web_guard);

    if args.json {
        let payload = SysJsonOutput {
            summary: &summary,
            workbench_ws: wb_url.as_deref(),
            workbench_ui: ui_url.as_deref(),
            #[cfg(feature = "lua")]
            lua: lua_report.as_ref(),
            sanitizers: san_report.as_ref(),
        };
        serde_json::to_writer_pretty(&mut *out, &payload)?;
        writeln!(out)?;
        out.flush()?;
        Ok(())
    } else {
        writeln!(out, "board:   {}", summary.board)?;
        writeln!(out, "exit:    {}", summary.exit)?;
        writeln!(out, "quanta:  {}", summary.quanta_executed)?;
        writeln!(out, "time_ps: {}", summary.sim_time_ps)?;
        writeln!(out, "jit:     {}", summary.jit_used)?;
        writeln!(out, "poc_ok:  {}", summary.valid_for_memory_corruption_poc)?;
        writeln!(out, "digest:  {}", summary.state_digest)?;
        if let Some(ckp) = summary.ttd_checkpoints {
            writeln!(out, "ttd_ckp: {ckp}")?;
        }
        if !summary.plugins_loaded.is_empty() {
            writeln!(out, "plugins: {}", summary.plugins_loaded.join(", "))?;
        }
        if let Some(ref rep) = summary.attack_report {
            writeln!(out, "attack_report: {rep}")?;
        }
        if let Some(ref rep) = san_report {
            writeln!(
                out,
                "sanitizers: findings={} kasan={} kmsan={} ktsan={} kmemleak_chips={} reads={} writes={}",
                rep.total_findings(),
                rep.kasan_violations.len(),
                rep.kmsan_violations.len(),
                rep.ktsan_races.len(),
                rep.kmemleak_reports.len(),
                rep.observed_reads,
                rep.observed_writes
            )?;
        }
        if !summary.uart.is_empty() {
            writeln!(out, "uart:\n{}", summary.uart)?;
        }
        if let Some(cp) = &summary.coproc_uart
            && !cp.is_empty()
        {
            writeln!(out, "coproc_uart:\n{cp}")?;
        }
        #[cfg(feature = "lua")]
        if let Some(ref report) = lua_report {
            write_lua_text_report(report, out)?;
        }
        out.flush()?;
        Ok(())
    }
}

fn build_interactive_config(
    dims: DisplaySize,
    wants_display: bool,
    simplefb: bool,
    unbounded: bool,
) -> SysInteractiveConfig {
    let gpu = wants_display.then_some(SysGpuSpec {
        width: dims.width,
        height: dims.height,
        mmio_base: None,
    });
    let simplefb_cfg = simplefb.then_some(SimpleFbConfig::new(0, dims.width, dims.height));
    SysInteractiveConfig {
        gpu,
        attach_input: wants_display,
        simplefb: simplefb_cfg,
        unbounded,
    }
}
