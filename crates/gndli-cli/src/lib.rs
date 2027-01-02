//! Layer 5 command-line interface, RFC 6455 loopback collaboration relay, and static web server.

#![forbid(unsafe_code)]

pub mod args;
mod args_diff;
mod args_patch;
mod args_query_ext;
pub mod args_source;
mod args_srv;
mod args_sub;
mod args_v2;
pub mod args_vcs;
pub mod args_world;
pub mod args_ws;
pub mod commands;
mod commands_agent;
mod commands_diff;
mod commands_disasm;
mod commands_ext;
mod commands_objdump;
mod commands_patch;
mod commands_query_ext;
mod commands_rewrite;
mod commands_run;
mod commands_source;
mod commands_spec;
mod commands_sys;
mod commands_v2;
mod commands_vcs;
pub mod commands_w2;
mod commands_world;
mod commands_ws;
pub mod docs_gen;
pub mod drcov;
mod dto;
pub mod error;
mod fs_safe;
mod gdb_source;
pub mod multicall;
mod objdump_fmt;
pub mod obs;
pub mod sandbox_os;
pub mod sha1;
mod web_assets;
mod web_http;
pub mod web_srv;
pub mod workbench_ws;
pub mod world_srv;
mod world_srv_api;
mod world_srv_http;
mod ws_frame;
pub mod ws_relay;
mod ws_relay_dispatch;
#[cfg(not(target_arch = "wasm32"))]
mod ws_relay_jj;
mod ws_relay_proto;
mod ws_relay_tx;

use std::io::{self, Write};

use serde::Serialize;
use serde::de::IgnoredAny;

use crate::args::{CliCommand, parse_args_with_policy, wants_json};
use crate::error::{CliError, EXIT_OK};
use crate::multicall::{MulticallDispatch, resolve_multicall_argv};

/// Architecture layer assigned to this crate (`0..=5`).
pub const LAYER: u8 = 5;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-cli";

/// Direct internal workspace dependencies of `gndli-cli`.
pub const DIRECT_DEPS: &[&str] = &[
    gndli_core::CRATE_NAME,
    gndli_loader::CRATE_NAME,
    gndli_agent::CRATE_NAME,
];

/// Return the CLI package version string.
#[must_use]
pub fn cli_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Return the crate package version string.
#[must_use]
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[derive(Serialize)]
struct ErrorEnvelope {
    ok: bool,
    kind: &'static str,
    exit_code: i32,
    error: String,
}

/// Run the CLI using process stdout and stderr (excluding `argv[0]`), returning the exit code.
#[must_use]
pub fn run<I, S>(args: I) -> i32
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let argv: Vec<String> = args.into_iter().map(|s| s.as_ref().to_string()).collect();
    let mut out = io::stdout();
    let mut err = io::stderr();
    run_inner(&argv, &mut out, &mut err, true)
}

/// Run the CLI using full process arguments (including `argv[0]` for BusyBox multi-call dispatch).
#[must_use]
pub fn run_with_argv0<I, S>(args: I) -> i32
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut out = io::stdout();
    let mut err = io::stderr();
    run_argv0_inner(args, &mut out, &mut err, true)
}

/// Run the CLI with `argv[0]` multi-call dispatch against explicit `out` and `err` writers.
#[must_use]
pub fn run_with_argv0_io<I, S, W, E>(args: I, out: &mut W, err: &mut E) -> i32
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
    W: Write,
    E: Write,
{
    run_argv0_inner(args, out, err, false)
}

fn run_argv0_inner<I, S, W, E>(args: I, out: &mut W, err: &mut E, allow_os_reexec: bool) -> i32
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
    W: Write,
    E: Write,
{
    let mut iter = args.into_iter().map(|s| s.as_ref().to_string());
    let argv0 = iter.next().unwrap_or_default();
    let rest: Vec<String> = iter.collect();
    match resolve_multicall_argv(&argv0, rest) {
        MulticallDispatch::PrintVersion(applet) => {
            if let Err(io_err) =
                writeln!(out, "{applet} (gndli {})", cli_version()).and_then(|()| out.flush())
            {
                tracing::error!("gndli: failed to write version output: {io_err}");
                return crate::error::EXIT_RUNTIME;
            }
            EXIT_OK
        }
        MulticallDispatch::Invoke(rewritten) => run_inner(&rewritten, out, err, allow_os_reexec),
    }
}

/// Run the CLI against explicit `out` and `err` writers, returning the canonical exit code
/// (`0` on success, `2` on usage error, `1` on runtime error).
#[must_use]
pub fn run_with_io<I, S, W, E>(args: I, out: &mut W, err: &mut E) -> i32
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
    W: Write,
    E: Write,
{
    let argv: Vec<String> = args.into_iter().map(|s| s.as_ref().to_string()).collect();
    run_inner(&argv, out, err, false)
}

/// Compact a valid JSON byte slice onto a single line without constructing a DOM `Value`.
fn compact_json_single_line(buf: &[u8]) -> Option<Vec<u8>> {
    if serde_json::from_slice::<IgnoredAny>(buf).is_err() {
        return None;
    }
    let mut out = Vec::with_capacity(buf.len());
    let mut in_string = false;
    let mut escaped = false;
    for &b in buf {
        if in_string {
            out.push(b);
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        if b == b'"' {
            in_string = true;
            out.push(b);
        } else if !matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            out.push(b);
        }
    }
    Some(out)
}

fn run_inner<W: Write, E: Write>(
    argv: &[String],
    out: &mut W,
    err: &mut E,
    allow_os_reexec: bool,
) -> i32 {
    let json_errors = wants_json(argv);
    let (parsed, policy) = match parse_args_with_policy(argv) {
        Ok(pair) => pair,
        Err(cli_err) => {
            report_error(&cli_err, json_errors, err);
            return cli_err.exit_code();
        }
    };
    if let CliCommand::Decompile(ref d) = parsed
        && let Err(pol_err) = d.decompile_policy.check("decompile")
    {
        let cli_err = CliError::Program(pol_err);
        report_error(&cli_err, json_errors, err);
        return cli_err.exit_code();
    }
    if let CliCommand::Verify(ref v) = parsed
        && v.recomp
        && let Err(pol_err) = v.decompile_policy.check("verify_recomp")
    {
        let cli_err = CliError::Program(pol_err);
        report_error(&cli_err, json_errors, err);
        return cli_err.exit_code();
    }
    if let CliCommand::Objdump(ref o) = parsed
        && o.rust
        && let Err(pol_err) = o.decompile_policy.check("objdump --rust")
    {
        let cli_err = CliError::Program(pol_err);
        report_error(&cli_err, json_errors, err);
        return cli_err.exit_code();
    }
    if let CliCommand::Emu(ref e) = parsed
        && e.gdb_source.is_some()
        && let Err(pol_err) = e.decompile_policy.check("gdb-source")
    {
        let cli_err = CliError::Program(pol_err);
        report_error(&cli_err, json_errors, err);
        return cli_err.exit_code();
    }
    if let CliCommand::Sys(ref s) = parsed
        && s.gdb_source.is_some()
        && let Err(pol_err) = s.decompile_policy.check("gdb-source")
    {
        let cli_err = CliError::Program(pol_err);
        report_error(&cli_err, json_errors, err);
        return cli_err.exit_code();
    }
    if let CliCommand::Run(ref r) = parsed
        && r.sandbox.is_secure()
        && let Err(cli_err) = commands_run::validate_run_safe_policy(r)
    {
        report_error(&cli_err, json_errors, err);
        return cli_err.exit_code();
    }
    if let CliCommand::Sys(ref s) = parsed
        && s.sandbox.is_secure()
    {
        let sys_err = if s.jit {
            Some(CliError::runtime(
                "sandbox violation: JIT execution (--jit) is forbidden in --secure mode",
            ))
        } else if !s.plugins.is_empty() {
            s.sandbox
                .check_dynamic_plugins()
                .err()
                .map(|err| CliError::runtime(err.to_string()))
        } else if s.gdb.is_some() {
            Some(CliError::runtime(
                "sandbox violation: --gdb TCP listener is forbidden in --secure mode",
            ))
        } else if s.workbench_ws.is_some() {
            Some(CliError::runtime(
                "sandbox violation: --workbench-ws is forbidden in --secure mode",
            ))
        } else if s.tap.is_some() {
            Some(CliError::runtime(
                "sandbox violation: host TAP interface (--tap) is forbidden in --secure mode",
            ))
        } else if s.slirp {
            Some(CliError::runtime(
                "sandbox violation: host SLIRP network egress (--slirp) is forbidden in --secure mode",
            ))
        } else if s.share_9p.is_some() {
            Some(CliError::runtime(
                "sandbox violation: host 9p share (--share-9p) is forbidden in --secure mode",
            ))
        } else {
            None
        };
        if let Some(cli_err) = sys_err {
            report_error(&cli_err, json_errors, err);
            return cli_err.exit_code();
        }
    }
    let secure_lua_obs = match &parsed {
        CliCommand::Emu(e) if e.sandbox.is_secure() => Some((&e.obs, true)),
        CliCommand::Sys(s) if s.sandbox.is_secure() => Some((&s.obs, true)),
        CliCommand::Run(r) if r.sandbox.is_secure() => Some((&r.obs, true)),
        CliCommand::World(crate::args_world::WorldCommand::Run(w)) if w.sandbox.is_secure() => {
            Some((&w.obs, false))
        }
        CliCommand::Rehost(r) if r.sandbox.is_secure() => Some((&r.obs, false)),
        _ => None,
    };
    if let Some((obs, supports_lua)) = secure_lua_obs {
        if (obs.has_lua() || obs.lua_dir.is_some())
            && let Err(cli_err) = obs::check_lua_sandbox_policy(
                obs.lua_dir.is_some(),
                gndli_agent::SandboxMode::Secure,
            )
        {
            report_error(&cli_err, json_errors, err);
            return cli_err.exit_code();
        }
        if supports_lua
            && let Some(label) = obs.lua_label()
            && let Err(cli_err) = commands_v2::check_lua_cli_allowed(
                &label,
                obs.lua_dir.is_some(),
                gndli_agent::SandboxMode::Secure,
            )
        {
            report_error(&cli_err, json_errors, err);
            return cli_err.exit_code();
        }
    }
    if let CliCommand::Spec(ref s) = parsed
        && s.sandbox.is_secure()
        && s.action == crate::args::SpecAction::Fetch
        && s.remote.is_some()
    {
        let cli_err = CliError::runtime(
            "sandbox violation: remote spec fetching (spec fetch --remote) is forbidden in --secure mode",
        );
        report_error(&cli_err, json_errors, err);
        return cli_err.exit_code();
    }
    let inside_os_sandbox = sandbox_os::is_inside_os_sandbox();
    if policy.secure_os
        && !matches!(parsed, CliCommand::Help(_) | CliCommand::Version)
        && !inside_os_sandbox
    {
        if !allow_os_reexec {
            let cli_err = CliError::runtime(
                "OS sandbox (--secure-os) requires launching via the `gndli` binary (refusing to run unsandboxed inside embedded run_with_io)",
            );
            report_error(&cli_err, json_errors, err);
            return cli_err.exit_code();
        }
        return match sandbox_os::exec_in_os_sandbox_inherit(argv, &parsed) {
            Ok(code) => code,
            Err(cli_err) => {
                report_error(&cli_err, json_errors, err);
                cli_err.exit_code()
            }
        };
    }
    // Post-exec self-hardening for the standalone `gndli` binary under `--secure` / `--secure-os`
    // (never inside embedded `run_with_io`, so callers/test harnesses keep their own process ABI).
    if allow_os_reexec
        && !matches!(parsed, CliCommand::Help(_) | CliCommand::Version)
        && (policy.sandbox.is_secure() || inside_os_sandbox)
    {
        let needs_loopback_socket = matches!(
            parsed,
            CliCommand::Web(_)
                | CliCommand::Collab(_)
                | CliCommand::Serve(
                    crate::args::ServeTarget::Web(_)
                        | crate::args::ServeTarget::Collab(_)
                        | crate::args::ServeTarget::Daemon(_)
                )
        );
        let no_net = inside_os_sandbox || !needs_loopback_socket;
        if let Err(cli_err) = sandbox_os::install_post_exec_seccomp(no_net) {
            report_error(&cli_err, json_errors, err);
            return cli_err.exit_code();
        }
    }
    let exec_res = if let CliCommand::Run(ref run_args) = parsed
        && allow_os_reexec
        && !run_args.json
        && policy.format != crate::commands_w2::OutputFormat::Jsonl
    {
        commands_run::cmd_run(run_args, true, out, err)
    } else if policy.format == crate::commands_w2::OutputFormat::Jsonl
        && !matches!(
            parsed,
            CliCommand::Help(_)
                | CliCommand::Version
                | CliCommand::Mcp(_)
                | CliCommand::Serve(_)
                | CliCommand::Collab(_)
                | CliCommand::Web(_)
                | CliCommand::World(crate::args_world::WorldCommand::Serve(_))
        )
    {
        let mut buf = Vec::new();
        commands::execute_with_err(parsed, &mut buf, err).and_then(|()| {
            if let Some(compact) = compact_json_single_line(&buf) {
                out.write_all(&compact)?;
                writeln!(out)?;
            } else {
                out.write_all(&buf)?;
            }
            out.flush()?;
            Ok(())
        })
    } else {
        commands::execute_with_err(parsed, out, err)
    };
    match exec_res {
        Ok(()) => EXIT_OK,
        Err(CliError::ExitCode(code)) => code,
        Err(cli_err) => {
            report_error(&cli_err, json_errors, err);
            cli_err.exit_code()
        }
    }
}

fn report_error<E: Write>(cli_err: &CliError, json_errors: bool, err: &mut E) {
    let write_res = if json_errors {
        let envelope = ErrorEnvelope {
            ok: false,
            kind: cli_err.kind(),
            exit_code: cli_err.exit_code(),
            error: cli_err.to_string(),
        };
        serde_json::to_writer(&mut *err, &envelope)
            .map_err(io::Error::other)
            .and_then(|()| writeln!(err))
    } else {
        writeln!(err, "error: {cli_err}")
    };
    if let Err(io_err) = write_res.and_then(|()| err.flush()) {
        tracing::error!("gndli: failed to write error output: {io_err}");
    }
}
