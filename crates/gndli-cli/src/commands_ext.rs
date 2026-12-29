//! Handlers for `gndli ir`, `gndli rehost`, `gndli query --symbex-snapshot`, and
//! `gndli fuzz --engine libafl` dispatch.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use gndli_agent::gndli_sleigh::Decoder;
use gndli_agent::gndli_system::{
    ChipId, DEFAULT_RAM_SIZE, aarch64_virt, aarch64_virt_el2_with_ram, aarch64_virt_map, arm_virt,
    arm_virt_map, cortex_m33_map, cortex_m33_tz, dual_chip_soc, read_pl011_tx, read_uart16550_tx,
    read_x86_com1_tx, riscv64_virt, riscv64_virt_map, x86_64_pc, x86_64_pc_map,
};
use gndli_agent::{
    IrFormatOptions, IrOutputMode, LiveSeedState, LiveSymbexConfig, MAX_LOAD_BYTES, ProjectSession,
    RehostBoardRequest, RehostConfig, RehostProfile, SandboxMode, format_hex_addr, parse_address,
};
use gndli_core::{Address, ArchId, Perms};
use gndli_loader::LoadOptions;

use crate::args::{IrArgs, QueryArgs, RehostArgs, RehostProfileFormat, resolve_sleigh_dir_for};
use crate::args_v2::FuzzArgs;
use crate::commands::read_regular_file_bounded_checked;
use crate::commands_patch::load_isa_for_spec;
use crate::dto::{
    FuncErrorDto, IrAllOutput, IrFuncEntryDto, IrSingleOutput, RehostReplayOutput,
    SymbexSnapshotOutput,
};
use crate::error::CliError;
use crate::fs_safe::write_file_atomic_no_symlink;
use crate::obs::ObsSupport;

fn write_json<W: Write, T: serde::Serialize>(out: &mut W, value: &T) -> Result<(), CliError> {
    serde_json::to_writer_pretty(&mut *out, value)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

fn new_session(
    sleigh_dir: Option<&Path>,
    cache: Option<&Path>,
    sandbox: SandboxMode,
) -> Result<ProjectSession, CliError> {
    let session = ProjectSession::with_paths(
        resolve_sleigh_dir_for(sleigh_dir, sandbox),
        cache.map(PathBuf::from),
    );
    session.set_sandbox_mode(sandbox)?;
    Ok(session)
}

/// Execute `gndli ir <binary> [--func NAME|ADDR|all] [--raw|--opt|--pcode] [--json]`.
pub(crate) fn cmd_ir<W: Write>(args: &IrArgs, out: &mut W) -> Result<(), CliError> {
    let session = new_session(
        args.sleigh_dir.as_deref(),
        args.cache.as_deref(),
        args.sandbox,
    )?;
    let _lift_cache = crate::commands_agent::LiftCacheFlushGuard::attach(
        &session,
        args.lift_cache_dir.as_deref(),
        args.sandbox,
    )?;
    let (_report, _isa_loaded, _note) =
        session.load_binary_file(&args.binary, &LoadOptions::default(), true)?;
    let opts = IrFormatOptions::default();

    if !args.func.eq_ignore_ascii_case("all") {
        let rendered = match session.format_function_ir(&args.func, args.mode, &opts) {
            Ok(r) => r,
            Err(_first_err)
                if args.mode == IrOutputMode::Pcode && parse_address(&args.func).is_ok() =>
            {
                session.format_addr_pcode(&args.func, args.count, &opts)?
            }
            Err(first_err) => return Err(CliError::Agent(first_err)),
        };
        if args.json {
            return write_json(
                out,
                &IrSingleOutput {
                    binary: args.binary.display().to_string(),
                    func: rendered.func,
                    entry: rendered.entry,
                    mode: rendered.mode,
                    text: rendered.text,
                    structured: rendered.structured,
                },
            );
        }
        out.write_all(rendered.text.as_bytes())?;
        if !rendered.text.ends_with('\n') {
            writeln!(out)?;
        }
        out.flush()?;
        return Ok(());
    }

    let view = session.view()?;
    let mut targets: Vec<(Address, String)> = view
        .functions()
        .filter(|f| {
            view.segment_at(f.entry)
                .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
        })
        .map(|f| (f.entry, f.name.clone()))
        .collect();
    targets.sort();

    let mut entries = Vec::with_capacity(targets.len());
    let mut errors = Vec::new();
    for (entry, name) in targets {
        let sel = format_hex_addr(entry.offset);
        match session.format_function_ir(&sel, args.mode, &opts) {
            Ok(rendered) => {
                if args.json {
                    entries.push(IrFuncEntryDto {
                        func: rendered.func,
                        entry: rendered.entry,
                        mode: rendered.mode,
                        text: rendered.text,
                        structured: rendered.structured,
                    });
                } else {
                    writeln!(
                        out,
                        "; === {} @ {} ({}) ===",
                        rendered.func, rendered.entry, rendered.mode
                    )?;
                    out.write_all(rendered.text.as_bytes())?;
                    if !rendered.text.ends_with('\n') {
                        writeln!(out)?;
                    }
                    writeln!(out)?;
                }
            }
            Err(err) => {
                errors.push(FuncErrorDto {
                    func: name,
                    entry: sel,
                    error: err.to_string(),
                });
            }
        }
    }

    if args.json {
        write_json(
            out,
            &IrAllOutput {
                binary: args.binary.display().to_string(),
                mode: args.mode.as_str(),
                functions: entries,
                errors,
            },
        )
    } else {
        for err in &errors {
            writeln!(out, "; error: {} ({}): {}", err.func, err.entry, err.error)?;
        }
        out.flush()?;
        Ok(())
    }
}

fn load_rehost_profile(path: &Path, sandbox: SandboxMode) -> Result<RehostProfile, CliError> {
    let raw = read_regular_file_bounded_checked(path, MAX_LOAD_BYTES, sandbox)?;
    let text = String::from_utf8(raw)
        .map_err(|_err| CliError::runtime("rehost profile file must be valid UTF-8"))?;
    let trimmed = text.trim_start();
    let is_json = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        || trimmed.starts_with('{');
    if is_json {
        Ok(RehostProfile::from_json(&text)?)
    } else {
        Ok(RehostProfile::from_toml(&text)?)
    }
}

fn cmd_rehost_replay_profile<W: Write>(
    args: &RehostArgs,
    profile_path: &Path,
    image: &[u8],
    out: &mut W,
) -> Result<(), CliError> {
    let profile = load_rehost_profile(profile_path, args.sandbox)?;
    let board_name = profile
        .board
        .as_deref()
        .unwrap_or(args.board.as_str())
        .to_string();
    let load_dec = |arch: ArchId| -> Result<Arc<dyn Decoder>, CliError> {
        let isa = load_isa_for_spec(
            Some(arch),
            &arch.to_string(),
            args.sleigh_dir.as_deref(),
            args.cache.as_deref(),
            args.sandbox,
        )?;
        Ok(isa)
    };
    let (mut machine, default_load, default_uart) = match board_name.as_str() {
        "aarch64_virt" => (
            aarch64_virt(load_dec(ArchId::Aarch64)?)
                .map_err(|e| CliError::runtime(e.to_string()))?,
            aarch64_virt_map::RAM_BASE,
            Some(aarch64_virt_map::UART_BASE),
        ),
        "aarch64_virt_el2" => (
            aarch64_virt_el2_with_ram(load_dec(ArchId::Aarch64)?, DEFAULT_RAM_SIZE)
                .map_err(|e| CliError::runtime(e.to_string()))?,
            aarch64_virt_map::RAM_BASE,
            Some(aarch64_virt_map::UART_BASE),
        ),
        "arm_virt" => (
            arm_virt(load_dec(ArchId::Arm)?).map_err(|e| CliError::runtime(e.to_string()))?,
            arm_virt_map::RAM_BASE,
            Some(arm_virt_map::UART_BASE),
        ),
        "riscv64_virt" => (
            riscv64_virt(load_dec(ArchId::Riscv64)?)
                .map_err(|e| CliError::runtime(e.to_string()))?,
            riscv64_virt_map::RAM_BASE,
            Some(riscv64_virt_map::UART_BASE),
        ),
        "cortex_m33_tz" => (
            cortex_m33_tz(load_dec(ArchId::Thumb)?)
                .map_err(|e| CliError::runtime(e.to_string()))?,
            cortex_m33_map::FLASH_BASE,
            Some(cortex_m33_map::UART_BASE),
        ),
        "dual_chip_soc" => (
            dual_chip_soc(load_dec(ArchId::Aarch64)?, load_dec(ArchId::Riscv64)?)
                .map_err(|e| CliError::runtime(e.to_string()))?,
            aarch64_virt_map::RAM_BASE,
            Some(aarch64_virt_map::UART_BASE),
        ),
        "x86_64_pc" => (
            x86_64_pc(load_dec(ArchId::X86_64)?).map_err(|e| CliError::runtime(e.to_string()))?,
            x86_64_pc_map::RAM_BASE,
            Some(x86_64_pc_map::UART_BASE),
        ),
        other => {
            return Err(CliError::runtime(format!(
                "rehost profile references unsupported board `{other}`"
            )));
        }
    };

    let load_addr = args.load_addr.unwrap_or(if profile.load_addr != 0 {
        profile.load_addr
    } else {
        default_load
    });
    let entry = args.entry.unwrap_or(if profile.entry != 0 {
        profile.entry
    } else {
        load_addr
    });
    if let Some(chip0) = machine.chip_mut(ChipId(0)) {
        if !image.is_empty() {
            chip0
                .load_bytes(load_addr, image)
                .map_err(|e| CliError::runtime(e.to_string()))?;
        }
        let space = chip0.default_space();
        if board_name == "cortex_m33_tz" {
            let mut ctx = chip0.emu_mut().context();
            let info = chip0.emu_mut().isa_info().clone();
            if info.set_context_field(&mut ctx, "TMode", 1).is_ok() {
                chip0.emu_mut().set_context(ctx);
            }
            chip0.emu_mut().set_pc(Address::new(space, entry & !1));
        } else {
            chip0.emu_mut().set_pc(Address::new(space, entry));
        }
    }
    profile.apply_to_machine(&mut machine, ChipId(0))?;
    const MAX_REHOST_REPLAY_QUANTA: u64 = 10_000;
    let replay_quanta = (args.max_rounds as u64).clamp(1, MAX_REHOST_REPLAY_QUANTA);
    let report = machine
        .run_quanta(replay_quanta)
        .map_err(|e| CliError::runtime(e.to_string()))?;

    let uart_base = args.uart_base.or(profile.uart_base).or(default_uart);
    let uart = if let Some(base) = uart_base {
        read_pl011_tx(&machine, ChipId(0), base)
            .or_else(|| read_uart16550_tx(&machine, ChipId(0), base))
            .or_else(|| read_x86_com1_tx(&machine, ChipId(0)))
            .unwrap_or_default()
    } else {
        read_x86_com1_tx(&machine, ChipId(0)).unwrap_or_default()
    };

    let payload = RehostReplayOutput {
        mode: "profile_replay",
        profile_path: profile_path.display().to_string(),
        profile_version: profile.version,
        board: board_name,
        arch: profile.arch.clone(),
        entry: format_hex_addr(entry),
        load_addr: format_hex_addr(load_addr),
        registers_applied: profile.registers.len(),
        quanta_executed: report.quanta_executed,
        exit: format!("{:?}", report.exit),
        uart,
    };
    if args.json {
        write_json(out, &payload)
    } else {
        writeln!(out, "mode:       profile_replay")?;
        writeln!(out, "profile:    {}", payload.profile_path)?;
        writeln!(out, "board:      {}", payload.board)?;
        writeln!(out, "registers:  {}", payload.registers_applied)?;
        writeln!(out, "quanta:     {}", payload.quanta_executed)?;
        writeln!(out, "exit:       {}", payload.exit)?;
        if !payload.uart.is_empty() {
            writeln!(out, "uart:\n{}", payload.uart)?;
        }
        out.flush()?;
        Ok(())
    }
}

/// Execute `gndli rehost <binary> ...`.
pub(crate) fn cmd_rehost<W: Write>(args: &RehostArgs, out: &mut W) -> Result<(), CliError> {
    if args.fuzz_config_out.is_some() {
        args.sandbox.check_host_write("--fuzz-config-out")?;
    }
    args.obs.check_sandbox(args.sandbox)?;
    ObsSupport::REHOST.validate(
        &args.obs,
        "gndli rehost",
        false,
        "use `gndli emu` or `gndli sys` for observability and Lua scripting",
    )?;
    let image = read_regular_file_bounded_checked(&args.binary, MAX_LOAD_BYTES, args.sandbox)?;
    if let Some(ref profile_path) = args.profile {
        return cmd_rehost_replay_profile(args, profile_path, &image, out);
    }
    let session = new_session(
        args.sleigh_dir.as_deref(),
        args.cache.as_deref(),
        args.sandbox,
    )?;
    let cfg = RehostConfig {
        board: Some(args.board.as_str().to_string()),
        max_rounds: args.max_rounds,
        steps_per_round: args.steps_per_round,
        uart_base: args.uart_base,
        target_output: args.target_output.clone(),
        ..RehostConfig::default()
    };

    let req = RehostBoardRequest {
        board: args.board.as_str().to_string(),
        image,
        load_addr: args.load_addr,
        entry: args.entry,
        config: cfg,
    };
    let report = session.rehost_board(&req)?;

    if let Some(ref dest) = args.out {
        let body = match args.profile_format {
            RehostProfileFormat::Json => report.profile.to_json_pretty()?,
            RehostProfileFormat::Toml => report.profile.to_toml(),
        };
        write_file_atomic_no_symlink(dest, body.as_bytes())?;
    }

    if let Some(ref fuzz_dest) = args.fuzz_config_out {
        let body = serde_json::to_string_pretty(&report.fuzz_config)?;
        write_file_atomic_no_symlink(fuzz_dest, body.as_bytes())?;
    }

    if args.json {
        write_json(out, &report)
    } else {
        writeln!(out, "outcome:      {:?}", report.outcome)?;
        writeln!(out, "reached:      {}", report.reached_target)?;
        writeln!(out, "rounds:       {}", report.rounds_executed)?;
        writeln!(out, "unique_pcs:   {}", report.unique_pcs)?;
        writeln!(out, "exit:         {}", report.exit)?;
        writeln!(out, "stubbed_mmio: {}", report.fidelity.stubbed_count)?;
        writeln!(
            out,
            "poc_ok:       {} ({})",
            report.fidelity.valid_for_memory_corruption_poc, report.fidelity.honesty_note
        )?;
        for reg in &report.fidelity.stubbed_registers {
            writeln!(
                out,
                "  {} ({}B) {:?} reads={} writes={} — {}",
                reg.addr, reg.size, reg.model, reg.reads, reg.writes, reg.rationale
            )?;
        }
        if !report.uart.is_empty() {
            writeln!(out, "uart:\n{}", report.uart)?;
        }
        if let Some(ref dest) = args.out {
            writeln!(out, "profile:      {}", dest.display())?;
        }
        if let Some(ref fuzz_dest) = args.fuzz_config_out {
            writeln!(out, "fuzz_config:  {}", fuzz_dest.display())?;
        }
        out.flush()?;
        Ok(())
    }
}

/// Execute `gndli query <binary> --symbex-snapshot <seed.json> ...`.
pub(crate) fn cmd_query_symbex_snapshot<W: Write>(
    session: &ProjectSession,
    args: &QueryArgs,
    seed_path: &Path,
    target_addr: Option<&str>,
    extra_symbolic_regs: &[String],
    verify_replay: bool,
    out: &mut W,
) -> Result<(), CliError> {
    let raw = read_regular_file_bounded_checked(seed_path, 32 * 1024 * 1024, args.sandbox)?;
    let mut seed: LiveSeedState = serde_json::from_slice(&raw)?;
    for reg in extra_symbolic_regs {
        let _ins = seed.symbolic_regs.insert(reg.clone());
    }
    let cfg = LiveSymbexConfig {
        verify_replay,
        ..LiveSymbexConfig::default()
    };
    let backend = if args.bitwuzla {
        gndli_agent::SmtBackend::Bitwuzla
    } else if args.z3 {
        gndli_agent::SmtBackend::Z3
    } else {
        gndli_agent::SmtBackend::PureRust
    };
    let report =
        session.symbex_from_snapshot_with_solver(&seed, None, target_addr, backend, &cfg)?;
    if args.json {
        write_json(
            out,
            &SymbexSnapshotOutput {
                binary: args.binary.display().to_string(),
                mode: "symbex_snapshot",
                seed: seed_path.display().to_string(),
                target_addr,
                entry_pc: format_hex_addr(report.entry_pc.offset),
                lifted_blocks: report.lifted_blocks,
                paths_explored: report.report.paths_explored,
                witness_count: report.witnesses.len(),
                witnesses: &report.witnesses,
            },
        )
    } else {
        writeln!(
            out,
            "entry={} blocks={} paths={} witnesses={}",
            format_hex_addr(report.entry_pc.offset),
            report.lifted_blocks,
            report.report.paths_explored,
            report.witnesses.len()
        )?;
        for (idx, w) in report.witnesses.iter().enumerate() {
            let regs: Vec<String> = w
                .reg_assignments
                .iter()
                .map(|(k, v)| format!("{k}={v:#x}"))
                .collect();
            let verified = w.replay.as_ref().map_or("unchecked", |r| {
                if r.verified { "verified" } else { "unverified" }
            });
            writeln!(out, "  witness[{idx}] [{verified}]: {}", regs.join(", "))?;
        }
        out.flush()?;
        Ok(())
    }
}

/// Dispatch `gndli fuzz --engine libafl` to the external `gndli-fuzz` binary.
///
/// Fails closed in `--secure` mode (subprocesses forbidden) and fails loudly if `gndli-fuzz`
/// cannot be located (never silently falls back to the built-in fuzz driver).
pub(crate) fn cmd_fuzz_libafl<W: Write, E: Write>(
    args: &FuzzArgs,
    out: &mut W,
    err: &mut E,
) -> Result<(), CliError> {
    args.sandbox.check_subprocess("fuzz --engine libafl")?;
    let bin = find_libafl_bin().ok_or_else(|| {
        CliError::runtime(
            "`gndli fuzz --engine libafl` requires the `gndli-fuzz` binary; build it with `(cd fuzz && cargo build --release)` or set `GONDELI_FUZZ_BIN` (refusing to silently fall back to `--engine builtin`)",
        )
    })?;
    let input_at = args
        .input_at
        .ok_or_else(|| CliError::usage("`gndli fuzz --engine libafl` requires --input-at HEX"))?;

    let mut cmd = Command::new(&bin);
    cmd.arg("--binary")
        .arg(&args.binary)
        .arg("--input-at")
        .arg(format!("{input_at:#x}"))
        .arg("--input-max-len")
        .arg(args.input_max_len.to_string())
        .arg("--max-iters")
        .arg(args.max_iters.to_string())
        .arg("--max-insns")
        .arg(args.max_insns.to_string())
        .arg("--timeout-ms")
        .arg(args.timeout_ms.to_string())
        .arg("--seed")
        .arg(args.seed.to_string())
        .arg("--power-schedule")
        .arg(&args.power_schedule);

    if let Some(entry) = args.entry {
        cmd.arg("--entry").arg(format!("{entry:#x}"));
    }
    if let Some(at) = args.at {
        cmd.arg("--at").arg(format!("{at:#x}"));
    }
    if let Some(until) = args.run_until {
        cmd.arg("--run-until").arg(format!("{until:#x}"));
    }
    if let Some(ref snap) = args.from_snapshot {
        cmd.arg("--from-snapshot").arg(snap);
    }
    if let Some(ref reg) = args.input_len_reg {
        cmd.arg("--input-len-reg").arg(reg);
    }
    for &stop in &args.stop_at {
        cmd.arg("--stop-at").arg(format!("{stop:#x}"));
    }
    for seed_hex in &args.seed_hex {
        cmd.arg("--seed-hex").arg(seed_hex);
    }
    for tok_hex in &args.token_hex {
        cmd.arg("--token-hex").arg(tok_hex);
    }
    if let Some(ref cdir) = args.corpus_dir {
        cmd.arg("--corpus-dir").arg(cdir);
    }
    if let Some(ref sdir) = args.crashes_dir {
        cmd.arg("--crashes-dir").arg(sdir);
    }
    // `gndli-fuzz` has no bundled specs or XDG discovery of its own; pass XDG only when no
    // explicit override is set and `--secure` is off.
    let libafl_sleigh =
        resolve_sleigh_dir_for(args.sleigh_dir.as_deref(), args.sandbox).or_else(|| {
            if args.sandbox.is_secure() {
                None
            } else {
                gndli_agent::discover_xdg_specs_dir()
            }
        });
    if let Some(sleigh) = libafl_sleigh {
        cmd.arg("--processors-dir").arg(sleigh);
    }
    if let Some(ref cache) = args.cache {
        cmd.arg("--isa-cache").arg(cache);
    }
    if !args.enable_calibration {
        cmd.arg("--no-calibration");
    }
    if !args.enable_cmplog {
        cmd.arg("--no-cmplog");
    }
    if args.enable_colorization {
        cmd.arg("--colorization");
    }
    if !args.enable_tokens {
        cmd.arg("--no-tokens");
    }
    if !args.enable_splice {
        cmd.arg("--no-splice");
    }
    if args.jit {
        cmd.arg("--jit");
    }
    if args.stop_on_crash {
        cmd.arg("--stop-on-crash");
    }
    if args.json {
        cmd.arg("--json");
    }

    let output = cmd.output().map_err(|io_err| {
        CliError::runtime(format!("failed to spawn `{}`: {io_err}", bin.display()))
    })?;
    out.write_all(&output.stdout)?;
    out.flush()?;
    err.write_all(&output.stderr)?;
    err.flush()?;
    if !output.status.success() {
        return Err(CliError::runtime(format!(
            "`gndli-fuzz` exited with status {}",
            output.status
        )));
    }
    Ok(())
}

fn find_libafl_bin() -> Option<PathBuf> {
    if let Some(env_bin) = std::env::var_os("GONDELI_FUZZ_BIN").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(env_bin);
        return if p.is_file() { Some(p) } else { None };
    }
    let exe_name = if cfg!(windows) {
        "gndli-fuzz.exe"
    } else {
        "gndli-fuzz"
    };
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join(exe_name);
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(exe_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}
