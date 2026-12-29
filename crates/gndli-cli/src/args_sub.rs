//! Per-subcommand argument parsers for `gndli`.

use std::path::PathBuf;

use gndli_agent::gndli_sleigh::{DisasmMode, DisasmSyntax};
use gndli_agent::sandbox::parse_strict_bool;
use gndli_agent::{
    DecompilePolicy, IrOutputMode, SandboxMode, StaticStdlibMode, merge_decompile_policy,
    parse_no_decompile_flag,
};
use gndli_core::BytePattern;

use crate::args::{
    CliCommand, DEFAULT_DISASM_COUNT, DEFAULT_EMU_MAX_INSNS, DecompileArgs, DecompileFormat,
    DisasmArgs, EmuArgs, EmuObservabilityFlags, InfoArgs, IrArgs, LoadArgs, QueryArgs, QueryFormat,
    QueryMode, VerifyArgs, parse_arch, parse_disasm_mode, parse_disasm_syntax, parse_hex_u64,
    parse_u64, parse_usize, reject_extra, split_flag, take_positional, take_val,
};
pub(crate) use crate::args_diff::{parse_diff, parse_unpack};
use crate::error::CliError;
use crate::obs::try_parse_obs_flag;

/// Monotonic global policy flags accepted before or after any subcommand.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GlobalPolicy {
    pub(crate) sandbox: SandboxMode,
    pub(crate) decompile: DecompilePolicy,
    pub(crate) secure_os: bool,
    pub(crate) format: crate::commands_w2::OutputFormat,
}

impl GlobalPolicy {
    pub(crate) fn try_parse_flag(
        &mut self,
        flag: &str,
        inline: Option<&str>,
    ) -> Result<bool, CliError> {
        match flag {
            "--secure" => {
                let parsed = SandboxMode::parse_bool_flag(flag, inline).map_err(CliError::usage)?;
                self.sandbox = self.sandbox.merge(parsed).map_err(CliError::usage)?;
                Ok(true)
            }
            "--secure-os" => {
                let parsed = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                if self.secure_os && !parsed {
                    return Err(CliError::usage(
                        "cannot downgrade --secure-os to --secure-os=false after --secure-os was enabled",
                    ));
                }
                if parsed {
                    self.secure_os = true;
                    self.sandbox = self
                        .sandbox
                        .merge(SandboxMode::Secure)
                        .map_err(CliError::usage)?;
                }
                Ok(true)
            }
            "--no-decompile" => {
                let parsed = parse_no_decompile_flag(flag, inline).map_err(CliError::usage)?;
                self.decompile =
                    merge_decompile_policy(self.decompile, parsed).map_err(CliError::usage)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

pub(crate) fn parse_info(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut base = None;
    let mut arch = None;
    let mut scan_patterns = Vec::new();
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
                "--base" => base = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?),
                "--arch" => arch = Some(parse_arch(&take_val(flag, inline, &mut iter)?)?),
                "--scan-pattern" => {
                    let pat = take_val(flag, inline, &mut iter)?;
                    let _compiled = BytePattern::parse(&pat).map_err(|err| {
                        CliError::usage(format!("invalid --scan-pattern `{pat}`: {err}"))
                    })?;
                    scan_patterns.push(pat);
                }
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => return Err(CliError::usage(format!("unknown option `{flag}` for info"))),
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let binary = PathBuf::from(take_positional(&mut it, "binary")?);
    reject_extra(&mut it)?;
    Ok(CliCommand::Info(InfoArgs {
        binary,
        base,
        arch,
        scan_patterns,
        json,
        sandbox: policy.sandbox,
    }))
}

pub(crate) fn parse_load(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut wal = None;
    let mut base = None;
    let mut arch = None;
    let mut type_archives = Vec::new();
    let mut fid_db = None;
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
                "--fid-db" => fid_db = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--wal" => wal = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--base" => base = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?),
                "--arch" => arch = Some(parse_arch(&take_val(flag, inline, &mut iter)?)?),
                "--type-archive" => {
                    type_archives.push(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => return Err(CliError::usage(format!("unknown option `{flag}` for load"))),
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let binary = PathBuf::from(take_positional(&mut it, "binary")?);
    reject_extra(&mut it)?;
    Ok(CliCommand::Load(LoadArgs {
        binary,
        wal,
        base,
        arch,
        type_archives,
        fid_db,
        json,
        sandbox: policy.sandbox,
    }))
}

pub(crate) fn parse_disasm(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut func = None;
    let mut hex = None;
    let mut stdin = false;
    let mut arch = None;
    let mut arch_spec = None;
    let mut addr = None;
    let mut count = DEFAULT_DISASM_COUNT;
    let mut syntax = DisasmSyntax::Sleigh;
    let mut detail = false;
    let mut pcode = false;
    let mut skip_data = false;
    let mut mode = DisasmMode::DEFAULT;
    let mut sleigh_dir = None;
    let mut cache = None;
    let mut lift_cache_dir = None;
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
                "--func" => func = Some(take_val(flag, inline, &mut iter)?),
                "--hex" => hex = Some(take_val(flag, inline, &mut iter)?),
                "--stdin" => stdin = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--arch" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    if raw.contains(':') {
                        if raw.trim().is_empty() {
                            return Err(CliError::usage("--arch must not be empty"));
                        }
                        arch = None;
                        arch_spec = Some(raw.trim().to_string());
                    } else {
                        let parsed = parse_arch(&raw)?;
                        arch = Some(parsed);
                        arch_spec = Some(raw.trim().to_string());
                    }
                }
                "--addr" => addr = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?),
                "--count" => count = parse_usize(&take_val(flag, inline, &mut iter)?, flag)?,
                "--syntax" => syntax = parse_disasm_syntax(&take_val(flag, inline, &mut iter)?)?,
                "--detail" => detail = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--pcode" => pcode = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--skip-data" => {
                    skip_data = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--mode" => mode |= parse_disasm_mode(&take_val(flag, inline, &mut iter)?)?,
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
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for disasm"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    if hex.is_some() && stdin {
        return Err(CliError::usage(
            "disasm --hex and --stdin are mutually exclusive",
        ));
    }
    let raw_mode = hex.is_some() || stdin;
    let binary = if raw_mode {
        if !pos.is_empty() {
            return Err(CliError::usage(
                "disasm --hex/--stdin cannot be combined with a <binary> argument",
            ));
        }
        if func.is_some() {
            return Err(CliError::usage(
                "disasm --hex/--stdin cannot be combined with --func (use --addr HEX)",
            ));
        }
        if arch.is_none() && arch_spec.is_none() {
            return Err(CliError::usage(
                "disasm --hex/--stdin requires --arch <NAME|LANG_ID>",
            ));
        }
        PathBuf::new()
    } else {
        if addr.is_some() {
            return Err(CliError::usage(
                "disasm --addr requires --hex or --stdin (use --func ADDR for binaries)",
            ));
        }
        if arch_spec.is_some() && arch.is_none() {
            return Err(CliError::usage(
                "SLEIGH language IDs in --arch require --hex or --stdin",
            ));
        }
        let mut it = pos.into_iter();
        let bin = PathBuf::from(take_positional(&mut it, "binary")?);
        reject_extra(&mut it)?;
        bin
    };
    Ok(CliCommand::Disasm(DisasmArgs {
        binary,
        hex,
        stdin,
        arch,
        arch_spec,
        addr,
        func,
        count,
        syntax,
        detail,
        pcode,
        skip_data,
        mode,
        sleigh_dir,
        cache,
        lift_cache_dir,
        json,
        sandbox: policy.sandbox,
    }))
}

pub(crate) fn parse_ir(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut func = "all".to_string();
    let mut mode: Option<IrOutputMode> = None;
    let mut count = DEFAULT_DISASM_COUNT;
    let mut sleigh_dir = None;
    let mut cache = None;
    let mut lift_cache_dir = None;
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
                "--func" => func = take_val(flag, inline, &mut iter)?,
                "--raw" if inline.is_none() => set_ir_mode(&mut mode, IrOutputMode::Raw)?,
                "--opt" if inline.is_none() => set_ir_mode(&mut mode, IrOutputMode::Opt)?,
                "--pcode" if inline.is_none() => set_ir_mode(&mut mode, IrOutputMode::Pcode)?,
                "--count" => count = parse_usize(&take_val(flag, inline, &mut iter)?, flag)?,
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
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => return Err(CliError::usage(format!("unknown option `{flag}` for ir"))),
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let binary = PathBuf::from(take_positional(&mut it, "binary")?);
    reject_extra(&mut it)?;
    Ok(CliCommand::Ir(IrArgs {
        binary,
        func,
        mode: mode.unwrap_or(IrOutputMode::Opt),
        count,
        sleigh_dir,
        cache,
        lift_cache_dir,
        json,
        sandbox: policy.sandbox,
    }))
}

fn set_ir_mode(slot: &mut Option<IrOutputMode>, next: IrOutputMode) -> Result<(), CliError> {
    if let Some(prev) = *slot
        && prev != next
    {
        return Err(CliError::usage(
            "specify at most one of --raw, --opt, or --pcode",
        ));
    }
    *slot = Some(next);
    Ok(())
}

pub(crate) fn parse_decompile(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut func = "all".to_string();
    let mut format = if json {
        DecompileFormat::Json
    } else {
        DecompileFormat::C
    };
    let mut out = None;
    let mut sleigh_dir = None;
    let mut cache = None;
    let mut lift_cache_dir = None;
    let mut prefix = None;
    let mut type_archives = Vec::new();
    let mut static_stdlib_mode = StaticStdlibMode::Keep;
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
                "--func" => func = take_val(flag, inline, &mut iter)?,
                "--format" => format = DecompileFormat::parse(&take_val(flag, inline, &mut iter)?)?,
                "--out" | "-o" => out = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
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
                "--prefix" => prefix = Some(take_val(flag, inline, &mut iter)?),
                "--type-archive" => {
                    type_archives.push(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--static-stdlib-mode" => {
                    let raw = take_val(flag, inline, &mut iter)?
                        .trim()
                        .to_ascii_lowercase();
                    static_stdlib_mode = match raw.as_str() {
                        "keep" => StaticStdlibMode::Keep,
                        "extern" => StaticStdlibMode::Extern,
                        "idiomatic" => StaticStdlibMode::Idiomatic,
                        other => {
                            return Err(CliError::usage(format!(
                                "invalid --static-stdlib-mode `{other}` (expected keep, extern, or idiomatic)"
                            )));
                        }
                    };
                }
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for decompile"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let binary = PathBuf::from(take_positional(&mut it, "binary")?);
    reject_extra(&mut it)?;
    Ok(CliCommand::Decompile(DecompileArgs {
        binary,
        func,
        format,
        out,
        sleigh_dir,
        cache,
        lift_cache_dir,
        prefix,
        type_archives,
        static_stdlib_mode,
        json,
        sandbox: policy.sandbox,
        decompile_policy: policy.decompile,
    }))
}

pub(crate) fn parse_emu(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut entry = None;
    let mut max_insns = DEFAULT_EMU_MAX_INSNS;
    let mut jit = false;
    let mut gdb = None;
    let mut gdb_source = None;
    let mut sleigh_dir = None;
    let mut cache = None;
    let mut obs = EmuObservabilityFlags::default();
    let mut env = Vec::new();
    let mut pos = Vec::new();
    let mut after_dash = Vec::new();
    let mut literal = false;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if !literal && arg == "--" {
            literal = true;
            continue;
        }
        if literal {
            after_dash.push(arg.clone());
            continue;
        }
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--entry" => {
                    entry = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?);
                }
                "--max-insns" => max_insns = parse_u64(&take_val(flag, inline, &mut iter)?, flag)?,
                "--jit" => jit = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--gdb" => gdb = Some(take_val(flag, inline, &mut iter)?),
                "--gdb-source" => {
                    gdb_source = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--env" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    let Some((key, _val)) = raw.split_once('=') else {
                        return Err(CliError::usage(format!(
                            "invalid --env `{raw}` (expected KEY=VAL)"
                        )));
                    };
                    if key.is_empty() || raw.contains('\0') {
                        return Err(CliError::usage(format!(
                            "invalid --env `{raw}` (key must be non-empty and free of NUL bytes)"
                        )));
                    }
                    env.push(raw);
                }
                "--sleigh-dir" => {
                    sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--cache" => cache = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    if !try_parse_obs_flag(&mut obs, flag, inline, &mut iter)? {
                        return Err(CliError::usage(format!("unknown option `{flag}` for emu")));
                    }
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    if obs.lua_fuel.is_some() && obs.lua_script.is_none() {
        return Err(CliError::usage("--lua-fuel requires --lua-script"));
    }
    let (binary, argv) = if pos.is_empty() {
        let mut it = after_dash.into_iter();
        let bin = PathBuf::from(take_positional(&mut it, "binary")?);
        (bin, it.collect())
    } else {
        let mut it = pos.into_iter();
        let bin = PathBuf::from(take_positional(&mut it, "binary")?);
        reject_extra(&mut it)?;
        (bin, after_dash)
    };
    Ok(CliCommand::Emu(EmuArgs {
        binary,
        entry,
        max_insns,
        jit,
        gdb,
        gdb_source,
        sleigh_dir,
        cache,
        obs,
        argv,
        env,
        json,
        sandbox: policy.sandbox,
        decompile_policy: policy.decompile,
    }))
}

pub(crate) fn parse_query(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut mode: Option<QueryMode> = None;
    let mut fleet_dir: Option<PathBuf> = None;
    let mut snap_target_addr: Option<String> = None;
    let mut snap_sym_regs: Vec<String> = Vec::new();
    let mut snap_verify_replay = true;
    let mut sleigh_dir = None;
    let mut cache = None;
    let mut promote_f3 = false;
    let mut z3 = false;
    let mut bitwuzla = false;
    let mut rop_max_prefix: Option<usize> = None;
    let mut rop_max_gadgets: Option<usize> = None;
    let mut cpg_ext = crate::args_query_ext::QueryExtFlags::default();
    let mut format = if policy.format == crate::commands_w2::OutputFormat::Sarif {
        QueryFormat::Sarif
    } else if json {
        QueryFormat::Json
    } else {
        QueryFormat::Text
    };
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
                "--file" => {
                    if mode.is_some() {
                        return Err(CliError::usage(
                            "specify only one of --file, --expr, --cwe-scan, or --symbex-target",
                        ));
                    }
                    mode = Some(QueryMode::File(PathBuf::from(take_val(
                        flag, inline, &mut iter,
                    )?)));
                }
                "--expr" => {
                    if mode.is_some() {
                        return Err(CliError::usage(
                            "specify only one of --file, --expr, --cwe-scan, or --symbex-target",
                        ));
                    }
                    mode = Some(QueryMode::Expr(take_val(flag, inline, &mut iter)?));
                }
                "--cwe-scan" => {
                    if mode.is_some() {
                        return Err(CliError::usage(
                            "specify only one of --file, --expr, --cwe-scan, or --symbex-target",
                        ));
                    }
                    mode = Some(QueryMode::CweScan);
                }
                "--symbex-target" => {
                    if mode.is_some() {
                        return Err(CliError::usage(
                            "specify only one of --file, --expr, --cwe-scan, --symbex-target, or --symbex-snapshot",
                        ));
                    }
                    let raw = take_val(flag, inline, &mut iter)?;
                    mode = Some(parse_symbex_target(&raw)?);
                }
                "--symbex-snapshot" => {
                    if mode.is_some() {
                        return Err(CliError::usage(
                            "specify only one of --file, --expr, --cwe-scan, --symbex-target, --symbex-snapshot, or --taint-concolic",
                        ));
                    }
                    mode = Some(QueryMode::SymbexSnapshot {
                        seed_path: PathBuf::from(take_val(flag, inline, &mut iter)?),
                        target_addr: None,
                        symbolic_regs: Vec::new(),
                        verify_replay: true,
                    });
                }
                "--taint-concolic" => {
                    if mode.is_some() {
                        return Err(CliError::usage(
                            "specify only one of --file, --expr, --cwe-scan, --symbex-target, --symbex-snapshot, or --taint-concolic",
                        ));
                    }
                    if parse_strict_bool(flag, inline).map_err(CliError::usage)? {
                        mode = Some(QueryMode::TaintConcolic { target_addr: None });
                    }
                }
                "--cpg-slice" => {
                    if mode.is_some() {
                        return Err(CliError::usage(
                            "--cpg-slice cannot be combined with another query mode",
                        ));
                    }
                    let addr = take_val(flag, inline, &mut iter)?;
                    mode = Some(crate::args_query_ext::cpg_slice_mode(addr)?);
                }
                "--rop" => {
                    if parse_strict_bool(flag, inline).map_err(CliError::usage)? {
                        if mode.is_some() {
                            return Err(CliError::usage(
                                "--rop cannot be combined with another query mode",
                            ));
                        }
                        mode = Some(QueryMode::Rop {
                            max_prefix: None,
                            max_gadgets: None,
                        });
                    }
                }
                "--crypto-scan" => {
                    if parse_strict_bool(flag, inline).map_err(CliError::usage)? {
                        if mode.is_some() {
                            return Err(CliError::usage(
                                "--crypto-scan cannot be combined with another query mode",
                            ));
                        }
                        mode = Some(QueryMode::CryptoScan);
                    }
                }
                "--max-prefix" => {
                    rop_max_prefix = Some(crate::args::parse_usize(
                        &take_val(flag, inline, &mut iter)?,
                        flag,
                    )?);
                }
                "--max-gadgets" => {
                    rop_max_gadgets = Some(crate::args::parse_usize(
                        &take_val(flag, inline, &mut iter)?,
                        flag,
                    )?);
                }
                _ if cpg_ext.try_parse(flag, inline, &mut iter)? => {}
                "--fleet" => {
                    if fleet_dir.is_some() {
                        return Err(CliError::usage("specify --fleet at most once"));
                    }
                    fleet_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--target-addr" => {
                    snap_target_addr = Some(take_val(flag, inline, &mut iter)?);
                }
                "--symbolic-reg" => {
                    snap_sym_regs.push(take_val(flag, inline, &mut iter)?);
                }
                "--verify-replay" => {
                    snap_verify_replay =
                        parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--sleigh-dir" => {
                    sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--cache" => cache = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--promote-f3" => {
                    promote_f3 = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--z3" => z3 = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--bitwuzla" => {
                    bitwuzla = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--format" => {
                    format = QueryFormat::parse(&take_val(flag, inline, &mut iter)?)?;
                    if format == QueryFormat::Json {
                        json = true;
                    }
                }
                "--json" => {
                    json = true;
                    if format == QueryFormat::Text {
                        format = QueryFormat::Json;
                    }
                }
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for query"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let (binary, mut mode) = if let Some(index_dir) = fleet_dir {
        reject_extra(&mut it)?;
        let (expr, cwe_scan) = match mode {
            None => (None, true),
            Some(QueryMode::Expr(e)) => (Some(e), false),
            Some(QueryMode::CweScan) => (None, true),
            Some(_) => {
                return Err(CliError::usage(
                    "--fleet may only be combined with --expr or --cwe-scan",
                ));
            }
        };
        (
            PathBuf::new(),
            QueryMode::Fleet {
                index_dir,
                expr,
                cwe_scan,
            },
        )
    } else {
        let binary = PathBuf::from(take_positional(&mut it, "binary")?);
        reject_extra(&mut it)?;
        let mode = mode.ok_or_else(|| {
            CliError::usage("query requires one of --file, --expr, --cwe-scan, --symbex-target, --symbex-snapshot, --taint-concolic, --cpg-slice, --rop, --crypto-scan, or --fleet")
        })?;
        (binary, mode)
    };
    if let QueryMode::SymbexSnapshot {
        ref mut target_addr,
        ref mut symbolic_regs,
        ref mut verify_replay,
        ..
    } = mode
    {
        *target_addr = snap_target_addr;
        *symbolic_regs = snap_sym_regs;
        *verify_replay = snap_verify_replay;
    } else if let QueryMode::TaintConcolic {
        ref mut target_addr,
    } = mode
    {
        if !snap_sym_regs.is_empty() {
            return Err(CliError::usage("--symbolic-reg requires --symbex-snapshot"));
        }
        *target_addr = snap_target_addr;
    } else if snap_target_addr.is_some() || !snap_sym_regs.is_empty() {
        return Err(CliError::usage(
            "--target-addr requires --symbex-snapshot or --taint-concolic; --symbolic-reg requires --symbex-snapshot",
        ));
    }
    if let QueryMode::Rop {
        ref mut max_prefix,
        ref mut max_gadgets,
    } = mode
    {
        *max_prefix = rop_max_prefix;
        *max_gadgets = rop_max_gadgets;
    } else if rop_max_prefix.is_some() || rop_max_gadgets.is_some() {
        return Err(CliError::usage(
            "--max-prefix and --max-gadgets require --rop",
        ));
    }
    cpg_ext.apply(&mut mode)?;
    if z3 && bitwuzla {
        return Err(CliError::usage("specify at most one of --z3 or --bitwuzla"));
    }
    if promote_f3 && mode != QueryMode::CweScan {
        return Err(CliError::usage("--promote-f3 requires --cwe-scan"));
    }
    if format == QueryFormat::Sarif && mode != QueryMode::CweScan {
        return Err(CliError::usage("--format sarif requires --cwe-scan"));
    }
    Ok(CliCommand::Query(QueryArgs {
        binary,
        mode,
        sleigh_dir,
        cache,
        promote_f3,
        z3,
        bitwuzla,
        format,
        json,
        sandbox: policy.sandbox,
    }))
}

fn parse_symbex_target(raw: &str) -> Result<QueryMode, CliError> {
    let (func, target_addr) = match raw.split_once(':') {
        Some((f, a)) => {
            let f = f.trim();
            let a = a.trim();
            if f.is_empty() || a.is_empty() {
                return Err(CliError::usage(
                    "invalid --symbex-target (expected <fn> or <fn:addr>)",
                ));
            }
            (f.to_string(), Some(a.to_string()))
        }
        None => {
            let f = raw.trim();
            if f.is_empty() {
                return Err(CliError::usage(
                    "invalid --symbex-target (expected <fn> or <fn:addr>)",
                ));
            }
            (f.to_string(), None)
        }
    };
    Ok(QueryMode::SymbexTarget { func, target_addr })
}

pub(crate) fn parse_verify(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut rungs = vec!["f0".to_string(), "f1".to_string()];
    let mut func = None;
    let mut candidate = None;
    let mut use_z3 = false;
    let mut recomp = false;
    let mut profile = "faithful".to_string();
    let mut unverified_source = false;
    let mut ext = crate::args_query_ext::VerifyExtArgs::default();
    let mut sleigh_dir = None;
    let mut cache = None;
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
                "--rungs" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    let parsed: Vec<String> = raw
                        .split(',')
                        .map(|s| s.trim().to_ascii_lowercase())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if parsed.is_empty() {
                        return Err(CliError::usage("--rungs must list at least one rung"));
                    }
                    for r in &parsed {
                        if !matches!(r.as_str(), "f0" | "f1" | "f2" | "f3" | "f4" | "f5") {
                            return Err(CliError::usage(format!(
                                "invalid verification rung `{r}` (expected f0..f5)"
                            )));
                        }
                    }
                    rungs = parsed;
                }
                "--func" => func = Some(take_val(flag, inline, &mut iter)?),
                "--candidate" | "--cand-func" => {
                    candidate = Some(take_val(flag, inline, &mut iter)?);
                }
                "--z3" => use_z3 = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--recomp" => {
                    recomp = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--profile" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    let _valid = gndli_agent::parse_build_profile(&raw)
                        .map_err(|e| CliError::usage(e.to_string()))?;
                    profile = raw.trim().to_ascii_lowercase();
                }
                "--unverified-source" => {
                    unverified_source = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--sleigh-dir" => {
                    sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--cache" => cache = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--json" => json = true,
                _ if ext.try_parse(flag, inline, &mut iter)? => {}
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for verify"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let binary = PathBuf::from(take_positional(&mut it, "binary")?);
    reject_extra(&mut it)?;
    ext.validate(recomp, policy.sandbox.is_secure())?;
    Ok(CliCommand::Verify(VerifyArgs {
        binary,
        rungs,
        func,
        candidate,
        use_z3,
        recomp,
        profile,
        unverified_source,
        ext,
        sleigh_dir,
        cache,
        json,
        sandbox: policy.sandbox,
        decompile_policy: policy.decompile,
    }))
}
