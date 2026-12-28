// SPDX-License-Identifier: MIT OR Apache-2.0
//! Command-line argument parsing and fail-closed flag validation for `gndli-fuzz`.

#![forbid(unsafe_code)]

use std::env;
use std::ffi::OsString;
use std::path::PathBuf;
use std::str::FromStr;

use gndli_fuzz::{FuzzError, FuzzStrategyConfig, MAX_FAULT_RATE_BPS, PowerScheduleKind};

/// Usage text printed by `gndli-fuzz --help`.
pub(crate) const USAGE: &str = "\
Usage: gndli-fuzz (--binary <elf> | --raw-hex <hex>) --input-at <addr> \
[--processors-dir <dir>] [--lang <id>] [--cspec <id>] [--isa-cache <file>] \
[--entry <addr>] [--at <addr>] [--run-until <addr>] [--from-snapshot <file>] \
[--stop-at <addr>] [--input-len-reg <reg>] [--input-max-len <n>] \
[--max-iters <n>] [--max-insns <n>] [--timeout-ms <n>] [--seed <n>] \
[--seed-hex <hex>] [--token-hex <hex>] [--power-schedule fast|explore|exploit] \
[--jit] [--secure] [--sancov-8bit] [--launcher] [--cores <spec>] \
[--broker-port <port>] [--colorization] [--no-calibration] [--no-cmplog] \
[--no-tokens] [--no-splice] [--stop-on-crash] [--cmin] [--tmin] \
[--corpus-dir <dir>] [--crashes-dir <dir>] \
[--cached-corpus [--cached-corpus-size <n>]] \
[--lua-mutator <file.lua> [--lua-max-fuel <n>]] \
[--nautilus <file.json> | --nautilus --grammar <file.json>] \
[--grammar-depth <n>] [--grammar-seeds <n>] \
[--compare-baseline <a.json> --compare-variant <b.json>] [--json]

Environment:
  GONDELI_SLEIGH_DIR      Directory containing SLEIGH processor specs
  GONDELI_GHIDRA_SLA_DIR  Fallback directory containing Ghidra .sla processor specs";

/// Parsed command-line options for `gndli-fuzz`.
#[derive(Default)]
pub(crate) struct CliArgs {
    pub(crate) binary: Option<PathBuf>,
    pub(crate) raw_hex: Option<String>,
    pub(crate) raw_base: u64,
    pub(crate) lang: Option<String>,
    pub(crate) cspec: Option<String>,
    pub(crate) processors_dir: Option<PathBuf>,
    pub(crate) isa_cache: Option<PathBuf>,
    pub(crate) seeds: Vec<Vec<u8>>,
    pub(crate) compare_baseline: Option<PathBuf>,
    pub(crate) compare_variant: Option<PathBuf>,
    pub(crate) json: bool,
    pub(crate) help: bool,
    pub(crate) fault_rate_explicit: bool,
    pub(crate) cfg: FuzzStrategyConfig,
}

/// Resolve the default processors directory from environment variables:
/// prefers `GONDELI_SLEIGH_DIR`, falling back to `GONDELI_GHIDRA_SLA_DIR`.
pub(crate) fn resolve_processors_dir() -> Option<PathBuf> {
    resolve_processors_dir_from(
        env::var_os("GONDELI_SLEIGH_DIR"),
        env::var_os("GONDELI_GHIDRA_SLA_DIR"),
    )
}

/// Pure helper resolving `processors_dir` from explicit optional env values (testable
/// without mutating process-global environment variables).
pub(crate) fn resolve_processors_dir_from(
    sleigh_dir: Option<OsString>,
    ghidra_sla_dir: Option<OsString>,
) -> Option<PathBuf> {
    sleigh_dir
        .filter(|v| !v.is_empty())
        .or_else(|| ghidra_sla_dir.filter(|v| !v.is_empty()))
        .map(PathBuf::from)
}

pub(crate) fn parse_u64(raw: &str) -> Result<u64, FuzzError> {
    let s = raw.trim().replace('_', "");
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
            .map_err(|e| FuzzError::Config(format!("invalid hex `{raw}`: {e}")))
    } else {
        s.parse::<u64>()
            .map_err(|e| FuzzError::Config(format!("invalid integer `{raw}`: {e}")))
    }
}

fn parse_usize(raw: &str, flag: &str) -> Result<usize, FuzzError> {
    let val = parse_u64(raw)?;
    usize::try_from(val)
        .map_err(|_| FuzzError::Config(format!("{flag} value `{raw}` exceeds platform usize")))
}

pub(crate) fn decode_hex(raw: &str) -> Result<Vec<u8>, FuzzError> {
    let clean: String = raw
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '_')
        .collect();
    if !clean.len().is_multiple_of(2) {
        return Err(FuzzError::Config(
            "hex input must have even length".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(clean.len() / 2);
    let (pairs, _) = clean.as_bytes().as_chunks::<2>();
    for pair in pairs {
        let s = core::str::from_utf8(pair)
            .map_err(|_| FuzzError::Config("non-UTF8 hex input".to_string()))?;
        let byte = u8::from_str_radix(s, 16)
            .map_err(|e| FuzzError::Config(format!("invalid hex byte `{s}`: {e}")))?;
        out.push(byte);
    }
    Ok(out)
}

fn next_arg(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, FuzzError> {
    it.next()
        .ok_or_else(|| FuzzError::Config(format!("missing value for `{flag}`")))
}

/// Parse `gndli-fuzz` argv (including argv[0]).
pub(crate) fn parse_cli(args: impl IntoIterator<Item = String>) -> Result<CliArgs, FuzzError> {
    let mut out = CliArgs {
        raw_base: 0x1000,
        processors_dir: resolve_processors_dir(),
        ..CliArgs::default()
    };
    let mut it = args.into_iter().skip(1).peekable();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => out.help = true,
            "--binary" => out.binary = Some(PathBuf::from(next_arg(&mut it, "--binary")?)),
            "--raw-hex" => out.raw_hex = Some(next_arg(&mut it, "--raw-hex")?),
            "--raw-base" => out.raw_base = parse_u64(&next_arg(&mut it, "--raw-base")?)?,
            "--lang" => out.lang = Some(next_arg(&mut it, "--lang")?),
            "--cspec" => out.cspec = Some(next_arg(&mut it, "--cspec")?),
            "--processors-dir" | "--sleigh-dir" => {
                out.processors_dir = Some(PathBuf::from(next_arg(&mut it, &arg)?));
            }
            "--isa-cache" => out.isa_cache = Some(PathBuf::from(next_arg(&mut it, "--isa-cache")?)),
            "--entry" => out.cfg.entry = Some(parse_u64(&next_arg(&mut it, "--entry")?)?),
            "--at" => out.cfg.at = Some(parse_u64(&next_arg(&mut it, "--at")?)?),
            "--run-until" => {
                out.cfg.run_until = Some(parse_u64(&next_arg(&mut it, "--run-until")?)?)
            }
            "--from-snapshot" => {
                out.cfg.from_snapshot = Some(PathBuf::from(next_arg(&mut it, "--from-snapshot")?));
            }
            "--input-at" => out.cfg.input_at = Some(parse_u64(&next_arg(&mut it, "--input-at")?)?),
            "--input-len-reg" => {
                out.cfg.input_len_reg = Some(next_arg(&mut it, "--input-len-reg")?)
            }
            "--stop-at" => out
                .cfg
                .stop_at
                .push(parse_u64(&next_arg(&mut it, "--stop-at")?)?),
            "--input-max-len" => {
                let raw = next_arg(&mut it, "--input-max-len")?;
                out.cfg.input_max_len = parse_usize(&raw, "--input-max-len")?;
            }
            "--map-size" => {
                let raw = next_arg(&mut it, "--map-size")?;
                out.cfg.map_size = parse_usize(&raw, "--map-size")?;
            }
            "--cmplog-capacity" => {
                let raw = next_arg(&mut it, "--cmplog-capacity")?;
                out.cfg.cmplog_capacity = parse_usize(&raw, "--cmplog-capacity")?;
            }
            "--max-iters" => out.cfg.max_iters = parse_u64(&next_arg(&mut it, "--max-iters")?)?,
            "--max-insns" => out.cfg.max_insns = parse_u64(&next_arg(&mut it, "--max-insns")?)?,
            "--timeout-ms" => out.cfg.timeout_ms = parse_u64(&next_arg(&mut it, "--timeout-ms")?)?,
            "--seed" => out.cfg.seed = parse_u64(&next_arg(&mut it, "--seed")?)?,
            "--seed-hex" => out
                .seeds
                .push(decode_hex(&next_arg(&mut it, "--seed-hex")?)?),
            "--token-hex" => out
                .cfg
                .tokens
                .push(decode_hex(&next_arg(&mut it, "--token-hex")?)?),
            "--corpus-dir" => {
                out.cfg.corpus_dir = Some(PathBuf::from(next_arg(&mut it, "--corpus-dir")?))
            }
            "--crashes-dir" => {
                out.cfg.crashes_dir = Some(PathBuf::from(next_arg(&mut it, "--crashes-dir")?))
            }
            "--power-schedule" => {
                out.cfg.power_schedule =
                    PowerScheduleKind::from_str(&next_arg(&mut it, "--power-schedule")?)?;
            }
            "--no-calibration" => out.cfg.enable_calibration = false,
            "--no-cmplog" => out.cfg.enable_cmplog = false,
            "--colorization" => out.cfg.enable_colorization = true,
            "--no-tokens" => out.cfg.enable_tokens = false,
            "--no-splice" => out.cfg.enable_splice = false,
            "--jit" => out.cfg.enable_jit = true,
            "--secure" => out.cfg.secure = true,
            other if other.starts_with("--secure=") => {
                let raw = &other["--secure=".len()..];
                match raw {
                    "true" => out.cfg.secure = true,
                    "false" => {
                        if out.cfg.secure {
                            return Err(FuzzError::Config(
                                "cannot downgrade --secure to --secure=false after --secure was enabled"
                                    .to_string(),
                            ));
                        }
                    }
                    _ => {
                        return Err(FuzzError::Config(format!(
                            "invalid boolean `{raw}` for `--secure` (expected `true` or `false`)"
                        )));
                    }
                }
            }
            "--stop-on-crash" => out.cfg.stop_on_first_crash = true,
            "--cached-corpus" => out.cfg.use_cached_corpus = true,
            "--cached-corpus-size" => {
                let raw = next_arg(&mut it, "--cached-corpus-size")?;
                out.cfg.cached_corpus_size = parse_usize(&raw, "--cached-corpus-size")?;
            }
            "--sancov-8bit" => out.cfg.enable_sancov_8bit = true,
            "--cmin" => out.cfg.enable_cmin = true,
            "--tmin" => out.cfg.enable_tmin = true,
            "--launcher" => out.cfg.enable_launcher = true,
            "--cores" => {
                out.cfg.cores = next_arg(&mut it, "--cores")?;
                out.cfg.enable_launcher = true;
            }
            "--broker-port" => {
                let p = parse_u64(&next_arg(&mut it, "--broker-port")?)?;
                out.cfg.broker_port = u16::try_from(p)
                    .map_err(|_| FuzzError::Config("broker-port must fit in u16".to_string()))?;
                out.cfg.enable_launcher = true;
            }
            "--fuzztruction-net" => out.cfg.enable_fuzztruction_net = true,
            "--nautilus" => {
                out.cfg.enable_nautilus = true;
                if let Some(peeked) = it.peek()
                    && !peeked.starts_with('-')
                    && let Some(path) = it.next()
                {
                    out.cfg.grammar_file = Some(PathBuf::from(path));
                }
            }
            "--grammar" => {
                out.cfg.grammar_file = Some(PathBuf::from(next_arg(&mut it, "--grammar")?));
                out.cfg.enable_nautilus = true;
            }
            "--grammar-depth" => {
                let raw = next_arg(&mut it, "--grammar-depth")?;
                out.cfg.grammar_depth = parse_usize(&raw, "--grammar-depth")?;
            }
            "--grammar-seeds" => {
                let raw = next_arg(&mut it, "--grammar-seeds")?;
                out.cfg.grammar_seeds = parse_usize(&raw, "--grammar-seeds")?;
            }
            "--lua-mutator" => {
                out.cfg.lua_mutator = Some(PathBuf::from(next_arg(&mut it, "--lua-mutator")?));
            }
            "--lua-max-fuel" => {
                let raw = next_arg(&mut it, "--lua-max-fuel")?;
                let val = parse_u64(&raw)?;
                out.cfg.lua_max_fuel = u32::try_from(val).map_err(|_| {
                    FuzzError::Config(format!("--lua-max-fuel value `{raw}` must fit in u32"))
                })?;
            }
            "--fault-rate-bps" => {
                let v = parse_u64(&next_arg(&mut it, "--fault-rate-bps")?)?;
                if v > u64::from(MAX_FAULT_RATE_BPS) {
                    return Err(FuzzError::Config(format!(
                        "--fault-rate-bps must be <= {MAX_FAULT_RATE_BPS} (got {v})"
                    )));
                }
                out.cfg.fault_injection_rate_bps = v as u16;
                out.fault_rate_explicit = true;
            }
            "--compare-baseline" => {
                out.compare_baseline =
                    Some(PathBuf::from(next_arg(&mut it, "--compare-baseline")?));
            }
            "--compare-variant" => {
                out.compare_variant = Some(PathBuf::from(next_arg(&mut it, "--compare-variant")?));
            }
            "--json" => out.json = true,
            other => return Err(FuzzError::Config(format!("unknown flag `{other}`"))),
        }
    }
    Ok(out)
}

/// Validate parsed CLI flags fail-closed before loading SLEIGH specs or target binaries.
pub(crate) fn validate_cli(args: &CliArgs) -> Result<(), FuzzError> {
    if args.fault_rate_explicit {
        return Err(FuzzError::Config(
            "--fault-rate-bps applies only to multi-message stateful traces; use \
             `gndli-fuzz-stateful inject-faults --rate-bps <N>` or `gndli_fuzz::FitmEngine`"
                .to_string(),
        ));
    }
    args.cfg.validate()
}
