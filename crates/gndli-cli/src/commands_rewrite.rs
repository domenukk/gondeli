// SPDX-License-Identifier: MIT OR Apache-2.0
//! Thin CLI handlers for `gndli rewrite`, `gndli query --rop` / `--crypto-scan`, and
//! `gndli spec fetch` backed by `gndli-loader` and `gndli-sleigh::spec_fetch`.

#![forbid(unsafe_code)]

use std::io::Write;
use std::path::PathBuf;

use gndli_agent::gndli_sleigh::spec_fetch::{
    SpecFetchLimits, extract_and_verify_bundle_bytes, parse_spec_manifest,
};
#[cfg(not(target_arch = "wasm32"))]
use gndli_agent::gndli_sleigh::spec_fetch::{
    install_spec_bundle, install_spec_dir, verify_spec_dir,
};
use gndli_agent::sandbox::parse_strict_bool;
use gndli_agent::{MAX_LOAD_BYTES, SandboxMode, decode_hex, default_xdg_specs_dir};
use gndli_loader::{
    CryptoHit, CryptoScanConfig, Gadget, GadgetArch, GadgetScanConfig, InstrumentationStub,
    LoadOptions, RewriteHook, RewriteReport, load_bytes, rewrite_elf_bytes, scan_crypto_view,
    scan_gadgets_view,
};
use serde::Serialize;

use crate::args::{
    CliCommand, QueryArgs, parse_hex_u64, parse_usize, reject_extra, split_flag, take_positional,
    take_val,
};
use crate::args_sub::GlobalPolicy;
use crate::commands::read_regular_file_bounded_checked;
use crate::commands_w2::SpecArgs;
use crate::error::CliError;
use crate::fs_safe::{reject_symlink_ancestors, reject_symlink_if_exists};

/// Maximum spec manifest file size accepted by `gndli spec fetch --manifest` (`16 MiB`).
const MAX_MANIFEST_BYTES: usize = 16 * 1024 * 1024;

/// Maximum standalone spec bundle size read in `--verify-only` mode (`512 MiB`).
const MAX_VERIFY_BUNDLE_BYTES: usize = 512 * 1024 * 1024;

/// Maximum number of `--hook` specs accepted by a single `gndli rewrite` invocation.
const MAX_REWRITE_HOOKS: usize = 256;

/// Maximum `--max-prefix` byte window accepted by `gndli query --rop`.
const MAX_ROP_PREFIX_BYTES: usize = 64;

/// Maximum `--max-gadgets` result cap accepted by `gndli query --rop`.
const MAX_ROP_GADGETS: usize = 100_000;

/// Usage string for `gndli rewrite`.
pub(crate) const REWRITE_USAGE: &str = concat!(
    "Usage: gndli rewrite <input.elf> (--out <output.elf> | --dry-run) --hook <VA:LEN[:STUB]>... [--secure] [--json]\n",
    "  --hook SPEC   Detour hook (repeatable): VA is hex, LEN is displaced prologue byte length\n",
    "                STUB: none | canary=HEX | ret-guard=LOW..HIGH | hex=BYTES\n",
    "  --out PATH    Destination path for the verified rewritten ELF64 (denied under --secure)\n",
    "  --dry-run     Plan trampolines in memory without writing to disk\n",
);

/// Parsed options for `gndli rewrite`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RewriteArgs {
    /// Input ELF64 (`x86_64` or `AArch64`) path.
    pub input: PathBuf,
    /// Output ELF64 path (required unless `dry_run` is `true`).
    pub out: Option<PathBuf>,
    /// Ordered list of trampoline hook specifications.
    pub hooks: Vec<RewriteHook>,
    /// Plan trampolines in memory without writing to disk.
    pub dry_run: bool,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

#[derive(Serialize)]
struct RewriteJsonOutput<'a> {
    input: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    out: Option<String>,
    dry_run: bool,
    #[serde(flatten)]
    report: &'a RewriteReport,
}

#[derive(Serialize)]
struct RopJsonOutput<'a> {
    binary: String,
    arch: String,
    count: usize,
    gadgets: &'a [Gadget],
}

#[derive(Serialize)]
struct CryptoScanJsonOutput<'a> {
    binary: String,
    count: usize,
    hits: &'a [CryptoHit],
}

#[derive(Serialize)]
struct SpecFetchVerifyBundleOutput {
    verified: bool,
    mode: &'static str,
    format: String,
    bundle_blake3: String,
    tree_blake3: String,
    files_verified: usize,
    total_bytes: usize,
}

fn parse_hook_stub(spec: &str) -> Result<InstrumentationStub, CliError> {
    if spec.is_empty() || spec.eq_ignore_ascii_case("none") {
        return Ok(InstrumentationStub::None);
    }
    if let Some(raw) = spec.strip_prefix("canary=") {
        let canary_value = parse_hex_u64(raw, "--hook canary")?;
        return Ok(InstrumentationStub::StackCanary { canary_value });
    }
    if let Some(raw) = spec.strip_prefix("ret-guard=") {
        let Some((lo_s, hi_s)) = raw.split_once("..") else {
            return Err(CliError::usage(format!(
                "invalid --hook ret-guard `{raw}` (expected LOW..HIGH)"
            )));
        };
        let allowed_low = parse_hex_u64(lo_s, "--hook ret-guard low")?;
        let allowed_high = parse_hex_u64(hi_s, "--hook ret-guard high")?;
        return Ok(InstrumentationStub::ReturnAddressGuard {
            allowed_low,
            allowed_high,
        });
    }
    if let Some(raw) = spec.strip_prefix("hex=") {
        let bytes = decode_hex(raw)
            .map_err(|err| CliError::usage(format!("invalid --hook hex `{raw}`: {err}")))?;
        return Ok(InstrumentationStub::CustomMachineCode { bytes });
    }
    Err(CliError::usage(format!(
        "unknown --hook stub `{spec}` (expected none, canary=HEX, ret-guard=LOW..HIGH, or hex=BYTES)"
    )))
}

fn parse_hook_spec(raw: &str) -> Result<RewriteHook, CliError> {
    let mut parts = raw.splitn(3, ':');
    let va_s = parts.next().unwrap_or("");
    let Some(len_s) = parts.next() else {
        return Err(CliError::usage(format!(
            "invalid --hook `{raw}` (expected VA:LEN[:STUB])"
        )));
    };
    let target_va = parse_hex_u64(va_s, "--hook")?;
    let displaced_len = parse_usize(len_s, "--hook len")?;
    let stub = match parts.next() {
        Some(rest) => parse_hook_stub(rest)?,
        None => InstrumentationStub::None,
    };
    Ok(RewriteHook {
        target_va,
        displaced_len,
        stub,
    })
}

/// Parse `gndli rewrite <input.elf> (--out <output.elf> | --dry-run) --hook <VA:LEN[:STUB]>...`.
pub(crate) fn parse_rewrite(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut out = None;
    let mut hooks = Vec::new();
    let mut dry_run = false;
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
                "--out" | "-o" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    if raw.is_empty() {
                        return Err(CliError::usage("--out requires a non-empty path"));
                    }
                    out = Some(PathBuf::from(raw));
                }
                "--hook" => {
                    if hooks.len() >= MAX_REWRITE_HOOKS {
                        return Err(CliError::usage(format!(
                            "at most {MAX_REWRITE_HOOKS} --hook flags are supported"
                        )));
                    }
                    let raw = take_val(flag, inline, &mut iter)?;
                    hooks.push(parse_hook_spec(&raw)?);
                }
                "--dry-run" => {
                    dry_run = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for rewrite"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let input = PathBuf::from(take_positional(&mut it, "input.elf")?);
    reject_extra(&mut it)?;
    if hooks.is_empty() {
        return Err(CliError::usage(
            "rewrite requires at least one --hook VA:LEN[:STUB]",
        ));
    }
    if !dry_run && out.is_none() {
        return Err(CliError::usage(
            "rewrite requires --out <output.elf> (or pass --dry-run)",
        ));
    }
    Ok(CliCommand::Rewrite(RewriteArgs {
        input,
        out,
        hooks,
        dry_run,
        json,
        sandbox: policy.sandbox,
    }))
}

/// Execute `gndli rewrite`.
pub(crate) fn cmd_rewrite<W: Write>(args: &RewriteArgs, out: &mut W) -> Result<(), CliError> {
    if !args.dry_run {
        args.sandbox.check_host_write("rewrite --out")?;
    }
    reject_symlink_ancestors(&args.input)?;
    let report = if args.dry_run {
        let bytes = read_regular_file_bounded_checked(&args.input, MAX_LOAD_BYTES, args.sandbox)?;
        let (_rewritten, rep) = rewrite_elf_bytes(&bytes, &args.hooks)?;
        rep
    } else {
        let Some(ref out_path) = args.out else {
            return Err(CliError::usage("rewrite requires --out <output.elf>"));
        };
        reject_symlink_if_exists(out_path)?;
        reject_symlink_ancestors(out_path)?;
        #[cfg(not(target_arch = "wasm32"))]
        {
            gndli_loader::rewrite_elf_file(&args.input, out_path, &args.hooks)?.rewrite
        }
        #[cfg(target_arch = "wasm32")]
        {
            let bytes =
                read_regular_file_bounded_checked(&args.input, MAX_LOAD_BYTES, args.sandbox)?;
            let (rewritten, rep) = rewrite_elf_bytes(&bytes, &args.hooks)?;
            crate::fs_safe::write_file_atomic_no_symlink(out_path, &rewritten)?;
            rep
        }
    };
    if args.json {
        let payload = RewriteJsonOutput {
            input: args.input.display().to_string(),
            out: args.out.as_ref().map(|p| p.display().to_string()),
            dry_run: args.dry_run,
            report: &report,
        };
        serde_json::to_writer_pretty(&mut *out, &payload)?;
        writeln!(out)?;
    } else {
        writeln!(
            out,
            "arch={:?} cave={:#x} cave_len={} output_len={} trampolines={} dry_run={}",
            report.arch,
            report.cave_vaddr,
            report.cave_len,
            report.output_len,
            report.trampolines.len(),
            args.dry_run
        )?;
        for t in &report.trampolines {
            writeln!(
                out,
                "  {:#x} (len={}) -> {:#x} (resume {:#x})",
                t.target_va, t.displaced_len, t.trampoline_va, t.resume_va
            )?;
        }
    }
    out.flush()?;
    Ok(())
}

/// Execute `gndli query <binary> --rop` without requiring a SLEIGH ISA compilation.
pub(crate) fn cmd_query_rop<W: Write>(
    args: &QueryArgs,
    max_prefix: Option<usize>,
    max_gadgets: Option<usize>,
    out: &mut W,
) -> Result<(), CliError> {
    let bytes = read_regular_file_bounded_checked(&args.binary, MAX_LOAD_BYTES, args.sandbox)?;
    let (db, report) = load_bytes(&bytes, &LoadOptions::default())?;
    let Some(arch) = GadgetArch::from_arch_id(report.arch) else {
        return Err(CliError::runtime(format!(
            "--rop is unsupported for architecture `{}` (expected x86_64, aarch64, riscv32, or riscv64)",
            report.arch
        )));
    };
    let mut cfg = GadgetScanConfig::for_arch(arch);
    if let Some(p) = max_prefix {
        if p > MAX_ROP_PREFIX_BYTES {
            return Err(CliError::usage(format!(
                "--max-prefix {p} exceeds maximum {MAX_ROP_PREFIX_BYTES} bytes"
            )));
        }
        cfg.max_prefix_bytes = p;
    }
    if let Some(m) = max_gadgets {
        if m > MAX_ROP_GADGETS {
            return Err(CliError::usage(format!(
                "--max-gadgets {m} exceeds maximum {MAX_ROP_GADGETS}"
            )));
        }
        cfg.max_gadgets = m;
    }
    let view = db.view();
    let gadgets = scan_gadgets_view(&view, &cfg);
    if args.json {
        let payload = RopJsonOutput {
            binary: args.binary.display().to_string(),
            arch: format!("{arch:?}"),
            count: gadgets.len(),
            gadgets: &gadgets,
        };
        serde_json::to_writer_pretty(&mut *out, &payload)?;
        writeln!(out)?;
    } else {
        writeln!(out, "gadgets: {} (arch={arch:?})", gadgets.len())?;
        for g in &gadgets {
            writeln!(
                out,
                "{:#018x}  [{:?}]  {}",
                g.addr.offset, g.kind, g.disassembly_hint
            )?;
        }
    }
    out.flush()?;
    Ok(())
}

/// Execute `gndli query <binary> --crypto-scan` without requiring a SLEIGH ISA compilation.
pub(crate) fn cmd_query_crypto<W: Write>(args: &QueryArgs, out: &mut W) -> Result<(), CliError> {
    let bytes = read_regular_file_bounded_checked(&args.binary, MAX_LOAD_BYTES, args.sandbox)?;
    let (db, _report) = load_bytes(&bytes, &LoadOptions::default())?;
    let view = db.view();
    let hits = scan_crypto_view(&view, &CryptoScanConfig::default());
    if args.json {
        let payload = CryptoScanJsonOutput {
            binary: args.binary.display().to_string(),
            count: hits.len(),
            hits: &hits,
        };
        serde_json::to_writer_pretty(&mut *out, &payload)?;
        writeln!(out)?;
    } else {
        writeln!(out, "crypto_hits: {}", hits.len())?;
        for h in &hits {
            writeln!(
                out,
                "{:#018x}  {} ({:?}, {:?}, {} bytes)",
                h.addr.offset, h.name, h.algo, h.endian, h.len
            )?;
        }
    }
    out.flush()?;
    Ok(())
}

/// Execute `gndli spec fetch <bundle-or-dir> [--dest DIR] [--expected-blake3 HEX] [--manifest FILE] [--verify-only]`.
pub(crate) fn cmd_spec_fetch<W: Write>(args: &SpecArgs, out: &mut W) -> Result<(), CliError> {
    if !args.verify_only {
        args.sandbox.check_host_write("spec fetch")?;
    }
    if args.expected_blake3.is_none() && args.manifest.is_none() {
        return Err(CliError::usage(
            "spec fetch requires --expected-blake3 HEX and/or --manifest FILE (unpinned bundles are refused)",
        ));
    }
    let manifest = match &args.manifest {
        Some(path) => {
            let raw = read_regular_file_bounded_checked(path, MAX_MANIFEST_BYTES, args.sandbox)?;
            let text = std::str::from_utf8(&raw).map_err(|err| {
                CliError::usage(format!(
                    "manifest `{}` is not valid UTF-8: {err}",
                    path.display()
                ))
            })?;
            Some(parse_spec_manifest(text).map_err(|e| CliError::runtime(e.to_string()))?)
        }
        None => None,
    };
    reject_symlink_ancestors(&args.model)?;
    let meta = std::fs::symlink_metadata(&args.model)?;
    if meta.file_type().is_symlink() {
        return Err(CliError::runtime(format!(
            "sandbox violation: refusing to follow symlink `{}`",
            args.model.display()
        )));
    }
    let limits = SpecFetchLimits::default();
    if args.verify_only {
        if meta.is_dir() {
            let Some(ref mf) = manifest else {
                return Err(CliError::usage(
                    "spec fetch --verify-only on a directory requires --manifest FILE",
                ));
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                let rep = verify_spec_dir(&args.model, mf, &limits)
                    .map_err(|e| CliError::runtime(e.to_string()))?;
                if args.json {
                    serde_json::to_writer_pretty(&mut *out, &rep)?;
                    writeln!(out)?;
                } else {
                    writeln!(
                        out,
                        "verified dir: files={} bytes={} tree_blake3={}",
                        rep.files_verified, rep.total_bytes, rep.tree_blake3
                    )?;
                }
                out.flush()?;
                return Ok(());
            }
            #[cfg(target_arch = "wasm32")]
            {
                let _unused = (mf, out);
                return Err(CliError::runtime(
                    "spec fetch directory verification is unsupported on wasm32",
                ));
            }
        }
        let bytes =
            read_regular_file_bounded_checked(&args.model, MAX_VERIFY_BUNDLE_BYTES, args.sandbox)?;
        let verified = extract_and_verify_bundle_bytes(
            &bytes,
            args.expected_blake3.as_deref(),
            manifest.as_ref(),
            &limits,
        )
        .map_err(|e| CliError::runtime(e.to_string()))?;
        let total_bytes: usize = verified.files.values().map(Vec::len).sum();
        if args.json {
            let payload = SpecFetchVerifyBundleOutput {
                verified: true,
                mode: "bundle",
                format: format!("{:?}", verified.format),
                bundle_blake3: verified.bundle_blake3,
                tree_blake3: verified.tree_blake3,
                files_verified: verified.files.len(),
                total_bytes,
            };
            serde_json::to_writer_pretty(&mut *out, &payload)?;
            writeln!(out)?;
        } else {
            writeln!(
                out,
                "verified bundle ({:?}): files={} bytes={} bundle_blake3={} tree_blake3={}",
                verified.format,
                verified.files.len(),
                total_bytes,
                verified.bundle_blake3,
                verified.tree_blake3
            )?;
        }
        out.flush()?;
        return Ok(());
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let dest = args
            .dest
            .clone()
            .or_else(default_xdg_specs_dir)
            .ok_or_else(|| {
                CliError::usage(
                    "spec fetch requires --dest DIR (no XDG_DATA_HOME/HOME directory found)",
                )
            })?;
        reject_symlink_ancestors(&dest)?;
        let report = if meta.is_dir() {
            let Some(ref mf) = manifest else {
                return Err(CliError::usage(
                    "spec fetch from a directory requires --manifest FILE",
                ));
            };
            install_spec_dir(&args.model, &dest, mf, &limits)
                .map_err(|e| CliError::runtime(e.to_string()))?
        } else {
            install_spec_bundle(
                &args.model,
                &dest,
                args.expected_blake3.as_deref(),
                manifest.as_ref(),
                &limits,
            )
            .map_err(|e| CliError::runtime(e.to_string()))?
        };
        if args.json {
            serde_json::to_writer_pretty(&mut *out, &report)?;
            writeln!(out)?;
        } else {
            writeln!(
                out,
                "installed: dest={} installed={} skipped={} bytes={} tree_blake3={}",
                dest.display(),
                report.files_installed,
                report.files_skipped,
                report.total_bytes,
                report.tree_blake3
            )?;
        }
        out.flush()?;
        Ok(())
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _unused = (out, limits, manifest);
        Err(CliError::runtime(
            "spec fetch installation is unsupported on wasm32 (use --verify-only)",
        ))
    }
}
