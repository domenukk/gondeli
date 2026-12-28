// SPDX-License-Identifier: MIT OR Apache-2.0
//! Argument types and parsers for `gndli patch` and `gndli asm`.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use gndli_agent::SandboxMode;
use gndli_agent::sandbox::parse_strict_bool;
use gndli_core::{ArchId, Perms};
use gndli_loader::PatchMode;

use crate::args::{
    CliCommand, parse_arch, parse_hex_u64, parse_usize, reject_extra, split_flag, take_positional,
    take_val,
};
use crate::args_sub::GlobalPolicy;
use crate::error::CliError;

/// Default minimum code-cave byte length for `gndli patch --caves`.
const DEFAULT_CAVE_MIN_LEN: usize = 16;

/// Payload source for `gndli patch --inject <SECTION>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InjectPayload {
    /// Inline hexadecimal bytes (`--hex`).
    Hex(String),
    /// Regular file containing raw payload bytes (`--payload-file`).
    File(PathBuf),
}

/// Operation selector for `gndli patch`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PatchAction {
    /// Patch raw hex bytes at virtual address or file offset `at`.
    Hex {
        /// Target address or file offset.
        at: u64,
        /// Lowercase/uppercase hex bytes.
        hex: String,
    },
    /// Assemble `insn` at `at` via `MiniAssembler` and patch it in.
    Asm {
        /// Target address or file offset.
        at: u64,
        /// Assembly instruction string.
        insn: String,
    },
    /// Write an architectural NOP sled of exact length `len` at `at`.
    Nop {
        /// Target address or file offset.
        at: u64,
        /// Exact NOP sled length in bytes (`>= 1`).
        len: usize,
    },
    /// Write a control-flow detour trampoline from `at` to `to_va`.
    Detour {
        /// Source virtual address (or file offset with `--file-offset`).
        at: u64,
        /// Destination virtual address.
        to_va: u64,
    },
    /// Apply a BPS1 or IPS delta patch file to `input`.
    Apply {
        /// Path to the BPS1 or IPS patch file.
        patch_file: PathBuf,
    },
    /// Append a new section or segment carrying `payload` to an ELF, PE, or Mach-O container.
    Inject {
        /// Section/segment name.
        section_name: String,
        /// Payload source (`--hex` or `--payload-file`).
        payload: InjectPayload,
        /// Requested segment/section permissions (defaults to `rx`).
        perms: Perms,
    },
    /// Scan executable segments for contiguous zero/NOP/INT3 code caves.
    Caves {
        /// Minimum cave length in bytes.
        min_len: usize,
    },
}

/// Options for `gndli patch`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchArgs {
    /// Path to the input binary.
    pub input: PathBuf,
    /// Explicit destination path for the patched binary (required unless `--caves`, `--dry-run`,
    /// `--bps-out`, or `--ips-out`).
    pub out: Option<PathBuf>,
    /// Selected patch operation.
    pub action: PatchAction,
    /// Optional architecture override (used for `--asm`, `--nop-len`, and `--detour` on raw blobs).
    pub arch: Option<ArchId>,
    /// Optional path to also emit a BPS1 delta patch against `input` (forbidden under `--secure`).
    pub bps_out: Option<PathBuf>,
    /// Optional path to also emit an IPS delta patch against `input` (forbidden under `--secure`).
    pub ips_out: Option<PathBuf>,
    /// Treat `--at` as a raw file offset instead of strictly resolving virtual addresses.
    pub file_offset: bool,
    /// Optional Fat Mach-O slice index.
    pub fat_slice: Option<usize>,
    /// Patch application mode (`in-place` or `grow-segment`).
    pub patch_mode: PatchMode,
    /// Validate and compute digests/warnings without writing any output files.
    pub dry_run: bool,
    /// Optional expected 64-hex-char BLAKE3 digest of `input` verified before patching.
    pub expected_blake3: Option<String>,
    /// Copy an existing `--out` destination to `<out>.bak` before overwriting (forbidden under
    /// `--secure`).
    pub backup: bool,
    /// Optional SLEIGH decode-back verification override for `--asm` (`None` = verify when
    /// `--sleigh-dir` or `--cache` is supplied; `Some(false)` = explicitly skip).
    pub verify: Option<bool>,
    /// Optional SLEIGH processor directory override (enables decode-back verification for `--asm`).
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory (enables decode-back verification for `--asm`).
    pub cache: Option<PathBuf>,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

/// Output format selector for `gndli asm --format`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AsmOutputFormat {
    /// Lowercase hexadecimal string (default).
    #[default]
    Hex,
    /// Raw binary machine-code bytes written directly to stdout.
    Raw,
    /// C byte array initializer (`const unsigned char shellcode[N] = { ... };`).
    C,
    /// Python bytes literal (`shellcode = b"\x..."`).
    Py,
    /// Structured JSON payload.
    Json,
}

impl AsmOutputFormat {
    /// Parse `"hex"`, `"raw"`, `"c"`, `"py"`, or `"json"`.
    pub fn parse(raw: &str) -> Result<Self, CliError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "hex" => Ok(Self::Hex),
            "raw" | "bin" => Ok(Self::Raw),
            "c" => Ok(Self::C),
            "py" | "python" => Ok(Self::Py),
            "json" => Ok(Self::Json),
            other => Err(CliError::usage(format!(
                "invalid asm --format `{other}` (expected hex, raw, c, py, or json)"
            ))),
        }
    }
}

/// Options for `gndli asm`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsmArgs {
    /// Parsed short architecture identifier (`None` when a full SLEIGH language ID is given).
    pub arch: Option<ArchId>,
    /// Raw architecture name or full SLEIGH language ID (e.g. `x86_64`, `MIPS:BE:32:default`).
    pub arch_spec: String,
    /// Origin address for PC-relative branch encoding (defaults to `0`).
    pub addr: u64,
    /// Instruction mnemonic and operands to assemble (empty when `file` is set).
    pub insn: String,
    /// Optional input file path (`-` reads assembly source from stdin).
    pub file: Option<PathBuf>,
    /// Output format (`hex`, `raw`, `c`, `py`, or `json`).
    pub format: AsmOutputFormat,
    /// Optional Tier-2 SLEIGH inverse-assembler override (`None` = auto when specs available).
    pub sleigh_asm: Option<bool>,
    /// Optional SLEIGH decode-back verification override (`None` = verify when `--sleigh-dir` or
    /// `--cache` is supplied; `Some(false)` = explicitly skip).
    pub verify: Option<bool>,
    /// Optional SLEIGH processor directory override (enables decode-back verification).
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory (enables decode-back verification).
    pub cache: Option<PathBuf>,
    /// Emit structured JSON output.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

pub(crate) fn parse_patch(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut out = None;
    let mut at = None;
    let mut hex = None;
    let mut asm = None;
    let mut nop_len = None;
    let mut detour = None;
    let mut apply = None;
    let mut inject = None;
    let mut payload_file = None;
    let mut perms = Perms::READ | Perms::EXECUTE;
    let mut perms_set = false;
    let mut caves = false;
    let mut min_len = DEFAULT_CAVE_MIN_LEN;
    let mut arch = None;
    let mut bps_out = None;
    let mut ips_out = None;
    let mut file_offset = false;
    let mut fat_slice = None;
    let mut patch_mode = PatchMode::InPlace;
    let mut patch_mode_set = false;
    let mut dry_run = false;
    let mut expected_blake3 = None;
    let mut backup = false;
    let mut verify = None;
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
                "-o" | "--out" => out = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--at" => at = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?),
                "--hex" => hex = Some(take_val(flag, inline, &mut iter)?),
                "--asm" => asm = Some(take_val(flag, inline, &mut iter)?),
                "--nop-len" => {
                    let n = parse_usize(&take_val(flag, inline, &mut iter)?, flag)?;
                    if n == 0 {
                        return Err(CliError::usage("--nop-len must be at least 1"));
                    }
                    nop_len = Some(n);
                }
                "--detour" => {
                    detour = Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?);
                }
                "--apply" => apply = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--inject" => {
                    let name = take_val(flag, inline, &mut iter)?;
                    if name.trim().is_empty() {
                        return Err(CliError::usage("--inject section name must not be empty"));
                    }
                    inject = Some(name);
                }
                "--payload-file" => {
                    payload_file = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--perms" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    perms = gndli_agent::parse_section_perms(&raw)
                        .map_err(|err| CliError::usage(err.to_string()))?;
                    perms_set = true;
                }
                "--caves" => caves = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--min-len" => {
                    min_len = parse_usize(&take_val(flag, inline, &mut iter)?, flag)?.max(1);
                }
                "--arch" => arch = Some(parse_arch(&take_val(flag, inline, &mut iter)?)?),
                "--bps-out" => bps_out = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--ips-out" => ips_out = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--file-offset" => {
                    file_offset = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--fat-slice" => {
                    fat_slice = Some(parse_usize(&take_val(flag, inline, &mut iter)?, flag)?);
                }
                "--patch-mode" => {
                    let raw = take_val(flag, inline, &mut iter)?
                        .trim()
                        .to_ascii_lowercase();
                    patch_mode = match raw.as_str() {
                        "in-place" | "in_place" | "inplace" => PatchMode::InPlace,
                        "grow-segment" | "grow_segment" | "grow" => PatchMode::GrowSegment,
                        other => {
                            return Err(CliError::usage(format!(
                                "invalid --patch-mode `{other}` (expected in-place or grow-segment)"
                            )));
                        }
                    };
                    patch_mode_set = true;
                }
                "--dry-run" => {
                    dry_run = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--expected-blake3" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    let _checked = gndli_agent::parse_blake3_hex(&raw)
                        .map_err(|err| CliError::usage(format!("--expected-blake3: {err}")))?;
                    expected_blake3 = Some(raw);
                }
                "--backup" => backup = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--verify" => {
                    verify = Some(parse_strict_bool(flag, inline).map_err(CliError::usage)?);
                }
                "--sleigh-dir" => {
                    sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--cache" => cache = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for patch"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let mut it = pos.into_iter();
    let input = PathBuf::from(take_positional(&mut it, "input")?);
    reject_extra(&mut it)?;

    if backup && out.is_none() {
        return Err(CliError::usage("patch --backup requires --out <output>"));
    }
    if inject.is_none() && (payload_file.is_some() || perms_set) {
        return Err(CliError::usage(
            "--payload-file and --perms are only valid with --inject <SECTION>",
        ));
    }
    if asm.is_none() && (verify.is_some() || sleigh_dir.is_some() || cache.is_some()) {
        return Err(CliError::usage(
            "patch --verify, --sleigh-dir, and --cache are only valid with --asm",
        ));
    }

    let standalone_hex = hex.is_some() && inject.is_none();
    let mode_count = usize::from(standalone_hex)
        + usize::from(asm.is_some())
        + usize::from(nop_len.is_some())
        + usize::from(detour.is_some())
        + usize::from(apply.is_some())
        + usize::from(inject.is_some())
        + usize::from(caves);
    if mode_count != 1 {
        return Err(CliError::usage(
            "patch requires exactly one of --hex, --asm, --nop-len, --detour, --apply, --inject, or --caves",
        ));
    }

    let has_sink = out.is_some() || bps_out.is_some() || ips_out.is_some() || dry_run;
    let action = if caves {
        if out.is_some()
            || backup
            || bps_out.is_some()
            || ips_out.is_some()
            || fat_slice.is_some()
            || at.is_some()
            || file_offset
            || patch_mode_set
        {
            return Err(CliError::usage(
                "patch --caves cannot be combined with --out, --backup, --bps-out, --ips-out, --fat-slice, --at, --file-offset, or --patch-mode",
            ));
        }
        PatchAction::Caves { min_len }
    } else if let Some(section_name) = inject {
        if at.is_some() || file_offset || patch_mode_set {
            return Err(CliError::usage(
                "patch --inject cannot be combined with --at, --file-offset, or --patch-mode",
            ));
        }
        let payload = match (hex, payload_file) {
            (Some(h), None) => InjectPayload::Hex(h),
            (None, Some(p)) => InjectPayload::File(p),
            (Some(_), Some(_)) => {
                return Err(CliError::usage(
                    "patch --inject accepts at most one of --hex or --payload-file",
                ));
            }
            (None, None) => {
                return Err(CliError::usage(
                    "patch --inject requires --hex HEX or --payload-file PATH",
                ));
            }
        };
        if !has_sink {
            return Err(CliError::usage(
                "patch --inject requires --out <output> (or --dry-run)",
            ));
        }
        PatchAction::Inject {
            section_name,
            payload,
            perms,
        }
    } else if let Some(patch_file) = apply {
        if fat_slice.is_some() || at.is_some() || file_offset || patch_mode_set {
            return Err(CliError::usage(
                "patch --apply cannot be combined with --fat-slice, --at, --file-offset, or --patch-mode",
            ));
        }
        if !has_sink {
            return Err(CliError::usage(
                "patch --apply requires --out <output> (or --dry-run)",
            ));
        }
        PatchAction::Apply { patch_file }
    } else if let Some(h) = hex {
        let addr = at.ok_or_else(|| CliError::usage("patch --hex requires --at HEX"))?;
        if !has_sink {
            return Err(CliError::usage("patch --hex requires --out <output>"));
        }
        PatchAction::Hex { at: addr, hex: h }
    } else if let Some(insn) = asm {
        let addr = at.ok_or_else(|| CliError::usage("patch --asm requires --at HEX"))?;
        if !has_sink {
            return Err(CliError::usage("patch --asm requires --out <output>"));
        }
        PatchAction::Asm { at: addr, insn }
    } else if let Some(len) = nop_len {
        let addr = at.ok_or_else(|| CliError::usage("patch --nop-len requires --at HEX"))?;
        if !has_sink {
            return Err(CliError::usage("patch --nop-len requires --out <output>"));
        }
        PatchAction::Nop { at: addr, len }
    } else {
        let to_va = detour.unwrap_or(0);
        let addr = at.ok_or_else(|| CliError::usage("patch --detour requires --at HEX"))?;
        if !has_sink {
            return Err(CliError::usage("patch --detour requires --out <output>"));
        }
        PatchAction::Detour { at: addr, to_va }
    };

    Ok(CliCommand::Patch(PatchArgs {
        input,
        out,
        action,
        arch,
        bps_out,
        ips_out,
        file_offset,
        fat_slice,
        patch_mode,
        dry_run,
        expected_blake3,
        backup,
        verify,
        sleigh_dir,
        cache,
        json,
        sandbox: policy.sandbox,
    }))
}

pub(crate) fn parse_asm(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut arch: Option<ArchId> = None;
    let mut arch_spec: Option<String> = None;
    let mut addr = 0u64;
    let mut file = None;
    let mut format = if json {
        AsmOutputFormat::Json
    } else {
        AsmOutputFormat::Hex
    };
    let mut sleigh_asm = None;
    let mut verify = None;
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
        if !literal && arg.starts_with('-') && arg != "-" {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--arch" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        return Err(CliError::usage("--arch must not be empty"));
                    }
                    if trimmed.contains(':') {
                        arch = None;
                        arch_spec = Some(trimmed.to_string());
                    } else {
                        let parsed = parse_arch(trimmed)?;
                        arch = Some(parsed);
                        arch_spec = Some(parsed.to_string());
                    }
                }
                "--addr" => addr = parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?,
                "--file" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    if raw.trim().is_empty() {
                        return Err(CliError::usage("--file requires a non-empty path or `-`"));
                    }
                    file = Some(PathBuf::from(raw));
                }
                "--format" => {
                    format = AsmOutputFormat::parse(&take_val(flag, inline, &mut iter)?)?;
                    if format == AsmOutputFormat::Json {
                        json = true;
                    }
                }
                "--sleigh-asm" => {
                    sleigh_asm = Some(parse_strict_bool(flag, inline).map_err(CliError::usage)?);
                }
                "--verify" => {
                    verify = Some(parse_strict_bool(flag, inline).map_err(CliError::usage)?);
                }
                "--sleigh-dir" => {
                    sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--cache" => cache = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--json" => {
                    json = true;
                    format = AsmOutputFormat::Json;
                }
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => return Err(CliError::usage(format!("unknown option `{flag}` for asm"))),
            }
        } else {
            pos.push(arg.clone());
        }
    }
    let insn = if file.is_some() {
        if let Some(extra) = pos.into_iter().next() {
            return Err(CliError::usage(format!(
                "asm --file cannot be combined with positional argument `{extra}`"
            )));
        }
        String::new()
    } else {
        let mut it = pos.into_iter();
        let stmt = take_positional(&mut it, "insn")?;
        reject_extra(&mut it)?;
        stmt
    };
    let arch_spec = arch_spec.ok_or_else(|| {
        CliError::usage(
            "asm requires --arch <x86|x86_64|aarch64|arm|thumb|riscv32|riscv64|LANG_ID>",
        )
    })?;
    Ok(CliCommand::Asm(AsmArgs {
        arch,
        arch_spec,
        addr,
        insn,
        file,
        format,
        sleigh_asm,
        verify,
        sleigh_dir,
        cache,
        json,
        sandbox: policy.sandbox,
    }))
}
