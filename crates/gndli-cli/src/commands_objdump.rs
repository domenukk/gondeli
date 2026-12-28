// SPDX-License-Identifier: MIT OR Apache-2.0
//! Argument parser and top-level driver for drop-in GNU `objdump` (`gndli objdump`).

#![forbid(unsafe_code)]

use std::io::Write;
use std::path::{Path, PathBuf};

use gndli_agent::sandbox::parse_strict_bool;
use gndli_agent::{DecompilePolicy, MAX_LOAD_BYTES, ProjectSession, SandboxMode, format_hex_addr};
use gndli_core::{ArchId, SymbolKind};
use gndli_loader::seeders::{demangle_program_symbols, demangle_symbol};
use gndli_loader::{BinaryFormat, LoadOptions, inspect_private_headers, load_bytes};

use crate::args::{
    CliCommand, parse_arch, parse_hex_u64, parse_usize, resolve_sleigh_dir_for, split_flag,
    take_val,
};
use crate::args_sub::GlobalPolicy;
use crate::commands::read_regular_file_bounded_checked;
use crate::error::CliError;
use crate::objdump_fmt::{
    display_symbol_name, dump_disassembly, dump_full_contents, dump_private_headers, format_addend,
    sanitize_line_comment, section_matches,
};

/// Default maximum total instructions disassembled by `gndli objdump -d` / `-D`.
pub const DEFAULT_OBJDUMP_MAX_INSNS: usize = 4_096;

/// Supported disassembly syntax flavors for `gndli objdump -M`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ObjdumpSyntax {
    /// Native SLEIGH display syntax (default).
    #[default]
    Sleigh,
    /// Intel operand syntax (x86 / x86_64).
    Intel,
    /// AT&T operand syntax (x86 / x86_64).
    Att,
}

impl ObjdumpSyntax {
    /// Parse an explicit `-M` flavor (`intel`, `att`, or `sleigh`), failing loudly on others.
    pub fn parse(raw: &str) -> Result<Self, CliError> {
        let mut selected = None;
        for part in raw.split(',') {
            let tok = part.trim().to_ascii_lowercase();
            if tok.is_empty() {
                continue;
            }
            let flavor = match tok.as_str() {
                "sleigh" => Self::Sleigh,
                "intel" => Self::Intel,
                "att" => Self::Att,
                other => {
                    return Err(CliError::usage(format!(
                        "unsupported objdump -M disassembler flavor `{other}` (supported: intel, att, sleigh)"
                    )));
                }
            };
            selected = Some(flavor);
        }
        selected.ok_or_else(|| {
            CliError::usage("empty objdump -M disassembler flavor (supported: intel, att, sleigh)")
        })
    }
}

/// Options for the `gndli objdump` drop-in subcommand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjdumpArgs {
    /// Target binary paths (at least one).
    pub binaries: Vec<PathBuf>,
    /// Disassemble executable instructions (`-d` / `--disassemble`).
    pub disassemble: bool,
    /// Disassemble all initialized sections (`-D` / `--disassemble-all`).
    pub disassemble_all: bool,
    /// Optional symbol filter (`--disassemble=<sym>`).
    pub disassemble_sym: Option<String>,
    /// Optional repeatable section filters (`-j <sec>` / `--section=<sec>`).
    pub sections: Vec<String>,
    /// Print full section hex + ASCII contents (`-s` / `--full-contents`).
    pub full_contents: bool,
    /// Print container-specific private headers (`-p` / `--private-headers`, also in `-x`).
    pub private_headers: bool,
    /// `true` when `-p`/`--private-headers` was requested directly (vs via `-x`).
    pub explicit_private_headers: bool,
    /// `true` when `-x` / `--all-headers` was requested.
    pub all_headers: bool,
    /// Print file header summary (`-f` / `--file-headers`).
    pub file_headers: bool,
    /// Print segment/section headers (`-h` / `--section-headers`).
    pub section_headers: bool,
    /// Print symbol table (`-t` / `--syms`).
    pub syms: bool,
    /// Print dynamic symbol table (`-T` / `--dynamic-syms`).
    pub dynamic_syms: bool,
    /// Print relocation records (`-r` / `--reloc`, inline under instructions when `-d`/`-D`).
    pub relocs: bool,
    /// Demangle Rust/C++ symbol names (`-C` / `--demangle`).
    pub demangle: bool,
    /// Interleave DWARF source lines (`-S` / `--source`; decompile fallback strictly gated).
    pub source: bool,
    /// Disassemble blocks of zeroes instead of eliding `...` (`-z` / `--disassemble-zeroes`).
    pub disassemble_zeroes: bool,
    /// Omit raw instruction hex bytes (`--no-show-raw-insn`).
    pub no_show_raw_insn: bool,
    /// Wide single-line formatting without wrapping long byte sequences (`-w` / `--wide`).
    pub wide: bool,
    /// Prefix every line with full address / `<sym+off>` (`--prefix-addresses`).
    pub prefix_addresses: bool,
    /// Emit compilable Rust Edition 2024 source via `export_rs` (`--rust`).
    pub rust: bool,
    /// Disassembly syntax flavor (`-M intel|att|sleigh`).
    pub syntax: ObjdumpSyntax,
    /// Optional container format override (`-b binary` / `--target=binary`).
    pub target_format: Option<BinaryFormat>,
    /// Optional architecture override (`-m <arch>` / `--architecture=<arch>`).
    pub arch: Option<ArchId>,
    /// Virtual-address display offset (`--adjust-vma=<hex>`).
    pub adjust_vma: u64,
    /// Optional inclusive start address (`--start-address`).
    pub start_address: Option<u64>,
    /// Optional exclusive stop address (`--stop-address`).
    pub stop_address: Option<u64>,
    /// Maximum total instructions disassembled (`--max-insns` / `--count`).
    pub count: usize,
    /// Optional SLEIGH directory override.
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory.
    pub cache: Option<PathBuf>,
    /// Active sandbox policy.
    pub sandbox: SandboxMode,
    /// Active decompilation policy (enforced for `--rust` and `-S` decompile fallback).
    pub decompile_policy: DecompilePolicy,
}

impl ObjdumpArgs {
    /// Return the primary (first) binary path.
    #[must_use]
    pub fn primary_binary(&self) -> &Path {
        self.binaries
            .first()
            .map_or_else(|| Path::new(""), PathBuf::as_path)
    }

    pub(crate) const fn wants_disasm(&self) -> bool {
        self.disassemble || self.disassemble_all || self.disassemble_sym.is_some()
    }
}

fn parse_target_format(raw: &str) -> Result<BinaryFormat, CliError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "binary" | "raw" => Ok(BinaryFormat::Raw),
        "elf" => Ok(BinaryFormat::Elf),
        "pe" => Ok(BinaryFormat::Pe),
        "macho" | "mach-o" => Ok(BinaryFormat::MachO),
        other => Err(CliError::usage(format!(
            "unsupported objdump -b/--target format `{other}` (supported: binary, elf, pe, macho)"
        ))),
    }
}

#[derive(Default)]
struct ObjdumpParseState {
    disassemble: bool,
    disassemble_all: bool,
    disassemble_sym: Option<String>,
    sections: Vec<String>,
    full_contents: bool,
    private_headers: bool,
    explicit_private_headers: bool,
    all_headers: bool,
    file_headers: bool,
    section_headers: bool,
    syms: bool,
    dynamic_syms: bool,
    relocs: bool,
    demangle: bool,
    source: bool,
    disassemble_zeroes: bool,
    no_show_raw_insn: bool,
    wide: bool,
    prefix_addresses: bool,
    rust: bool,
    syntax: ObjdumpSyntax,
    target_format: Option<BinaryFormat>,
    arch: Option<ArchId>,
    adjust_vma: u64,
    start_address: Option<u64>,
    stop_address: Option<u64>,
    count: usize,
    sleigh_dir: Option<PathBuf>,
    cache: Option<PathBuf>,
}

impl ObjdumpParseState {
    fn apply_all_headers(&mut self, enabled: bool) {
        self.all_headers = enabled;
        self.file_headers = enabled;
        self.section_headers = enabled;
        self.private_headers = enabled;
        self.syms = enabled;
        self.dynamic_syms = enabled;
        self.relocs = enabled;
    }

    fn apply_short_cluster(
        &mut self,
        cluster: &str,
        iter: &mut std::slice::Iter<'_, String>,
    ) -> Result<(), CliError> {
        let mut chars = cluster.chars();
        while let Some(ch) = chars.next() {
            match ch {
                'd' => self.disassemble = true,
                'D' => self.disassemble_all = true,
                'f' => self.file_headers = true,
                'h' => self.section_headers = true,
                'p' => {
                    self.private_headers = true;
                    self.explicit_private_headers = true;
                }
                's' => self.full_contents = true,
                't' => self.syms = true,
                'T' => self.dynamic_syms = true,
                'r' => self.relocs = true,
                'C' => self.demangle = true,
                'w' => self.wide = true,
                'z' => self.disassemble_zeroes = true,
                'S' => {
                    self.source = true;
                    self.disassemble = true;
                }
                'x' => self.apply_all_headers(true),
                'j' | 'M' | 'b' | 'm' => {
                    let rest: String = chars.collect();
                    let val = if !rest.is_empty() {
                        rest
                    } else {
                        iter.next()
                            .cloned()
                            .ok_or_else(|| CliError::usage(format!("missing value for -{ch}")))?
                    };
                    match ch {
                        'j' => {
                            if val.trim().is_empty() {
                                return Err(CliError::usage("-j requires a section name"));
                            }
                            self.sections.push(val);
                        }
                        'M' => self.syntax = ObjdumpSyntax::parse(&val)?,
                        'b' => self.target_format = Some(parse_target_format(&val)?),
                        'm' => self.arch = Some(parse_arch(&val)?),
                        _ => {}
                    }
                    break;
                }
                other => {
                    return Err(CliError::usage(format!(
                        "unknown option `-{other}` in `{cluster}` for objdump"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Parse `gndli objdump` drop-in flags (including GNU short-flag clustering and multi-file args).
pub(crate) fn parse_objdump(
    rest: &[String],
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut st = ObjdumpParseState {
        count: DEFAULT_OBJDUMP_MAX_INSNS,
        ..ObjdumpParseState::default()
    };
    let mut pos = Vec::new();
    let mut literal = false;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if !literal && arg == "--" {
            literal = true;
            continue;
        }
        if !literal && arg.starts_with('-') && arg != "-" {
            if !arg.starts_with("--") && arg.len() > 2 && !arg.contains('=') {
                st.apply_short_cluster(&arg[1..], &mut iter)?;
                continue;
            }
            let (flag, inline) = split_flag(arg);
            match flag {
                "-d" => {
                    st.disassemble = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--disassemble" => match inline {
                    None => st.disassemble = true,
                    Some(v)
                        if v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("false") =>
                    {
                        st.disassemble =
                            parse_strict_bool(flag, Some(v)).map_err(CliError::usage)?;
                    }
                    Some(sym) => {
                        if sym.trim().is_empty() {
                            return Err(CliError::usage(
                                "--disassemble=<sym> requires a non-empty symbol name",
                            ));
                        }
                        st.disassemble = true;
                        st.disassemble_sym = Some(sym.to_string());
                    }
                },
                "-D" | "--disassemble-all" => {
                    st.disassemble_all =
                        parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "-j" | "--section" => {
                    let sec = take_val(flag, inline, &mut iter)?;
                    if sec.trim().is_empty() {
                        return Err(CliError::usage(format!("{flag} requires a section name")));
                    }
                    st.sections.push(sec);
                }
                "-s" | "--full-contents" => {
                    st.full_contents = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "-p" | "--private-headers" => {
                    let enabled = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                    st.private_headers = enabled;
                    st.explicit_private_headers = enabled;
                }
                "-f" | "--file-headers" => {
                    st.file_headers = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "-h" | "--section-headers" | "--headers" => {
                    st.section_headers =
                        parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "-t" | "--syms" => {
                    st.syms = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "-T" | "--dynamic-syms" => {
                    st.dynamic_syms = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "-r" | "--reloc" => {
                    st.relocs = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "-C" | "--demangle" => {
                    st.demangle = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "-S" | "--source" => {
                    let enabled = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                    st.source = enabled;
                    if enabled {
                        st.disassemble = true;
                    }
                }
                "-z" | "--disassemble-zeroes" => {
                    st.disassemble_zeroes =
                        parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--no-show-raw-insn" => {
                    st.no_show_raw_insn =
                        parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--show-raw-insn" => {
                    st.no_show_raw_insn =
                        !parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "-w" | "--wide" => {
                    st.wide = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--prefix-addresses" => {
                    st.prefix_addresses =
                        parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--rust" => {
                    st.rust = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "-x" | "--all-headers" => {
                    let enabled = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                    st.apply_all_headers(enabled);
                }
                "-M" | "--disassembler-options" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    st.syntax = ObjdumpSyntax::parse(&raw)?;
                }
                "-b" | "--target" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    st.target_format = Some(parse_target_format(&raw)?);
                }
                "-m" | "--architecture" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    st.arch = Some(parse_arch(&raw)?);
                }
                "--adjust-vma" => {
                    st.adjust_vma = parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?;
                }
                "--start-address" => {
                    st.start_address =
                        Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?);
                }
                "--stop-address" => {
                    st.stop_address =
                        Some(parse_hex_u64(&take_val(flag, inline, &mut iter)?, flag)?);
                }
                "--max-insns" | "--count" => {
                    let parsed = parse_usize(&take_val(flag, inline, &mut iter)?, flag)?;
                    if parsed == 0 {
                        return Err(CliError::usage(format!("{flag} must be at least 1")));
                    }
                    st.count = parsed;
                }
                "--sleigh-dir" => {
                    st.sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--cache" => st.cache = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "unknown option `{flag}` for objdump"
                    )));
                }
            }
        } else {
            pos.push(arg.clone());
        }
    }
    if let (Some(start), Some(stop)) = (st.start_address, st.stop_address)
        && start >= stop
    {
        return Err(CliError::usage(format!(
            "--start-address ({start:#x}) must be strictly less than --stop-address ({stop:#x})"
        )));
    }
    if st.target_format == Some(BinaryFormat::Raw) && st.arch.is_none() {
        return Err(CliError::usage(
            "objdump `-b binary` requires `-m <arch>` (e.g. `-b binary -m x86_64`)",
        ));
    }
    if pos.is_empty() {
        return Err(CliError::usage("missing required argument <binary>"));
    }
    if !st.disassemble
        && !st.disassemble_all
        && st.disassemble_sym.is_none()
        && !st.full_contents
        && !st.private_headers
        && !st.file_headers
        && !st.section_headers
        && !st.syms
        && !st.dynamic_syms
        && !st.relocs
        && !st.rust
    {
        st.file_headers = true;
        st.section_headers = true;
    }

    Ok(CliCommand::Objdump(ObjdumpArgs {
        binaries: pos.into_iter().map(PathBuf::from).collect(),
        disassemble: st.disassemble,
        disassemble_all: st.disassemble_all,
        disassemble_sym: st.disassemble_sym,
        sections: st.sections,
        full_contents: st.full_contents,
        private_headers: st.private_headers,
        explicit_private_headers: st.explicit_private_headers,
        all_headers: st.all_headers,
        file_headers: st.file_headers,
        section_headers: st.section_headers,
        syms: st.syms,
        dynamic_syms: st.dynamic_syms,
        relocs: st.relocs,
        demangle: st.demangle,
        source: st.source,
        disassemble_zeroes: st.disassemble_zeroes,
        no_show_raw_insn: st.no_show_raw_insn,
        wide: st.wide,
        prefix_addresses: st.prefix_addresses,
        rust: st.rust,
        syntax: st.syntax,
        target_format: st.target_format,
        arch: st.arch,
        adjust_vma: st.adjust_vma,
        start_address: st.start_address,
        stop_address: st.stop_address,
        count: st.count,
        sleigh_dir: st.sleigh_dir,
        cache: st.cache,
        sandbox: policy.sandbox,
        decompile_policy: policy.decompile,
    }))
}

/// Execute `gndli objdump` across one or more positional input binaries.
pub(crate) fn cmd_objdump<W: Write>(args: &ObjdumpArgs, out: &mut W) -> Result<(), CliError> {
    if args.rust {
        args.decompile_policy.check("objdump --rust")?;
    }
    for binary in &args.binaries {
        run_objdump_one(binary, args, out)?;
    }
    out.flush()?;
    Ok(())
}

fn run_objdump_one<W: Write>(
    binary: &Path,
    args: &ObjdumpArgs,
    out: &mut W,
) -> Result<(), CliError> {
    let bytes = read_regular_file_bounded_checked(binary, MAX_LOAD_BYTES, args.sandbox)?;
    let is_raw_override = args.target_format == Some(BinaryFormat::Raw);
    let load_opts = LoadOptions {
        format_override: args.target_format,
        arch: args.arch,
        base_addr: if is_raw_override {
            Some(args.adjust_vma)
        } else {
            None
        },
        ..LoadOptions::default()
    };
    let effective_adjust = if is_raw_override { 0 } else { args.adjust_vma };
    let (mut db, report) = load_bytes(&bytes, &load_opts)?;
    if matches!(args.syntax, ObjdumpSyntax::Intel | ObjdumpSyntax::Att)
        && !matches!(report.arch, ArchId::X86 | ArchId::X86_64)
    {
        let flavor = if args.syntax == ObjdumpSyntax::Att {
            "att"
        } else {
            "intel"
        };
        return Err(CliError::usage(format!(
            "objdump `-M {flavor}` is only supported for x86/x86_64 (binary is `{}`); use `-M sleigh`",
            report.arch
        )));
    }
    let has_text_sections = args.file_headers
        || args.section_headers
        || args.private_headers
        || args.full_contents
        || args.syms
        || args.dynamic_syms
        || args.relocs
        || args.wants_disasm();

    if args.demangle && !args.rust {
        let _updated = demangle_program_symbols(&mut db)?;
    }
    let view = db.view();

    if has_text_sections {
        writeln!(
            out,
            "\n{}:     file format {}-{}\n",
            binary.display(),
            report.format.to_string().to_ascii_lowercase(),
            report.arch
        )?;
    }
    if args.file_headers {
        writeln!(
            out,
            "architecture: {}, endian: {}",
            report.arch, report.endian
        )?;
        if let Some(ep) = report.entry_points.first() {
            writeln!(
                out,
                "start address {:#018x}\n",
                ep.offset.wrapping_add(effective_adjust)
            )?;
        }
    }
    if args.private_headers {
        match inspect_private_headers(&bytes) {
            Ok(hdrs) => dump_private_headers(&hdrs, out)?,
            Err(gndli_loader::LoaderError::UnsupportedFormat { .. })
                if !args.explicit_private_headers => {}
            Err(err) => return Err(err.into()),
        }
    }
    if args.section_headers {
        writeln!(
            out,
            "Sections:\nIdx Name          Size              VMA               Perms"
        )?;
        for (idx, seg) in view.segments().enumerate() {
            if !section_matches(&seg.name, &args.sections) {
                continue;
            }
            writeln!(
                out,
                "{idx:>3} {:<13} {:016x}  {:016x}  {:?}",
                seg.name,
                seg.range.len(),
                seg.range.start.wrapping_add(effective_adjust),
                seg.perms
            )?;
        }
        writeln!(out)?;
    }
    if args.syms {
        writeln!(out, "SYMBOL TABLE:")?;
        for sym in view.symbols() {
            writeln!(
                out,
                "{:016x}  {:<10} {}",
                sym.addr.offset.wrapping_add(effective_adjust),
                format!("{:?}", sym.kind),
                display_symbol_name(&sym.name, args.demangle)
            )?;
        }
        writeln!(out)?;
    }
    if args.dynamic_syms {
        writeln!(out, "DYNAMIC SYMBOL TABLE:")?;
        let mut dyn_syms: Vec<_> = view
            .symbols()
            .filter(|s| matches!(s.kind, SymbolKind::Import | SymbolKind::Export))
            .collect();
        dyn_syms.sort_by(|a, b| a.addr.cmp(&b.addr).then_with(|| a.name.cmp(&b.name)));
        for sym in dyn_syms {
            writeln!(
                out,
                "{:016x}  {:<10} {}",
                sym.addr.offset.wrapping_add(effective_adjust),
                format!("{:?}", sym.kind),
                display_symbol_name(&sym.name, args.demangle)
            )?;
        }
        writeln!(out)?;
    }
    if args.relocs && (!args.wants_disasm() || args.all_headers) {
        writeln!(out, "RELOCATION RECORDS:")?;
        writeln!(out, "{:<16}  {:<24}  VALUE", "OFFSET", "TYPE")?;
        let mut relocs: Vec<_> = view.relocations().collect();
        relocs.sort_by(|a, b| a.addr.cmp(&b.addr).then_with(|| a.kind.cmp(&b.kind)));
        for rel in relocs {
            if !args.sections.is_empty()
                && !view
                    .segment_at(rel.addr)
                    .is_some_and(|s| section_matches(&s.name, &args.sections))
            {
                continue;
            }
            let target = if let Some(sid) = rel.target_symbol
                && let Some(sym) = view.symbol(sid)
            {
                display_symbol_name(&sym.name, args.demangle)
            } else if let Some(taddr) = rel.target_addr {
                format_hex_addr(taddr.offset.wrapping_add(effective_adjust))
            } else {
                "*ABS*".to_string()
            };
            writeln!(
                out,
                "{:016x}  {:<24}  {}{}",
                rel.addr.offset.wrapping_add(effective_adjust),
                rel.kind,
                target,
                format_addend(rel.addend)
            )?;
        }
        writeln!(out)?;
    }
    if args.full_contents {
        let mut fmt_args = args.clone();
        fmt_args.adjust_vma = effective_adjust;
        dump_full_contents(&view, &fmt_args, out)?;
    }

    if args.wants_disasm() || args.rust {
        let session = ProjectSession::with_paths(
            resolve_sleigh_dir_for(args.sleigh_dir.as_deref(), args.sandbox),
            args.cache.clone(),
        );
        session.set_sandbox_mode(args.sandbox)?;
        session.set_decompile_policy(args.decompile_policy)?;
        let (_rep, _, _) = session.load_binary_bytes(&bytes, &load_opts, true)?;
        if args.wants_disasm() {
            let mut fmt_args = args.clone();
            fmt_args.adjust_vma = effective_adjust;
            dump_disassembly(&session, &view, &report.entry_points, &fmt_args, out)?;
        }
        if args.rust {
            let tu = session.export_rs(None, None)?;
            let safe_bin = sanitize_line_comment(&binary.display().to_string());
            writeln!(
                out,
                "// {safe_bin}: file format {}-{} (Rust Edition 2024)",
                report.format.to_string().to_ascii_lowercase(),
                report.arch
            )?;
            if args.demangle {
                let mut funcs: Vec<_> = view.functions().collect();
                funcs.sort_by_key(|f| f.entry);
                for f in funcs {
                    if let Some(dem) = demangle_symbol(&f.name) {
                        writeln!(
                            out,
                            "// {} {} => {}",
                            format_hex_addr(f.entry.offset),
                            sanitize_line_comment(&f.name),
                            sanitize_line_comment(&dem.demangled)
                        )?;
                    }
                }
            }
            writeln!(out, "{}", tu.source)?;
        }
    }
    Ok(())
}
