// SPDX-License-Identifier: MIT OR Apache-2.0
//! Synthetic DWARF source sidecars (`--gdb-source`) and GDB `monitor decomp <addr>` handler.
//!
//! Strictly gated on [`DecompilePolicy::Allowed`] so `--no-decompile` / dynamic-only sessions
//! never invoke the decompiler or emit decompiled source files.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use gndli_agent::gndli_decomp::synth_debug_sidecar;
use gndli_agent::gndli_decomp::synth_dwarf::{
    SynthArch, SynthElfType, SynthEndian, SynthFuncRange, SynthTarget,
};
use gndli_agent::gndli_sleigh::Decoder;
use gndli_agent::gndli_system::gdb::MonitorHandler;
use gndli_agent::{DecompilePolicy, ProjectSession, SandboxMode};
use gndli_core::{Address, ArchId, Endianness, FuncId, Perms};

use crate::args::SysBoard;
use crate::error::CliError;
use crate::fs_safe::{
    ensure_dir_no_symlink, reject_symlink_ancestors, reject_symlink_if_exists,
    write_file_atomic_no_symlink,
};

/// Maximum length of the sanitized function-name component in emitted sidecar filenames.
const MAX_STEM_NAME_LEN: usize = 48;

/// Minimum non-zero byte span emitted for a function lacking both an explicit size and spans.
const MIN_FUNC_SIZE_BYTES: u64 = 1;

/// Address-width threshold distinguishing ELF64 from ELF32 synthetic targets.
const ELF64_ADDR_BITS: u32 = 64;

/// Summary of synthetic DWARF sidecar files written to `--gdb-source <out_dir>`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct GdbSourceSummary {
    /// Number of functions successfully emitted as `.c` + `.debug.elf` pairs.
    pub(crate) emitted: usize,
    /// Number of functions skipped because decompilation or DWARF synthesis failed.
    pub(crate) skipped: usize,
}

struct FunctionTarget {
    entry: Address,
    id: FuncId,
    name: String,
    size: Option<u64>,
}

fn map_synth_arch(arch: ArchId) -> Option<SynthArch> {
    match arch {
        ArchId::X86 => Some(SynthArch::X86),
        ArchId::X86_64 => Some(SynthArch::X86_64),
        ArchId::Arm | ArchId::Thumb => Some(SynthArch::Arm),
        ArchId::Aarch64 => Some(SynthArch::Aarch64),
        ArchId::Riscv32 | ArchId::Riscv64 => Some(SynthArch::RiscV),
        ArchId::Mips32 | ArchId::Mips64 => Some(SynthArch::Mips),
        ArchId::Custom(_) => None,
    }
}

fn sanitize_func_stem(entry: u64, name: &str) -> String {
    let mut clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(MAX_STEM_NAME_LEN)
        .collect();
    if clean.is_empty() {
        clean.push_str("func");
    }
    format!("{entry:016x}_{clean}")
}

fn escape_gdb_quoted_path(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch == '\\' || ch == '"' {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

/// Decompile executable functions in `session` and write `<stem>.c`, `<stem>.debug.elf`, and a
/// `load.gdb` helper script into `out_dir`.
pub(crate) fn emit_gdb_source_sidecars(
    session: &ProjectSession,
    out_dir: &Path,
    sandbox: SandboxMode,
    decompile_policy: DecompilePolicy,
) -> Result<GdbSourceSummary, CliError> {
    decompile_policy.check("gdb-source")?;
    session.decompile_policy()?.check("gdb-source")?;
    sandbox.check_host_write("--gdb-source")?;
    let Some(out_dir_str) = out_dir.to_str() else {
        return Err(CliError::usage(
            "--gdb-source directory path must be valid UTF-8",
        ));
    };
    if out_dir_str.is_empty() {
        return Err(CliError::usage(
            "--gdb-source requires a non-empty directory path",
        ));
    }
    if out_dir_str.chars().any(char::is_control) {
        return Err(CliError::usage(
            "--gdb-source directory path must not contain control characters",
        ));
    }
    reject_symlink_if_exists(out_dir)?;
    reject_symlink_ancestors(out_dir)?;
    ensure_dir_no_symlink(out_dir)?;

    let view = session.view()?;
    let isa = session.ensure_isa()?;
    let info = isa.isa_info();
    let Some(synth_arch) = map_synth_arch(info.arch) else {
        return Err(CliError::runtime(format!(
            "--gdb-source is unsupported for architecture `{:?}`",
            info.arch
        )));
    };
    let target = SynthTarget {
        arch: synth_arch,
        endian: match info.endian {
            Endianness::Little => SynthEndian::Little,
            Endianness::Big => SynthEndian::Big,
        },
        is_64bit: info.addr_bits >= ELF64_ADDR_BITS,
        elf_type: SynthElfType::Exec,
    };

    let mut targets: Vec<FunctionTarget> = view
        .functions()
        .filter(|f| {
            view.segment_at(f.entry)
                .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
        })
        .map(|f| FunctionTarget {
            entry: f.entry,
            id: f.id,
            name: f.name.clone(),
            size: f.size,
        })
        .collect();
    targets.sort_by_key(|t| (t.entry, t.id));

    let mut script = String::from("# Generated by `gndli --gdb-source`\n");
    let mut summary = GdbSourceSummary::default();
    for func in targets {
        let Ok(dec) = session.decompile_function_with_format(func.id, false) else {
            summary.skipped += 1;
            continue;
        };
        let entry_va = func.entry.offset;
        let max_span_va = dec
            .source_map
            .spans
            .iter()
            .filter_map(|sp| (sp.addr.offset >= entry_va).then_some(sp.addr.offset))
            .max();
        let span_size = max_span_va.map_or(MIN_FUNC_SIZE_BYTES, |m| {
            m.saturating_sub(entry_va).saturating_add(1)
        });
        let size = func
            .size
            .filter(|&s| s > 0)
            .unwrap_or(span_size)
            .max(span_size);
        let stem = sanitize_func_stem(entry_va, &func.name);
        let c_name = format!("{stem}.c");
        let elf_name = format!("{stem}.debug.elf");
        let sidecar = match synth_debug_sidecar(
            &dec,
            target,
            &c_name,
            SynthFuncRange {
                name: &func.name,
                start_va: entry_va,
                size,
            },
        ) {
            Ok(bytes) => bytes,
            Err(_err) => {
                summary.skipped += 1;
                continue;
            }
        };
        write_file_atomic_no_symlink(&out_dir.join(&c_name), dec.c_code.as_bytes())?;
        write_file_atomic_no_symlink(&out_dir.join(&elf_name), &sidecar)?;
        let elf_path = out_dir.join(&elf_name);
        let elf_str = elf_path
            .to_str()
            .ok_or_else(|| CliError::usage("--gdb-source sidecar path must be valid UTF-8"))?;
        let escaped = escape_gdb_quoted_path(elf_str);
        let _w = writeln!(
            script,
            "add-symbol-file \"{escaped}\" -s .text {entry_va:#x}"
        );
        summary.emitted += 1;
    }
    write_file_atomic_no_symlink(&out_dir.join("load.gdb"), script.as_bytes())?;
    Ok(summary)
}

/// Build a GDB RSP `qRcmd` (`monitor <cmd>`) handler supporting `monitor decomp <addr|name>`
/// strictly gated on [`DecompilePolicy::Allowed`].
pub(crate) fn build_gdb_monitor_handler(
    session: Arc<ProjectSession>,
    decompile_policy: DecompilePolicy,
) -> MonitorHandler {
    Box::new(move |raw_cmd: &str| handle_monitor_command(&session, decompile_policy, raw_cmd))
}

fn handle_monitor_command(
    session: &ProjectSession,
    decompile_policy: DecompilePolicy,
    raw_cmd: &str,
) -> String {
    let trimmed = raw_cmd.trim();
    if trimmed.is_empty() || trimmed == "help" {
        return if decompile_policy.is_forbidden() {
            "monitor commands:\n  help                Show available monitor commands\n  info                Show GDB server and target status\n  ttd                 Show time-travel debugging cursor\n  decomp <addr|name>  (disabled by --no-decompile policy)\n"
                .to_string()
        } else {
            "monitor commands:\n  help                Show available monitor commands\n  info                Show GDB server and target status\n  ttd                 Show time-travel debugging cursor\n  decomp <addr|name>  Decompile the function at addr or symbol name\n"
                .to_string()
        };
    }
    let mut parts = trimmed.split_whitespace();
    let verb = parts.next().unwrap_or("");
    if matches!(verb, "decomp" | "decompile") {
        if let Err(err) = decompile_policy.check("monitor decomp") {
            return format!("error: {err}\n");
        }
        if let Err(err) = session
            .decompile_policy()
            .and_then(|p| p.check("monitor decomp").map_err(Into::into))
        {
            return format!("error: {err}\n");
        }
        let Some(target) = parts.next() else {
            return "usage: monitor decomp <addr|name>\n".to_string();
        };
        if parts.next().is_some() {
            return "usage: monitor decomp <addr|name>\n".to_string();
        }
        let frec = match session.resolve_function(target) {
            Ok(f) => f,
            Err(err) => return format!("error: {err}\n"),
        };
        return match session.decompile_function_with_format(frec.id, false) {
            Ok(dec) => {
                if dec.c_code.ends_with('\n') {
                    dec.c_code.clone()
                } else {
                    format!("{}\n", dec.c_code)
                }
            }
            Err(err) => format!("error: {err}\n"),
        };
    }
    format!("unknown monitor command `{verb}` (try `help`)\n")
}

/// Default primary CPU architecture and load address for a [`SysBoard`] preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BoardDefaultLoad {
    /// Primary CPU architecture.
    pub(crate) arch: ArchId,
    /// Default base load address (RAM or flash).
    pub(crate) base: u64,
}

/// Primary CPU architecture and default RAM load address for a [`SysBoard`] preset (used to
/// populate a [`ProjectSession`] when `gndli sys` serves `--gdb` or emits `--gdb-source`).
pub(crate) const fn sys_board_default_load(board: SysBoard) -> BoardDefaultLoad {
    use gndli_agent::gndli_system::{
        aarch64_virt_map, arm_virt_map, cortex_m33_map, riscv64_virt_map, x86_64_pc_map,
    };
    let (arch, base) = match board {
        SysBoard::Aarch64Virt | SysBoard::Aarch64VirtEl2 | SysBoard::DualChipSoc => {
            (ArchId::Aarch64, aarch64_virt_map::RAM_BASE)
        }
        SysBoard::ArmVirt => (ArchId::Arm, arm_virt_map::RAM_BASE),
        SysBoard::Riscv64Virt => (ArchId::Riscv64, riscv64_virt_map::RAM_BASE),
        SysBoard::CortexM33Tz => (ArchId::Thumb, cortex_m33_map::FLASH_BASE),
        SysBoard::X86_64Pc => (ArchId::X86_64, x86_64_pc_map::RAM_BASE),
    };
    BoardDefaultLoad { arch, base }
}
