// SPDX-License-Identifier: MIT OR Apache-2.0
//! Disassembly subcommand handler (`gndli disasm`), routing `--hex` and `--stdin` directly
//! through `gndli_sleigh::Disassembler` (Capstone-style detail, P-Code, syntax, and skip-data).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io::{self, Read, Write};

use gndli_agent::gndli_sleigh::{DisasmMode, DisasmOptions, DisasmSyntax, Disassembler};
use gndli_agent::{
    DisasmLine, ProjectSession, decode_hex, encode_hex, format_hex_addr, parse_address,
};
use gndli_core::{Address, ArchId, DEFAULT_RAM_SPACE, Perms, ProgramView};
use gndli_loader::LoadOptions;

use crate::args::{DisasmArgs, resolve_sleigh_dir_for};
use crate::commands_agent::LiftCacheFlushGuard;
use crate::commands_patch::load_isa_for_spec;
use crate::dto::{DisasmBinaryOutput, DisasmHexOutput, DisasmRawInsnDto};
use crate::error::CliError;

/// Maximum bytes accepted on stdin for `gndli disasm --stdin` (`4 MiB`).
const MAX_DISASM_STDIN_BYTES: usize = 4 * 1024 * 1024;

/// Annotation key written by the Ghidra-compat `set_disassembly_comment` tool at an instruction.
const DISASM_COMMENT_KEY: &str = "comment.disasm";

/// JSON output for `gndli disasm <binary>` plus `comment.disasm` annotations keyed by line `addr`
/// (the `comments` map is omitted when empty, keeping the legacy schema byte-identical).
#[derive(serde::Serialize)]
struct DisasmBinaryCommentedOutput<'a> {
    #[serde(flatten)]
    base: DisasmBinaryOutput<'a>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    comments: BTreeMap<String, String>,
}

/// Collect `comment.disasm` annotation text for each disassembled line, keyed by `line.addr`.
fn collect_disasm_comments(view: &ProgramView, lines: &[DisasmLine]) -> BTreeMap<String, String> {
    let space = view.default_space().map_or(DEFAULT_RAM_SPACE, |s| s.id);
    let mut out = BTreeMap::new();
    for line in lines {
        let Ok(off) = parse_address(&line.addr) else {
            continue;
        };
        if let Some(ann) = view.annotation(Address::new(space, off), DISASM_COMMENT_KEY)
            && !ann.text.trim().is_empty()
        {
            out.insert(line.addr.clone(), ann.text.clone());
        }
    }
    out
}

fn write_json<W: Write, T: serde::Serialize>(out: &mut W, value: &T) -> Result<(), CliError> {
    serde_json::to_writer_pretty(&mut *out, value)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

fn read_disasm_raw_bytes(args: &DisasmArgs) -> Result<Vec<u8>, CliError> {
    if let Some(ref hex_raw) = args.hex {
        let raw = decode_hex(hex_raw)?;
        if raw.is_empty() {
            return Err(CliError::usage(
                "disasm --hex must contain at least one byte",
            ));
        }
        return Ok(raw);
    }
    let mut stdin_buf = Vec::new();
    let cap = (MAX_DISASM_STDIN_BYTES as u64).saturating_add(1);
    io::stdin().take(cap).read_to_end(&mut stdin_buf)?;
    if stdin_buf.len() > MAX_DISASM_STDIN_BYTES {
        return Err(CliError::runtime(format!(
            "disasm --stdin exceeds maximum size of {MAX_DISASM_STDIN_BYTES} bytes"
        )));
    }
    if stdin_buf.is_empty() {
        return Err(CliError::usage("disasm --stdin received zero bytes"));
    }
    if let Ok(text) = std::str::from_utf8(&stdin_buf) {
        let trimmed = text.trim();
        let all_hex_or_ws = !trimmed.is_empty()
            && trimmed
                .bytes()
                .all(|b| b.is_ascii_hexdigit() || b.is_ascii_whitespace());
        if all_hex_or_ws
            && let Ok(decoded) = decode_hex(trimmed)
            && !decoded.is_empty()
        {
            return Ok(decoded);
        }
    }
    Ok(stdin_buf)
}

fn syntax_label(syntax: DisasmSyntax) -> &'static str {
    match syntax {
        DisasmSyntax::Sleigh => "sleigh",
        DisasmSyntax::Intel => "intel",
        DisasmSyntax::Att => "att",
    }
}

pub(crate) fn cmd_disasm<W: Write>(args: &DisasmArgs, out: &mut W) -> Result<(), CliError> {
    if args.hex.is_some() || args.stdin {
        let arch_spec = args.arch_spec.as_deref().ok_or_else(|| {
            CliError::usage("disasm --hex/--stdin requires --arch <NAME|LANG_ID>")
        })?;
        let raw = read_disasm_raw_bytes(args)?;
        let base = args.addr.unwrap_or(0);
        if base.checked_add(raw.len() as u64).is_none() {
            return Err(CliError::usage(
                "disasm --addr + input byte length overflows u64",
            ));
        }
        let isa = load_isa_for_spec(
            args.arch,
            arch_spec,
            args.sleigh_dir.as_deref(),
            args.cache.as_deref(),
            args.sandbox,
        )?;
        let mut dis = Disassembler::new(isa);
        let mut eff_mode = args.mode;
        if args.arch == Some(ArchId::Thumb)
            && !eff_mode.intersects(DisasmMode::ARM | DisasmMode::THUMB)
            && dis.isa().info().context_field("TMode").is_some()
        {
            eff_mode |= DisasmMode::THUMB;
        }
        if !eff_mode.is_empty() {
            dis.set_mode(eff_mode)
                .map_err(|err| CliError::runtime(format!("invalid disasm mode: {err}")))?;
        }
        let opts = DisasmOptions {
            count: Some(args.count),
            detail: args.detail,
            include_pcode: args.pcode,
            syntax: args.syntax,
            skip_data: args.skip_data,
            mode: DisasmMode::DEFAULT,
            lowercase: false,
        };
        let mut insns = Vec::new();
        for step in dis.disasm_iter(base, &raw, opts) {
            match step {
                Ok(insn) => insns.push(insn),
                Err(err) if insns.is_empty() => {
                    return Err(CliError::runtime(format!("disassembly failed: {err}")));
                }
                Err(_trailing) => break,
            }
        }
        if args.json {
            let items: Vec<DisasmRawInsnDto> = insns
                .into_iter()
                .map(|i| DisasmRawInsnDto {
                    addr: format_hex_addr(i.address),
                    bytes: encode_hex(&i.bytes),
                    len: i.size,
                    mnemonic: i.mnemonic,
                    operands: i.op_str,
                    detail: i.detail,
                    pcode: i.pcode,
                })
                .collect();
            let arch_label = args
                .arch
                .map_or_else(|| arch_spec.to_string(), |a| a.to_string());
            return write_json(
                out,
                &DisasmHexOutput {
                    arch: arch_label,
                    addr: format_hex_addr(base),
                    hex: encode_hex(&raw),
                    syntax: syntax_label(args.syntax),
                    count: items.len(),
                    instructions: items,
                },
            );
        }
        for i in &insns {
            let addr_s = format_hex_addr(i.address);
            let bytes_s = encode_hex(&i.bytes);
            if i.op_str.is_empty() {
                writeln!(out, "{addr_s:<14} {bytes_s:<24} {}", i.mnemonic)?;
            } else {
                writeln!(
                    out,
                    "{addr_s:<14} {bytes_s:<24} {} {}",
                    i.mnemonic, i.op_str
                )?;
            }
            if let Some(ref det) = i.detail {
                let target_s = det
                    .branch_target
                    .map_or_else(|| "none".to_string(), format_hex_addr);
                writeln!(
                    out,
                    "  ; groups={:?} read={:?} write={:?} target={target_s}",
                    det.groups, det.regs_read, det.regs_write
                )?;
            }
            if let Some(ref ops) = i.pcode {
                for op in ops {
                    writeln!(out, "  ; pcode: {op:?}")?;
                }
            }
        }
        out.flush()?;
        return Ok(());
    }

    let session = ProjectSession::with_paths(
        resolve_sleigh_dir_for(args.sleigh_dir.as_deref(), args.sandbox),
        args.cache.clone(),
    );
    session.set_sandbox_mode(args.sandbox)?;
    let opts = LoadOptions {
        arch: args.arch,
        ..LoadOptions::default()
    };
    let (report, _isa_loaded, _note) = session.load_binary_file(&args.binary, &opts, true)?;
    let _lift_cache =
        LiftCacheFlushGuard::attach(&session, args.lift_cache_dir.as_deref(), args.sandbox)?;

    let lines = match args.func.as_deref() {
        Some(sel) => match session.disasm(Some(sel), None, args.count) {
            Ok(lines) => lines,
            Err(first_err) => {
                if parse_address(sel).is_ok() {
                    session.disasm(None, Some(sel), args.count)?
                } else {
                    return Err(CliError::Agent(first_err));
                }
            }
        },
        None => {
            let start = if let Some(entry) = report.entry_points.first() {
                format_hex_addr(entry.offset)
            } else {
                let view = session.view()?;
                let mut entries: Vec<Address> = view
                    .functions()
                    .filter(|f| {
                        view.segment_at(f.entry)
                            .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
                    })
                    .map(|f| f.entry)
                    .collect();
                entries.sort();
                let first = entries.first().ok_or_else(|| {
                    CliError::runtime("no entry point or executable function found; pass --func")
                })?;
                format_hex_addr(first.offset)
            };
            session.disasm(None, Some(&start), args.count)?
        }
    };

    let comments = collect_disasm_comments(&session.view()?, &lines);
    if args.json {
        write_json(
            out,
            &DisasmBinaryCommentedOutput {
                base: DisasmBinaryOutput {
                    binary: args.binary.display().to_string(),
                    count: lines.len(),
                    instructions: &lines,
                },
                comments,
            },
        )
    } else {
        write_disasm_lines(&lines, &comments, out)
    }
}

/// Write `gndli disasm <binary>` text lines, rendering `comment.disasm` annotations Ghidra-style
/// as end-of-line comments (`; text`); extra comment lines continue on aligned `;` lines.
fn write_disasm_lines<W: Write>(
    lines: &[DisasmLine],
    comments: &BTreeMap<String, String>,
    out: &mut W,
) -> Result<(), CliError> {
    for line in lines {
        let insn = if line.operands.is_empty() {
            format!("{:<14} {:<24} {}", line.addr, line.bytes, line.mnemonic)
        } else {
            format!(
                "{:<14} {:<24} {} {}",
                line.addr, line.bytes, line.mnemonic, line.operands
            )
        };
        let mut comment_lines = comments
            .get(&line.addr)
            .map(|t| t.lines())
            .into_iter()
            .flatten();
        match comment_lines.next() {
            Some(first) => writeln!(out, "{insn}  ; {first}")?,
            None => writeln!(out, "{insn}")?,
        }
        for more in comment_lines {
            writeln!(out, "{:<width$}  ; {more}", "", width = insn.len())?;
        }
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use gndli_core::{Annotation, Confidence, Endianness, ProgramDb, Provenance, ProvenanceKind};

    use super::*;

    const INSN_ADDR: u64 = 0x1004;

    fn line(addr: u64, mnemonic: &str, operands: &str) -> DisasmLine {
        DisasmLine {
            addr: format_hex_addr(addr),
            len: 1,
            bytes: "90".to_string(),
            mnemonic: mnemonic.to_string(),
            operands: operands.to_string(),
        }
    }

    fn view_with_comment(space: gndli_core::AddressSpaceId, text: &str) -> ProgramView {
        let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
        let mut tx = db.begin();
        tx.put_annotation(Annotation {
            addr: Address::new(space, INSN_ADDR),
            key: DISASM_COMMENT_KEY.to_string(),
            text: text.to_string(),
            provenance: Provenance {
                kind: ProvenanceKind::Agent,
                confidence: Confidence(10_000),
                revision: 0,
                source_note: "test".to_string(),
            },
        })
        .expect("annotation");
        let _rev = tx.commit().expect("commit");
        db.view()
    }

    #[test]
    fn disasm_renders_comment_disasm_annotations_as_eol_comments() {
        let lines = vec![
            line(INSN_ADDR - 1, "nop", ""),
            line(INSN_ADDR, "mov", "eax, 1"),
        ];
        let view = view_with_comment(DEFAULT_RAM_SPACE, "set return\nsecond line");
        let comments = collect_disasm_comments(&view, &lines);
        assert_eq!(comments.len(), 1);
        let mut buf = Vec::new();
        write_disasm_lines(&lines, &comments, &mut buf).expect("write");
        let text = String::from_utf8(buf).expect("utf8");
        let rows: Vec<&str> = text.lines().collect();
        assert_eq!(rows.len(), 3, "{text}");
        assert!(!rows[0].contains(';'), "{text}");
        assert!(rows[1].ends_with("mov eax, 1  ; set return"), "{text}");
        assert!(rows[2].trim_start().starts_with("; second line"), "{text}");

        let mut json = Vec::new();
        write_json(
            &mut json,
            &DisasmBinaryCommentedOutput {
                base: DisasmBinaryOutput {
                    binary: "b".to_string(),
                    count: lines.len(),
                    instructions: &lines,
                },
                comments,
            },
        )
        .expect("json");
        let json = String::from_utf8(json).expect("utf8");
        assert!(json.contains("\"comments\""), "{json}");
        assert!(json.contains("set return"), "{json}");
    }

    #[test]
    fn disasm_without_comments_keeps_legacy_output() {
        let lines = vec![line(INSN_ADDR, "ret", "")];
        let view = view_with_comment(DEFAULT_RAM_SPACE, "  ");
        let comments = collect_disasm_comments(&view, &lines);
        assert!(comments.is_empty());
        let mut buf = Vec::new();
        write_disasm_lines(&lines, &comments, &mut buf).expect("write");
        let text = String::from_utf8(buf).expect("utf8");
        assert!(!text.contains(';'), "{text}");
        let mut json = Vec::new();
        write_json(
            &mut json,
            &DisasmBinaryCommentedOutput {
                base: DisasmBinaryOutput {
                    binary: "b".to_string(),
                    count: lines.len(),
                    instructions: &lines,
                },
                comments,
            },
        )
        .expect("json");
        assert!(!String::from_utf8(json).expect("utf8").contains("comments"));
    }
}
