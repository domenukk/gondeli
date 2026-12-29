// SPDX-License-Identifier: MIT OR Apache-2.0
//! BusyBox-style `argv[0]` multi-call dispatch for standalone `gndli-*` command links.

#![forbid(unsafe_code)]

use std::ffi::OsStr;
use std::path::Path;

/// Static definition of a single BusyBox-style `argv[0]` multi-call applet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MulticallApplet {
    /// Executable/symlink basename (without `.exe` suffix on Windows).
    pub name: &'static str,
    /// Canonical `gndli` subcommand prefix tokens prepended before user arguments.
    pub subcommand: &'static [&'static str],
    /// Concise one-line description shown in `spec install-bins` and CLI docs.
    pub description: &'static str,
}

/// Canonical ordered registry of all supported `gndli-*` multi-call applets.
///
/// Note: `gndli-mcp` maps to `["serve", "mcp"]` so the compact `v2` (16-tool) MCP profile is the
/// default (pass `--profile full` or `--profile ghidra-compat` to switch profiles).
pub const MULTICALL_APPLETS: &[MulticallApplet] = &[
    MulticallApplet {
        name: "gndli-objdump",
        subcommand: &["objdump"],
        description: "Drop-in GNU objdump-compatible disassembler and binary inspector",
    },
    MulticallApplet {
        name: "gndli-disasm",
        subcommand: &["disasm"],
        description: "Standalone Capstone-style SLEIGH disassembler",
    },
    MulticallApplet {
        name: "gndli-asm",
        subcommand: &["asm"],
        description: "Standalone Keystone-style two-tier assembler",
    },
    MulticallApplet {
        name: "gndli-decomp",
        subcommand: &["decompile"],
        description: "Direct C11/Rust decompiler",
    },
    MulticallApplet {
        name: "gndli-decompile",
        subcommand: &["decompile"],
        description: "Direct C11/Rust decompiler (alias for gndli-decomp)",
    },
    MulticallApplet {
        name: "gndli-emu",
        subcommand: &["emu"],
        description: "Standalone user-mode P-Code/JIT emulator",
    },
    MulticallApplet {
        name: "gndli-run",
        subcommand: &["run"],
        description: "Run static or dynamic Linux ELFs via qemu-user emulation",
    },
    MulticallApplet {
        name: "gndli-system",
        subcommand: &["sys"],
        description: "Standalone full-system board emulator",
    },
    MulticallApplet {
        name: "gndli-world",
        subcommand: &["world"],
        description: "Multi-machine deterministic world runner and server",
    },
    MulticallApplet {
        name: "gndli-mcp",
        subcommand: &["serve", "mcp"],
        description: "MCP JSON-RPC server (defaults to compact v2 profile)",
    },
    MulticallApplet {
        name: "gndli-diff",
        subcommand: &["diff"],
        description: "Standalone BinDiff/BSim binary differ",
    },
    MulticallApplet {
        name: "gndli-query",
        subcommand: &["query"],
        description: "Standalone GNDQL, CWE, SARIF, and symbex query engine",
    },
    MulticallApplet {
        name: "gndli-fuzz",
        subcommand: &["fuzz"],
        description: "Standalone coverage-guided binary fuzzer",
    },
    MulticallApplet {
        name: "gndli-patch",
        subcommand: &["patch"],
        description: "Standalone binary patcher, code-cave finder, and BPS/IPS tool",
    },
    MulticallApplet {
        name: "gndli-info",
        subcommand: &["info"],
        description: "Standalone readelf/file-style binary inspector and pattern scanner",
    },
];

/// Outcome of resolving `argv[0]` before entering `run_inner`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MulticallDispatch {
    /// Print `<applet> (gndli <ver>)` and exit `0`.
    PrintVersion(&'static str),
    /// Execute canonical `gndli` argv (without `argv[0]`).
    Invoke(Vec<String>),
}

/// Extract normalized lowercase basename from `argv0` (stripping directory and trailing `.exe`).
fn normalize_argv0(argv0: &str) -> Option<String> {
    let fname = Path::new(argv0).file_name().and_then(OsStr::to_str)?;
    if fname.is_empty() {
        return None;
    }
    let lower = fname.to_ascii_lowercase();
    Some(lower.strip_suffix(".exe").unwrap_or(&lower).to_string())
}

/// Look up a multi-call applet matching `argv0` (e.g. `"/usr/local/bin/gndli-objdump"`).
#[must_use]
pub fn lookup_applet(argv0: &str) -> Option<&'static MulticallApplet> {
    let norm = normalize_argv0(argv0)?;
    MULTICALL_APPLETS.iter().find(|a| a.name == norm)
}

/// Rewrite `argv0` + `rest` into canonical `gndli` arguments prior to `run_inner`.
///
/// Prepending the subcommand before `run_inner` guarantees that `--secure-os` re-exec passes the
/// canonical subcommand (`["objdump", "--secure", ...]`) into the sandboxed `/sandbox/gndli` child.
#[must_use]
pub fn resolve_multicall_argv(argv0: &str, rest: Vec<String>) -> MulticallDispatch {
    let Some(applet) = lookup_applet(argv0) else {
        return MulticallDispatch::Invoke(rest);
    };
    if rest.len() == 1 {
        let only = rest[0].as_str();
        if only == "--version" || only == "-V" || (applet.name == "gndli-objdump" && only == "-v") {
            return MulticallDispatch::PrintVersion(applet.name);
        }
    }
    let mut out = Vec::with_capacity(applet.subcommand.len() + rest.len());
    for &tok in applet.subcommand {
        out.push(tok.to_string());
    }
    out.extend(rest);
    MulticallDispatch::Invoke(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_all_known_applets_and_windows_exe_suffix() {
        for applet in MULTICALL_APPLETS {
            let path = format!("/opt/bin/{}", applet.name);
            assert_eq!(lookup_applet(&path), Some(applet));
            let win = format!("{}.EXE", applet.name);
            assert_eq!(lookup_applet(&win), Some(applet));
        }
        assert_eq!(lookup_applet("gndli"), None);
        assert_eq!(lookup_applet("/usr/bin/gndli.exe"), None);
        assert_eq!(lookup_applet(""), None);
    }

    #[test]
    fn rewrites_objdump_mcp_and_version_flags() {
        assert_eq!(
            resolve_multicall_argv("gndli-objdump", vec!["-dC".into(), "a.elf".into()]),
            MulticallDispatch::Invoke(vec!["objdump".into(), "-dC".into(), "a.elf".into()])
        );
        assert_eq!(
            resolve_multicall_argv("gndli-objdump", vec!["-h".into(), "a.elf".into()]),
            MulticallDispatch::Invoke(vec!["objdump".into(), "-h".into(), "a.elf".into()])
        );
        assert_eq!(
            resolve_multicall_argv("/bin/gndli-mcp", vec!["--secure".into()]),
            MulticallDispatch::Invoke(vec!["serve".into(), "mcp".into(), "--secure".into()])
        );
        assert_eq!(
            resolve_multicall_argv("gndli-objdump", vec!["-v".into()]),
            MulticallDispatch::PrintVersion("gndli-objdump")
        );
        assert_eq!(
            resolve_multicall_argv("gndli-asm", vec!["--version".into()]),
            MulticallDispatch::PrintVersion("gndli-asm")
        );
        assert_eq!(
            resolve_multicall_argv("gndli", vec!["info".into(), "a.elf".into()]),
            MulticallDispatch::Invoke(vec!["info".into(), "a.elf".into()])
        );
    }
}
