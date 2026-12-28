// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure-Rust macOS Seatbelt (SBPL) profile generator for the `sandbox-exec` launcher.
//!
//! The generator is a pure function compiled and unit-tested on every host; only the launcher in
//! `macos_sys.rs` is macOS-specific. Generated profiles are deny-by-default: network is denied,
//! file reads are limited to explicit `--ro` paths (plus a minimal set of system dynamic-library
//! locations), file writes are limited to explicit `--rw` paths, and process execution is limited
//! to the target program and `--ro` trees (mirroring Linux Landlock `--ro` execute rights).
//!
//! Every path is emitted as an SBPL string literal with `\` and `"` escaped; paths that are
//! relative, non-UTF-8, or contain control characters are rejected rather than escaped, so no
//! caller-controlled byte can terminate the literal or inject an S-expression.

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::Path;

use crate::error::SandboxError;
use crate::policy::{SandboxPolicy, validate_path};

/// Absolute path of the system `sandbox-exec` binary.
pub const SANDBOX_EXEC_PATH: &str = "/usr/bin/sandbox-exec";

/// `sandbox-exec` flag introducing an inline profile string.
pub const SANDBOX_EXEC_PROFILE_FLAG: &str = "-p";

/// Option terminator passed before the target program.
pub const SANDBOX_EXEC_END_OF_OPTIONS: &str = "--";

/// System directory trees readable by every profile (dyld shared cache, system dylibs and
/// frameworks; read-only system volume on macOS 11+).
pub const SYSTEM_READ_SUBPATHS: &[&str] = &[
    "/usr/lib",
    "/System/Library/Frameworks",
    "/System/Library/PrivateFrameworks",
    "/System/Library/dyld",
    "/System/Cryptexes/OS",
    "/System/Volumes/Preboot/Cryptexes/OS",
    "/private/var/db/dyld",
];

/// Individual system files readable by every profile.
pub const SYSTEM_READ_LITERALS: &[&str] = &["/dev/null", "/dev/urandom", "/dev/random"];

/// Directory whose metadata (not content) dyld and libSystem stat during process start.
pub const ROOT_METADATA_LITERAL: &str = "/";

/// Number of fixed `sandbox-exec` arguments preceding the target's own arguments.
const SANDBOX_EXEC_FIXED_ARGS: usize = 4;

/// Escape `raw` as the body of an SBPL (TinyScheme) string literal.
///
/// Backslash and double quote are escaped; control characters (C0, `DEL`, C1) are rejected.
pub fn escape_sbpl_string(raw: &str) -> Result<String, SandboxError> {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            c if c.is_control() => {
                return Err(SandboxError::Usage(format!(
                    "Seatbelt profile path contains control character U+{:04X}",
                    u32::from(c)
                )));
            }
            c => out.push(c),
        }
    }
    Ok(out)
}

/// Render `path` as a quoted, escaped SBPL string literal (`"..."`).
///
/// The path must be absolute, valid UTF-8, and free of control characters; trailing `/`
/// separators (other than the root itself) are trimmed so `subpath` matches consistently.
pub fn sbpl_path_literal(path: &Path) -> Result<String, SandboxError> {
    validate_path(path)?;
    let Some(text) = path.to_str() else {
        return Err(SandboxError::Usage(format!(
            "Seatbelt profile path `{}` is not valid UTF-8",
            path.display()
        )));
    };
    if !text.starts_with('/') {
        return Err(SandboxError::Usage(format!(
            "Seatbelt profile path `{text}` must be absolute"
        )));
    }
    let trimmed = text.trim_end_matches('/');
    let normalized = if trimmed.is_empty() { "/" } else { trimmed };
    Ok(format!("\"{}\"", escape_sbpl_string(normalized)?))
}

/// Generate a deny-by-default SBPL profile for `policy` launching `program`.
///
/// `program` and every policy path must already be absolute and canonical (the launcher resolves
/// symlinks such as `/tmp -> /private/tmp`, because Seatbelt matches real paths).
pub fn generate_sbpl(policy: &SandboxPolicy, program: &Path) -> Result<String, SandboxError> {
    policy.validate()?;
    let program_lit = sbpl_path_literal(program)?;
    let mut out = String::new();
    out.push_str("(version 1)\n(deny default)\n");
    out.push_str("(allow process-fork)\n(allow signal (target self))\n(allow sysctl-read)\n");
    let root_lit = sbpl_path_literal(Path::new(ROOT_METADATA_LITERAL))?;
    push_rule(&mut out, "file-read-metadata", "literal", &root_lit);
    for sys in SYSTEM_READ_SUBPATHS {
        let lit = sbpl_path_literal(Path::new(sys))?;
        push_rule(&mut out, "file-read*", "subpath", &lit);
    }
    for sys in SYSTEM_READ_LITERALS {
        let lit = sbpl_path_literal(Path::new(sys))?;
        push_rule(&mut out, "file-read*", "literal", &lit);
    }
    push_rule(&mut out, "file-read* process-exec", "literal", &program_lit);
    for ro in &policy.ro_paths {
        let lit = sbpl_path_literal(ro)?;
        push_rule(&mut out, "file-read* process-exec", "subpath", &lit);
    }
    for rw in &policy.rw_paths {
        let lit = sbpl_path_literal(rw)?;
        push_rule(&mut out, "file-read* file-write*", "subpath", &lit);
    }
    // Explicit network denial last (later SBPL rules take precedence).
    out.push_str("(deny network*)\n");
    Ok(out)
}

fn push_rule(out: &mut String, operations: &str, filter: &str, literal: &str) {
    // `fmt::Write` for `String` is infallible.
    let _infallible = writeln!(out, "(allow {operations} ({filter} {literal}))");
}

/// Build the `sandbox-exec` argument vector (excluding `argv[0]`).
#[must_use]
pub fn sandbox_exec_args(profile: &str, program: &Path, args: &[OsString]) -> Vec<OsString> {
    let mut argv = Vec::with_capacity(args.len() + SANDBOX_EXEC_FIXED_ARGS);
    argv.push(OsString::from(SANDBOX_EXEC_PROFILE_FLAG));
    argv.push(OsString::from(profile));
    argv.push(OsString::from(SANDBOX_EXEC_END_OF_OPTIONS));
    argv.push(program.as_os_str().to_os_string());
    argv.extend(args.iter().cloned());
    argv
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn escaping_neutralizes_quotes_and_backslashes() {
        assert_eq!(escape_sbpl_string("plain").unwrap(), "plain");
        assert_eq!(escape_sbpl_string("a\"b").unwrap(), "a\\\"b");
        assert_eq!(escape_sbpl_string("a\\b").unwrap(), "a\\\\b");
        assert_eq!(
            escape_sbpl_string("x\\\")(allow default)(\"").unwrap(),
            "x\\\\\\\")(allow default)(\\\""
        );
        for bad in [
            "a\nb", "a\rb", "a\u{0}b", "a\u{1b}b", "a\u{7f}b", "a\u{85}b", "tab\t",
        ] {
            assert!(escape_sbpl_string(bad).is_err(), "{bad:?}");
        }
        assert_eq!(escape_sbpl_string("ünïcødé").unwrap(), "ünïcødé");
    }

    #[test]
    fn path_literals_require_absolute_utf8_and_trim_slashes() {
        assert_eq!(
            sbpl_path_literal(Path::new("/tmp/x/")).unwrap(),
            "\"/tmp/x\""
        );
        assert_eq!(sbpl_path_literal(Path::new("///")).unwrap(), "\"/\"");
        assert!(sbpl_path_literal(Path::new("rel/path")).is_err());
        assert!(sbpl_path_literal(Path::new("")).is_err());
    }

    #[test]
    fn profile_is_deny_default_and_scopes_reads_writes_exec() {
        let policy = SandboxPolicy {
            ro_paths: vec![PathBuf::from("/opt/ro")],
            rw_paths: vec![PathBuf::from("/private/tmp/out\")) (allow default")],
            ..SandboxPolicy::default()
        };
        let profile = generate_sbpl(&policy, Path::new("/opt/ro/bin/tool")).unwrap();
        let lines: Vec<&str> = profile.lines().collect();
        assert_eq!(lines[0], "(version 1)");
        assert_eq!(lines[1], "(deny default)");
        assert_eq!(*lines.last().unwrap(), "(deny network*)");
        assert!(profile.contains("(allow file-read* process-exec (subpath \"/opt/ro\"))"));
        assert!(profile.contains("(allow file-read* process-exec (literal \"/opt/ro/bin/tool\"))"));
        assert!(profile.contains(
            "(allow file-read* file-write* (subpath \"/private/tmp/out\\\")) (allow default\"))"
        ));
        assert!(profile.contains("(allow file-read* (subpath \"/usr/lib\"))"));
        // The injection attempt never yields an unquoted top-level `(allow default)` form.
        assert!(!lines.contains(&"(allow default)"));
        assert_eq!(profile.matches("file-write*").count(), 1);
        assert!(!profile.contains("network-outbound"));
        let bad = SandboxPolicy {
            ro_paths: vec![PathBuf::from("/a\nb")],
            ..SandboxPolicy::default()
        };
        assert!(generate_sbpl(&bad, Path::new("/bin/ls")).is_err());
        assert!(generate_sbpl(&SandboxPolicy::default(), Path::new("ls")).is_err());
    }

    #[test]
    fn sandbox_exec_args_terminate_options_before_program() {
        let argv = sandbox_exec_args(
            "(version 1)",
            Path::new("/bin/-x"),
            &[OsString::from("--flag")],
        );
        let expected: Vec<OsString> = ["-p", "(version 1)", "--", "/bin/-x", "--flag"]
            .iter()
            .map(OsString::from)
            .collect();
        assert_eq!(argv, expected);
    }
}
