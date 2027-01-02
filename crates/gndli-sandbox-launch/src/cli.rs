// SPDX-License-Identifier: MIT OR Apache-2.0
//! Command-line parser and execution driver for the `gndli-sandbox-launch` binary.

#![forbid(unsafe_code)]

use std::ffi::{OsStr, OsString};
use std::io::{self, Write};
use std::path::PathBuf;

use crate::error::{EXIT_OK, EXIT_RUNTIME, SandboxError};
use crate::policy::{EnvEntry, SandboxPolicy, validate_path};
use crate::{CRATE_NAME, crate_version, probe};

/// Parsed CLI invocation for `gndli-sandbox-launch`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliAction {
    /// Print usage text and exit `0`.
    Help,
    /// Print version string and exit `0`.
    Version,
    /// Print a JSON capability probe report and exit `0` if ready, `1` otherwise.
    Probe,
    /// Apply `policy` and `execve` `program` with `args` in a sanitized environment.
    Launch(LaunchSpec),
}

/// Validated launch configuration produced by [`parse_args`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaunchSpec {
    /// Confinement policy to enforce before `execve`.
    pub policy: SandboxPolicy,
    /// Optional working directory entered before `execve` (validated non-symlink).
    pub chdir: Option<PathBuf>,
    /// Explicit environment entries added on top of the minimal sanitized environment.
    pub env: Vec<EnvEntry>,
    /// Target executable path.
    pub program: PathBuf,
    /// Arguments passed to `program` (excluding `argv[0]`).
    pub args: Vec<OsString>,
}

/// Return the canonical CLI usage text.
#[must_use]
pub const fn usage() -> &'static str {
    concat!(
        "Usage:\n",
        "  gndli-sandbox-launch [--ro <path>]... [--rw <path>]... [--no-net] [--no-rwx]\n",
        "                       [--require-landlock] [--max-as-mb <MB>] [--max-cpu-secs <S>]\n",
        "                       [--max-nofile <N>] [--chdir <dir>] [--setenv <KEY=VAL>]...\n",
        "                       -- <program> [args...]\n",
        "  gndli-sandbox-launch --probe\n",
        "\n",
        "Options:\n",
        "  --ro <path>          Allow read/execute access beneath <path> (repeatable; no symlinks)\n",
        "  --rw <path>          Allow read/write (no-exec) access beneath <path> (repeatable; no symlinks)\n",
        "  --no-net             Deny socket/network syscalls and Landlock ABI v4+ TCP bind/connect\n",
        "  --no-rwx             Deny mmap/mprotect/pkey_mprotect (W|X) and shmat (SHM_EXEC)\n",
        "  --require-landlock   Require Landlock enforcement (default: enabled, fail closed)\n",
        "  --max-as-mb <MB>     Cap process virtual memory / job memory limit in MiB\n",
        "  --max-cpu-secs <S>   Cap process CPU time in seconds (RLIMIT_CPU / Job time limit)\n",
        "  --max-nofile <N>     Cap open file descriptors (RLIMIT_NOFILE)\n",
        "  --chdir <dir>        Change working directory to <dir> before exec (no symlinks)\n",
        "  --setenv <KEY=VAL>   Set an explicit env var (rejects linker, glibc-unsecure, and shell-startup vars)\n",
        "  --probe              Print JSON kernel capability report (exit 0 if ready, 1 otherwise)\n",
        "  -h, --help           Print this help text and exit 0\n",
        "  -V, --version        Print version and exit 0\n",
    )
}

/// Parse `gndli-sandbox-launch` arguments (excluding `argv[0]`).
pub fn parse_args<I, S>(args: I) -> Result<CliAction, SandboxError>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let items: Vec<OsString> = args.into_iter().map(Into::into).collect();
    let mut policy = SandboxPolicy::default();
    let mut chdir: Option<PathBuf> = None;
    let mut env: Vec<EnvEntry> = Vec::new();
    let mut want_probe = false;
    let mut saw_policy_flag = false;
    let mut idx = 0usize;

    while idx < items.len() {
        let raw = &items[idx];
        if raw == "--" {
            let rest = &items[idx + 1..];
            if want_probe {
                return Err(SandboxError::Usage(
                    "--probe cannot be combined with a target command".to_string(),
                ));
            }
            let Some(prog_os) = rest.first() else {
                return Err(SandboxError::Usage(
                    "missing <program> after `--`".to_string(),
                ));
            };
            let program = PathBuf::from(prog_os);
            validate_path(&program)?;
            policy.validate()?;
            if let Some(ref dir) = chdir {
                validate_path(dir)?;
            }
            return Ok(CliAction::Launch(LaunchSpec {
                policy,
                chdir,
                env,
                program,
                args: rest[1..].to_vec(),
            }));
        }

        let Some(flag_str) = raw.to_str() else {
            return Err(SandboxError::Usage(
                "non-UTF-8 option before `--` (pass program and args after `--`)".to_string(),
            ));
        };
        if flag_str == "-h" || flag_str == "--help" {
            return Ok(CliAction::Help);
        }
        if flag_str == "-V" || flag_str == "--version" {
            return Ok(CliAction::Version);
        }
        if flag_str == "--probe" {
            want_probe = true;
            idx += 1;
            continue;
        }
        if flag_str == "--no-net" {
            policy.no_net = true;
            saw_policy_flag = true;
            idx += 1;
            continue;
        }
        if flag_str == "--no-rwx" {
            policy.no_rwx = true;
            saw_policy_flag = true;
            idx += 1;
            continue;
        }
        if flag_str == "--require-landlock" {
            policy.require_landlock = true;
            saw_policy_flag = true;
            idx += 1;
            continue;
        }
        if let Some(val) = take_option_value(flag_str, "--ro", &items, &mut idx)? {
            let path = PathBuf::from(val);
            validate_path(&path)?;
            policy.ro_paths.push(path);
            saw_policy_flag = true;
            continue;
        }
        if let Some(val) = take_option_value(flag_str, "--rw", &items, &mut idx)? {
            let path = PathBuf::from(val);
            validate_path(&path)?;
            policy.rw_paths.push(path);
            saw_policy_flag = true;
            continue;
        }
        if let Some(val) = take_option_value(flag_str, "--max-as-mb", &items, &mut idx)? {
            let mb = parse_positive_u64(&val, "--max-as-mb")?;
            let bytes = mb.checked_mul(1024 * 1024).ok_or_else(|| {
                SandboxError::Usage("--max-as-mb overflows byte limit".to_string())
            })?;
            policy.max_as_bytes = Some(bytes);
            saw_policy_flag = true;
            continue;
        }
        if let Some(val) = take_option_value(flag_str, "--max-cpu-secs", &items, &mut idx)? {
            policy.max_cpu_secs = Some(parse_positive_u64(&val, "--max-cpu-secs")?);
            saw_policy_flag = true;
            continue;
        }
        if let Some(val) = take_option_value(flag_str, "--max-nofile", &items, &mut idx)? {
            policy.max_nofile = Some(parse_positive_u64(&val, "--max-nofile")?);
            saw_policy_flag = true;
            continue;
        }
        if let Some(val) = take_option_value(flag_str, "--chdir", &items, &mut idx)? {
            let path = PathBuf::from(val);
            validate_path(&path)?;
            chdir = Some(path);
            saw_policy_flag = true;
            continue;
        }
        if let Some(val) = take_option_value(flag_str, "--setenv", &items, &mut idx)? {
            env.push(parse_env_entry(&val)?);
            saw_policy_flag = true;
            continue;
        }
        return Err(SandboxError::Usage(format!(
            "unknown option `{flag_str}` (separate target command with `--`)"
        )));
    }

    if want_probe {
        if saw_policy_flag {
            return Err(SandboxError::Usage(
                "--probe cannot be combined with launch policy flags".to_string(),
            ));
        }
        return Ok(CliAction::Probe);
    }
    Err(SandboxError::Usage(
        "missing `-- <program> [args...]` (or pass `--probe` / `--help`)".to_string(),
    ))
}

fn take_option_value(
    flag_str: &str,
    name: &str,
    items: &[OsString],
    idx: &mut usize,
) -> Result<Option<OsString>, SandboxError> {
    if flag_str == name {
        let Some(next) = items.get(*idx + 1) else {
            return Err(SandboxError::Usage(format!(
                "option `{name}` requires a value"
            )));
        };
        *idx += 2;
        return Ok(Some(next.clone()));
    }
    if let Some(rest) = flag_str
        .strip_prefix(name)
        .and_then(|s| s.strip_prefix('='))
    {
        *idx += 1;
        return Ok(Some(OsString::from(rest)));
    }
    Ok(None)
}

fn parse_positive_u64(raw: &OsStr, flag: &str) -> Result<u64, SandboxError> {
    let Some(s) = raw.to_str() else {
        return Err(SandboxError::Usage(format!(
            "{flag} value must be valid UTF-8"
        )));
    };
    let parsed = s
        .trim()
        .parse::<u64>()
        .map_err(|_err| SandboxError::Usage(format!("invalid integer `{s}` for {flag}")))?;
    if parsed == 0 {
        return Err(SandboxError::Usage(format!("{flag} must be > 0")));
    }
    Ok(parsed)
}

fn parse_env_entry(raw: &OsStr) -> Result<EnvEntry, SandboxError> {
    let entry = split_env_os(raw)?;
    validate_env_entry(&entry)?;
    Ok(entry)
}

fn validate_env_entry(entry: &EnvEntry) -> Result<(), SandboxError> {
    if entry.key.as_encoded_bytes().contains(&0) || entry.value.as_encoded_bytes().contains(&0) {
        return Err(SandboxError::Usage(
            "--setenv entry must not contain NUL bytes".to_string(),
        ));
    }
    let Some(key_str) = entry.key.to_str() else {
        return Err(SandboxError::Usage(
            "--setenv key must be valid UTF-8".to_string(),
        ));
    };
    if key_str.is_empty() || key_str.contains('=') {
        return Err(SandboxError::Usage(
            "--setenv key must be non-empty and must not contain `=`".to_string(),
        ));
    }
    if is_forbidden_env_key(key_str) {
        return Err(SandboxError::Usage(format!(
            "--setenv rejects restricted environment variable `{key_str}`"
        )));
    }
    Ok(())
}

const FORBIDDEN_ENV_PREFIXES: &[&str] = &["LD_", "DYLD_", "BASH_FUNC_"];

const FORBIDDEN_ENV_KEYS: &[&str] = &[
    "GLIBC_TUNABLES",
    "IFS",
    "GCONV_PATH",
    "LOCPATH",
    "NLSPATH",
    "HOSTALIASES",
    "RES_OPTIONS",
    "BASH_ENV",
    "ENV",
    "LOCALDOMAIN",
    "RESOLV_HOST_CONF",
    "GETCONF_DIR",
    "TZDIR",
    "MALLOC_TRACE",
    "MALLOC_CHECK_",
    "NIS_PATH",
    "CDPATH",
    "SHELLOPTS",
    "BASHOPTS",
];

fn is_forbidden_env_key(key: &str) -> bool {
    FORBIDDEN_ENV_PREFIXES
        .iter()
        .any(|prefix| key.starts_with(prefix))
        || FORBIDDEN_ENV_KEYS.contains(&key)
}

fn split_env_os(raw: &OsStr) -> Result<EnvEntry, SandboxError> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let bytes = raw.as_bytes();
        let Some(eq_pos) = bytes.iter().position(|&b| b == b'=') else {
            return Err(SandboxError::Usage(
                "--setenv requires KEY=VALUE syntax".to_string(),
            ));
        };
        Ok(EnvEntry {
            key: OsStr::from_bytes(&bytes[..eq_pos]).to_os_string(),
            value: OsStr::from_bytes(&bytes[eq_pos + 1..]).to_os_string(),
        })
    }
    #[cfg(not(unix))]
    {
        let Some(text) = raw.to_str() else {
            return Err(SandboxError::Usage(
                "--setenv entry must be valid UTF-8 on this platform".to_string(),
            ));
        };
        let Some((k, v)) = text.split_once('=') else {
            return Err(SandboxError::Usage(
                "--setenv requires KEY=VALUE syntax".to_string(),
            ));
        };
        Ok(EnvEntry {
            key: OsString::from(k),
            value: OsString::from(v),
        })
    }
}

/// Run the CLI using process stdout and stderr, returning the exit code.
///
/// On a successful `Launch`, this function replaces the current process via `execve` and never
/// returns.
#[must_use]
pub fn run<I, S>(args: I) -> i32
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut out = stdout.lock();
    let mut err = stderr.lock();
    run_with_io(args, &mut out, &mut err)
}

/// Run the CLI against explicit `out` and `err` writers, returning the exit code.
#[must_use]
pub fn run_with_io<I, S, W, E>(args: I, out: &mut W, err: &mut E) -> i32
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
    W: Write,
    E: Write,
{
    let action = match parse_args(args) {
        Ok(act) => act,
        Err(sbx_err) => {
            write_error(err, &sbx_err);
            return sbx_err.exit_code();
        }
    };
    let result = match action {
        CliAction::Help => write_line(out, usage().as_bytes()).map(|()| EXIT_OK),
        CliAction::Version => {
            let line = format!("{CRATE_NAME} {}\n", crate_version());
            write_line(out, line.as_bytes()).map(|()| EXIT_OK)
        }
        CliAction::Probe => {
            let report = probe();
            let line = format!("{}\n", report.to_json());
            let code = if report.ready { EXIT_OK } else { EXIT_RUNTIME };
            write_line(out, line.as_bytes()).map(|()| code)
        }
        CliAction::Launch(spec) => {
            let _flush_out = out.flush();
            let _flush_err = err.flush();
            Err(exec_sandboxed(&spec))
        }
    };
    match result {
        Ok(code) => code,
        Err(sbx_err) => {
            write_error(err, &sbx_err);
            sbx_err.exit_code()
        }
    }
}

fn write_line<W: Write>(out: &mut W, bytes: &[u8]) -> Result<(), SandboxError> {
    out.write_all(bytes)?;
    out.flush()?;
    Ok(())
}

fn write_error<E: Write>(err: &mut E, sbx_err: &SandboxError) {
    let msg = format!("{CRATE_NAME}: error: {sbx_err}\n");
    let _written = err.write_all(msg.as_bytes());
    let _flushed = err.flush();
}

/// Apply `spec.policy` and replace the current process image with `spec.program`.
///
/// Backends: Linux (Landlock + seccomp-BPF, then `execve`), macOS (`sandbox-exec` with a
/// generated Seatbelt profile), Windows (AppContainer + Job Object; exits with the child's exit
/// code), and OpenBSD (`unveil` + `pledge` execpromises, then `execve`). Only returns when
/// validation, confinement setup, directory change, or process creation fails.
pub fn exec_sandboxed(spec: &LaunchSpec) -> SandboxError {
    if let Err(err) = validate_launch_spec(spec) {
        return err;
    }
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "arm",
            target_arch = "x86"
        )
    ))]
    {
        exec_linux(spec)
    }
    #[cfg(target_os = "macos")]
    {
        crate::macos_sys::exec_seatbelt(spec)
    }
    #[cfg(target_os = "windows")]
    {
        crate::windows_sys::exec_windows(spec)
    }
    #[cfg(target_os = "openbsd")]
    {
        crate::bsd_sys::exec_openbsd(spec)
    }
    #[cfg(not(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "riscv64",
                target_arch = "arm",
                target_arch = "x86"
            )
        ),
        target_os = "macos",
        target_os = "windows",
        target_os = "openbsd"
    )))]
    {
        SandboxError::UnsupportedPlatform {
            detail: "gndli-sandbox-launch requires Linux, macOS, Windows, or OpenBSD",
        }
    }
}

/// Platform-independent launch validation performed before any backend-specific work.
fn validate_launch_spec(spec: &LaunchSpec) -> Result<(), SandboxError> {
    validate_path(&spec.program)?;
    spec.policy.validate()?;
    if spec.policy.no_exec {
        return Err(SandboxError::Usage(
            "policy.no_exec cannot be combined with exec_sandboxed; call apply_sandbox for in-process confinement"
                .to_string(),
        ));
    }
    for entry in &spec.env {
        validate_env_entry(entry)?;
    }
    Ok(())
}

#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "arm",
        target_arch = "x86"
    )
))]
fn exec_linux(spec: &LaunchSpec) -> SandboxError {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::process::CommandExt;
    use std::process::Command;

    use crate::launch_env::{DEFAULT_SAFE_PATH, FORWARDED_ENV_KEYS, sanitized_environment};

    let mut program = spec.program.clone();
    let chdir_fd = if let Some(ref dir) = spec.chdir {
        let opened =
            match crate::linux_sys::open_path_for_landlock(dir, spec.policy.reject_symlinks) {
                Ok(opened) if !opened.is_dir => {
                    return SandboxError::Usage(format!(
                        "--chdir target `{}` is not a directory",
                        dir.display()
                    ));
                }
                Ok(opened) => opened,
                Err(err) => return err,
            };
        if program.is_relative() && program.as_os_str().as_bytes().contains(&b'/') {
            match std::env::current_dir() {
                Ok(cwd) => program = cwd.join(&program),
                Err(err) => return SandboxError::Io(err),
            }
        }
        Some(opened.fd)
    } else {
        None
    };

    // Prepare the sanitized command and environment before installing confinement.
    let mut cmd = Command::new(&program);
    cmd.args(&spec.args);
    cmd.env_clear();
    let env = sanitized_environment(
        DEFAULT_SAFE_PATH,
        FORWARDED_ENV_KEYS,
        &spec.env,
        |key: &str| -> Option<OsString> { std::env::var_os(key) },
    );
    for entry in &env {
        cmd.env(&entry.key, &entry.value);
    }

    if let Err(err) = crate::linux_sys::apply_rlimits(&spec.policy) {
        return SandboxError::PlatformSandbox {
            mechanism: "setrlimit",
            source: err,
        };
    }
    if let Err(err) = crate::apply_sandbox(&spec.policy) {
        return err;
    }
    if let Some(ref fd) = chdir_fd
        && let Err(err) = crate::linux_sys::fchdir_fd(fd)
    {
        return SandboxError::Io(err);
    }
    drop(chdir_fd);
    if let Err(err) = crate::linux_sys::close_fds_from(crate::linux_sys::FIRST_NON_STDIO_FD) {
        return SandboxError::Io(err);
    }
    let exec_err = cmd.exec();
    SandboxError::Exec {
        program,
        source: exec_err,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_launch_and_probe_flags() {
        let act = parse_args(["--probe"]).unwrap();
        assert_eq!(act, CliAction::Probe);

        let act = parse_args([
            "--ro",
            "/usr/lib",
            "--ro=/etc/ld.so.cache",
            "--rw",
            "/tmp/out",
            "--no-net",
            "--no-rwx",
            "--require-landlock",
            "--max-as-mb",
            "512",
            "--max-cpu-secs=30",
            "--max-nofile",
            "128",
            "--chdir",
            "/",
            "--setenv",
            "GONDELI_SLEIGH_DIR=/tmp/sleigh",
            "--",
            "/usr/bin/true",
            "--flag",
        ])
        .unwrap();
        let CliAction::Launch(spec) = act else {
            panic!("expected Launch");
        };
        assert_eq!(
            spec.policy.ro_paths,
            vec![PathBuf::from("/usr/lib"), PathBuf::from("/etc/ld.so.cache")]
        );
        assert_eq!(spec.policy.rw_paths, vec![PathBuf::from("/tmp/out")]);
        assert!(spec.policy.no_net);
        assert!(spec.policy.no_rwx);
        assert!(spec.policy.require_landlock);
        assert!(spec.policy.reject_symlinks);
        assert_eq!(spec.policy.max_as_bytes, Some(512 * 1024 * 1024));
        assert_eq!(spec.policy.max_cpu_secs, Some(30));
        assert_eq!(spec.policy.max_nofile, Some(128));
        assert_eq!(spec.chdir, Some(PathBuf::from("/")));
        assert_eq!(spec.program, PathBuf::from("/usr/bin/true"));
        assert_eq!(spec.args, vec![OsString::from("--flag")]);
        assert_eq!(spec.env.len(), 1);
        assert!(parse_args(["--max-as-mb", "0", "--", "/bin/true"]).is_err());
        assert!(parse_args(["--max-cpu-secs", "0", "--", "/bin/true"]).is_err());
        assert!(parse_args(["--max-nofile", "0", "--", "/bin/true"]).is_err());
    }

    #[test]
    fn rejects_empty_paths_and_restricted_env() {
        assert!(matches!(
            parse_args(["--ro", "", "--", "/bin/true"]),
            Err(SandboxError::EmptyPath)
        ));
        assert!(matches!(
            parse_args(["--rw=", "--", "/bin/true"]),
            Err(SandboxError::EmptyPath)
        ));
        assert!(matches!(
            parse_args(["--chdir", "", "--", "/bin/true"]),
            Err(SandboxError::EmptyPath)
        ));
        assert!(matches!(
            parse_args(["--", ""]),
            Err(SandboxError::EmptyPath)
        ));
        assert!(parse_args(["--"]).is_err());
        assert!(parse_args(["--probe", "--no-net"]).is_err());
        assert!(parse_args(["--probe", "--", "/bin/true"]).is_err());
        for key in [
            "LD_PRELOAD",
            "DYLD_INSERT_LIBRARIES",
            "BASH_FUNC_foo%%",
            "GLIBC_TUNABLES",
            "IFS",
            "GCONV_PATH",
            "LOCPATH",
            "NLSPATH",
            "HOSTALIASES",
            "RES_OPTIONS",
            "BASH_ENV",
            "ENV",
            "LOCALDOMAIN",
            "RESOLV_HOST_CONF",
            "GETCONF_DIR",
            "TZDIR",
            "MALLOC_TRACE",
            "MALLOC_CHECK_",
            "NIS_PATH",
            "CDPATH",
            "SHELLOPTS",
            "BASHOPTS",
        ] {
            let kv = format!("{key}=/tmp/x");
            assert!(
                parse_args(["--setenv", kv.as_str(), "--", "/bin/true"]).is_err(),
                "expected {key} to be rejected"
            );
        }
        assert!(parse_args(["--setenv", "=val", "--", "/bin/true"]).is_err());
        assert!(parse_args(["--setenv", "NOEQUALS", "--", "/bin/true"]).is_err());
        assert!(parse_args(["--unknown", "--", "/bin/true"]).is_err());

        // `exec_sandboxed` rejects `no_exec` and forbidden env keys before applying confinement.
        let no_exec_spec = LaunchSpec {
            policy: SandboxPolicy {
                no_exec: true,
                ..SandboxPolicy::default()
            },
            chdir: None,
            env: Vec::new(),
            program: PathBuf::from("/usr/bin/true"),
            args: Vec::new(),
        };
        let err = exec_sandboxed(&no_exec_spec);
        assert!(matches!(
            err,
            SandboxError::Usage(_) | SandboxError::UnsupportedPlatform { .. }
        ));
        let bad_env_spec = LaunchSpec {
            policy: SandboxPolicy::default(),
            chdir: None,
            env: vec![EnvEntry {
                key: OsString::from("GCONV_PATH"),
                value: OsString::from("/tmp/evil"),
            }],
            program: PathBuf::from("/usr/bin/true"),
            args: Vec::new(),
        };
        assert!(matches!(
            exec_sandboxed(&bad_env_spec),
            SandboxError::Usage(_) | SandboxError::UnsupportedPlatform { .. }
        ));
    }
}
