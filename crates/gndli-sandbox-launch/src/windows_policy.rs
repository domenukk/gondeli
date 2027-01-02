// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure Windows sandbox plan builder (compiled and unit-tested on every host).
//!
//! The plan describes an AppContainer launch with zero capabilities (which denies all network
//! access and confines file access to explicit grants plus `ALL APPLICATION PACKAGES`-readable
//! system locations), a Job Object (`JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 1`,
//! `KILL_ON_JOB_CLOSE`, `DIE_ON_UNHANDLED_EXCEPTION`), and a
//! `PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY` value (always disabling legacy extension points and
//! remote/low-label image loads, plus `PROHIBIT_DYNAMIC_CODE_ALWAYS_ON` under `no_rwx`). The raw
//! FFI executing it lives in `windows_sys.rs` (Windows only).
//!
//! Every launch uses a fresh AppContainer profile name (`<prefix><pid>.<nonce>`), so its SID is
//! never shared with an earlier, later, or concurrent launch: a DACL grant left behind by an
//! aborted run (Ctrl+C, `TerminateProcess`, crash) names a SID that no other process will ever
//! run under, and one launch's revocation never strips another launch's grants.

#![forbid(unsafe_code)]

use std::hash::{BuildHasher, Hasher, RandomState};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::cli::LaunchSpec;
use crate::error::SandboxError;
use crate::policy::{AccessMode, EnvEntry};

/// `JOB_OBJECT_LIMIT_PROCESS_TIME`: cap per-process user-mode CPU time in 100ns ticks.
pub const JOB_OBJECT_LIMIT_PROCESS_TIME: u32 = 0x0000_0002;
/// `JOB_OBJECT_LIMIT_ACTIVE_PROCESS`: cap the number of live processes in the job.
pub const JOB_OBJECT_LIMIT_ACTIVE_PROCESS: u32 = 0x0000_0008;
/// `JOB_OBJECT_LIMIT_PROCESS_MEMORY`: cap per-process committed memory.
pub const JOB_OBJECT_LIMIT_PROCESS_MEMORY: u32 = 0x0000_0100;
/// `JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION`: suppress WER debugger attach on crashes.
pub const JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION: u32 = 0x0000_0400;
/// `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`: terminate the job when the last handle closes.
pub const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
/// Number of 100-nanosecond ticks per second (for `JOBOBJECT_BASIC_LIMIT_INFORMATION`).
const TICKS_100NS_PER_SEC: u64 = 10_000_000;
/// Maximum live processes in the sandbox job (the target itself; no child processes).
pub const SANDBOX_ACTIVE_PROCESS_LIMIT: u32 = 1;

/// `PROCESS_CREATION_MITIGATION_POLICY_STRICT_HANDLE_CHECKS_ALWAYS_ON`.
pub const MITIGATION_STRICT_HANDLE_CHECKS_ALWAYS_ON: u64 = 1 << 24;
/// `PROCESS_CREATION_MITIGATION_POLICY_EXTENSION_POINT_DISABLE_ALWAYS_ON`.
pub const MITIGATION_EXTENSION_POINT_DISABLE_ALWAYS_ON: u64 = 1 << 32;
/// `PROCESS_CREATION_MITIGATION_POLICY_PROHIBIT_DYNAMIC_CODE_ALWAYS_ON` (Arbitrary Code Guard).
pub const MITIGATION_PROHIBIT_DYNAMIC_CODE_ALWAYS_ON: u64 = 1 << 36;
/// `PROCESS_CREATION_MITIGATION_POLICY_IMAGE_LOAD_NO_REMOTE_ALWAYS_ON`.
pub const MITIGATION_IMAGE_LOAD_NO_REMOTE_ALWAYS_ON: u64 = 1 << 52;
/// `PROCESS_CREATION_MITIGATION_POLICY_IMAGE_LOAD_NO_LOW_LABEL_ALWAYS_ON`.
pub const MITIGATION_IMAGE_LOAD_NO_LOW_LABEL_ALWAYS_ON: u64 = 1 << 56;
/// Mitigations applied to every sandboxed process regardless of policy toggles.
pub const MITIGATION_BASELINE: u64 = MITIGATION_STRICT_HANDLE_CHECKS_ALWAYS_ON
    | MITIGATION_EXTENSION_POINT_DISABLE_ALWAYS_ON
    | MITIGATION_IMAGE_LOAD_NO_REMOTE_ALWAYS_ON
    | MITIGATION_IMAGE_LOAD_NO_LOW_LABEL_ALWAYS_ON;

/// `FILE_GENERIC_READ` access mask.
pub const FILE_GENERIC_READ_RIGHTS: u32 = 0x0012_0089;
/// `FILE_GENERIC_WRITE` access mask.
pub const FILE_GENERIC_WRITE_RIGHTS: u32 = 0x0012_0116;
/// `FILE_GENERIC_EXECUTE` access mask.
pub const FILE_GENERIC_EXECUTE_RIGHTS: u32 = 0x0012_00a0;
/// `FILE_EXECUTE` specific access right (never granted on `--rw` paths).
pub const FILE_EXECUTE_RIGHT: u32 = 0x0000_0020;
/// Standard `DELETE` access right.
pub const DELETE_RIGHT: u32 = 0x0001_0000;
/// Rights granted to the AppContainer SID on `--ro` paths and the target program.
pub const RO_GRANT_RIGHTS: u32 = FILE_GENERIC_READ_RIGHTS | FILE_GENERIC_EXECUTE_RIGHTS;
/// Rights granted to the AppContainer SID on `--rw` paths (no execute).
pub const RW_GRANT_RIGHTS: u32 =
    FILE_GENERIC_READ_RIGHTS | FILE_GENERIC_WRITE_RIGHTS | DELETE_RIGHT;

/// Prefix of the per-launch AppContainer profile name (`<prefix><pid>.<nonce>`).
pub const APP_CONTAINER_PROFILE_PREFIX: &str = "gndli.sandbox.launch.";
/// Maximum AppContainer profile name length accepted by `CreateAppContainerProfile`.
pub const MAX_APP_CONTAINER_NAME_CHARS: usize = 64;
const _: () = assert!(
    APP_CONTAINER_PROFILE_PREFIX.len()
        + PROFILE_PID_HEX_DIGITS
        + PROFILE_SEPARATOR_CHARS
        + PROFILE_NONCE_HEX_DIGITS
        <= MAX_APP_CONTAINER_NAME_CHARS
);
/// Length of the `.` separating pid and nonce in the profile name.
const PROFILE_SEPARATOR_CHARS: usize = 1;
/// Hex digits used for the launcher pid in the profile name.
const PROFILE_PID_HEX_DIGITS: usize = 8;
/// Hex digits used for the random nonce in the profile name.
const PROFILE_NONCE_HEX_DIGITS: usize = 16;

/// Per-launch AppContainer profile name: unique per `(pid, nonce)`, so the derived SID is never
/// shared across launches (see the module docs).
#[must_use]
pub fn app_container_profile_name(pid: u32, nonce: u64) -> String {
    format!(
        "{APP_CONTAINER_PROFILE_PREFIX}{pid:0pw$x}.{nonce:0nw$x}",
        pw = PROFILE_PID_HEX_DIGITS,
        nw = PROFILE_NONCE_HEX_DIGITS
    )
}

/// Fresh per-launch nonce mixing OS-seeded [`RandomState`] keys, the pid, and the wall clock.
#[must_use]
pub fn launch_nonce() -> u64 {
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u32(std::process::id());
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    hasher.write_u128(nanos);
    hasher.finish()
}

/// Parent environment variables forwarded to the child on Windows when present.
pub const WINDOWS_FORWARDED_ENV_KEYS: &[&str] = &["SystemRoot", "SystemDrive", "windir", "TZ"];

/// Windows system-root environment variable used to derive the safe `PATH`.
pub const SYSTEM_ROOT_ENV_KEY: &str = "SystemRoot";

/// Fallback system root when `SystemRoot` is absent.
pub const DEFAULT_SYSTEM_ROOT: &str = "C:\\Windows";

/// Characters that force a Windows command-line argument to be quoted.
const ARG_QUOTE_TRIGGERS: &[char] = &[' ', '\t', '\n', '\u{b}', '"'];
/// Windows path-list separator.
const PATH_LIST_SEPARATOR: &str = ";";
/// Terminating NUL code unit.
const WIDE_NUL: u16 = 0;
/// Number of surrounding quote characters added to a quoted argument.
const QUOTE_PAIR_LEN: usize = 2;
/// Backslashes preceding a literal `"` (or the closing quote) are doubled.
const BACKSLASH_DOUBLING: usize = 2;

/// One DACL grant for the AppContainer SID.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PathGrant {
    /// UTF-8 path to grant (as supplied; the launcher resolves it).
    pub path: String,
    /// Filesystem access mask (`RO_GRANT_RIGHTS` or `RW_GRANT_RIGHTS`).
    pub access_mask: u32,
    /// Whether the grant came from an `--ro` path (or the program) or an `--rw` path.
    pub mode: AccessMode,
}

/// Fully-resolved Windows launch plan consumed by the raw FFI launcher.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowsSandboxPlan {
    /// NUL-terminated UTF-16 application path (`lpApplicationName`; no search-path lookup).
    pub application: Vec<u16>,
    /// NUL-terminated UTF-16 command line (`lpCommandLine`, `CommandLineToArgvW`-quoted).
    pub command_line: Vec<u16>,
    /// Double-NUL-terminated UTF-16 environment block (`CREATE_UNICODE_ENVIRONMENT`).
    pub environment_block: Vec<u16>,
    /// Optional NUL-terminated UTF-16 working directory.
    pub current_dir: Option<Vec<u16>>,
    /// `JOBOBJECT_BASIC_LIMIT_INFORMATION.LimitFlags`.
    pub job_limit_flags: u32,
    /// `JOBOBJECT_BASIC_LIMIT_INFORMATION.ActiveProcessLimit`.
    pub active_process_limit: u32,
    /// `JOBOBJECT_BASIC_LIMIT_INFORMATION.PerProcessUserTimeLimit` (100ns ticks; `0` = unset).
    pub per_process_user_time_limit: i64,
    /// `JOBOBJECT_EXTENDED_LIMIT_INFORMATION.ProcessMemoryLimit` (`0` = unset).
    pub process_memory_limit: usize,
    /// `PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY` value.
    pub mitigation_policy: u64,
    /// DACL grants for the AppContainer SID (revoked after the child exits).
    pub grants: Vec<PathGrant>,
    /// NUL-terminated UTF-16 per-launch AppContainer profile name (deleted after the launch).
    pub app_container_name: Vec<u16>,
}

/// Encode `text` as NUL-terminated UTF-16.
#[must_use]
pub fn to_wide_nul(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([WIDE_NUL]).collect()
}

/// Quote one argument following the `CommandLineToArgvW` / MSVC CRT parsing rules.
#[must_use]
pub fn quote_windows_arg(arg: &str) -> String {
    if !arg.is_empty() && !arg.contains(ARG_QUOTE_TRIGGERS) {
        return arg.to_string();
    }
    let mut out = String::with_capacity(arg.len() + QUOTE_PAIR_LEN);
    out.push('"');
    let mut backslashes = 0usize;
    for ch in arg.chars() {
        match ch {
            '\\' => backslashes += 1,
            '"' => {
                out.extend(core::iter::repeat_n(
                    '\\',
                    backslashes * BACKSLASH_DOUBLING + 1,
                ));
                out.push('"');
                backslashes = 0;
            }
            c => {
                out.extend(core::iter::repeat_n('\\', backslashes));
                out.push(c);
                backslashes = 0;
            }
        }
    }
    out.extend(core::iter::repeat_n('\\', backslashes * BACKSLASH_DOUBLING));
    out.push('"');
    out
}

/// Build a full command line (`argv[0]` followed by quoted arguments).
#[must_use]
pub fn build_command_line(program: &str, args: &[String]) -> String {
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(quote_windows_arg(program));
    parts.extend(args.iter().map(|a| quote_windows_arg(a)));
    parts.join(" ")
}

/// Derive the safe child `PATH` from the system root.
#[must_use]
pub fn windows_safe_path(system_root: &str) -> String {
    [format!("{system_root}\\System32"), system_root.to_string()].join(PATH_LIST_SEPARATOR)
}

fn utf8(path: &Path, what: &str) -> Result<String, SandboxError> {
    path.to_str().map(str::to_string).ok_or_else(|| {
        SandboxError::Usage(format!(
            "Windows sandbox {what} `{}` must be valid Unicode",
            path.display()
        ))
    })
}

/// Build a double-NUL-terminated UTF-16 environment block, de-duplicating keys
/// case-insensitively (later entries win) and rejecting keys containing `=` or NUL.
pub fn environment_block(entries: &[EnvEntry]) -> Result<Vec<u16>, SandboxError> {
    let mut kept: Vec<EnvEntry> = Vec::new();
    for entry in entries {
        let Some(key) = entry.key.to_str() else {
            return Err(SandboxError::Usage(
                "Windows environment keys must be valid Unicode".to_string(),
            ));
        };
        let Some(value) = entry.value.to_str() else {
            return Err(SandboxError::Usage(format!(
                "Windows environment value for `{key}` must be valid Unicode"
            )));
        };
        if key.is_empty() || key.contains(['=', '\0']) || value.contains('\0') {
            return Err(SandboxError::Usage(format!(
                "invalid Windows environment entry `{key}`"
            )));
        }
        if let Some(slot) = kept
            .iter_mut()
            .find(|e| e.key.to_str().is_some_and(|k| k.eq_ignore_ascii_case(key)))
        {
            *slot = entry.clone();
        } else {
            kept.push(entry.clone());
        }
    }
    let mut block = Vec::new();
    for entry in &kept {
        let line = format!(
            "{}={}",
            entry.key.to_string_lossy(),
            entry.value.to_string_lossy()
        );
        block.extend(to_wide_nul(&line));
    }
    if kept.is_empty() {
        block.push(WIDE_NUL);
    }
    block.push(WIDE_NUL);
    Ok(block)
}

/// Build the complete Windows launch plan for `spec` with the already-sanitized `env`.
///
/// Fails closed with [`SandboxError::Usage`] when `policy.no_exec` is requested (in-process only)
/// or when any path, argument, or environment entry is not valid Unicode.
pub fn build_windows_plan(
    spec: &LaunchSpec,
    env: &[EnvEntry],
) -> Result<WindowsSandboxPlan, SandboxError> {
    spec.policy.validate()?;
    if spec.policy.no_exec {
        return Err(SandboxError::Usage(
            "policy.no_exec cannot be combined with exec_sandboxed".to_string(),
        ));
    }
    let program = utf8(&spec.program, "program")?;
    let args = spec
        .args
        .iter()
        .map(|a| {
            a.to_str().map(str::to_string).ok_or_else(|| {
                SandboxError::Usage("Windows sandbox arguments must be valid Unicode".to_string())
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut grants = vec![PathGrant {
        path: program.clone(),
        access_mask: RO_GRANT_RIGHTS,
        mode: AccessMode::ReadOnly,
    }];
    for ro in &spec.policy.ro_paths {
        grants.push(PathGrant {
            path: utf8(ro, "--ro path")?,
            access_mask: RO_GRANT_RIGHTS,
            mode: AccessMode::ReadOnly,
        });
    }
    for rw in &spec.policy.rw_paths {
        grants.push(PathGrant {
            path: utf8(rw, "--rw path")?,
            access_mask: RW_GRANT_RIGHTS,
            mode: AccessMode::ReadWrite,
        });
    }
    let current_dir = match spec.chdir.as_deref() {
        Some(dir) => Some(to_wide_nul(&utf8(dir, "--chdir")?)),
        None => None,
    };
    let mitigation_policy = if spec.policy.no_rwx {
        MITIGATION_BASELINE | MITIGATION_PROHIBIT_DYNAMIC_CODE_ALWAYS_ON
    } else {
        MITIGATION_BASELINE
    };
    let mut job_limit_flags = JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION;
    let per_process_user_time_limit = match spec.policy.max_cpu_secs {
        Some(secs) => {
            job_limit_flags |= JOB_OBJECT_LIMIT_PROCESS_TIME;
            let ticks = secs.saturating_mul(TICKS_100NS_PER_SEC);
            i64::try_from(ticks).unwrap_or(i64::MAX)
        }
        None => 0,
    };
    let process_memory_limit = match spec.policy.max_as_bytes {
        Some(bytes) => {
            job_limit_flags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY;
            usize::try_from(bytes).unwrap_or(usize::MAX)
        }
        None => 0,
    };
    Ok(WindowsSandboxPlan {
        application: to_wide_nul(&program),
        command_line: to_wide_nul(&build_command_line(&program, &args)),
        environment_block: environment_block(env)?,
        current_dir,
        job_limit_flags,
        active_process_limit: SANDBOX_ACTIVE_PROCESS_LIMIT,
        per_process_user_time_limit,
        process_memory_limit,
        mitigation_policy,
        grants,
        app_container_name: to_wide_nul(&app_container_profile_name(
            std::process::id(),
            launch_nonce(),
        )),
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::path::PathBuf;

    use super::*;
    use crate::policy::SandboxPolicy;

    fn spec(policy: SandboxPolicy) -> LaunchSpec {
        LaunchSpec {
            policy,
            chdir: None,
            env: Vec::new(),
            program: PathBuf::from("C:\\Tools\\my tool.exe"),
            args: vec![OsString::from("a b"), OsString::from("q\"x\\")],
        }
    }

    #[test]
    fn quoting_matches_command_line_to_argv_rules() {
        assert_eq!(quote_windows_arg("simple"), "simple");
        assert_eq!(quote_windows_arg(""), "\"\"");
        assert_eq!(quote_windows_arg("a b"), "\"a b\"");
        assert_eq!(quote_windows_arg("a\"b"), "\"a\\\"b\"");
        assert_eq!(quote_windows_arg("tail\\ x\\"), "\"tail\\ x\\\\\"");
        assert_eq!(quote_windows_arg("c:\\no\\quote"), "c:\\no\\quote");
        assert_eq!(quote_windows_arg("q\\\"x"), "\"q\\\\\\\"x\"");
    }

    #[test]
    fn plan_sets_job_mitigations_grants_and_blocks() {
        let policy = SandboxPolicy {
            ro_paths: vec![PathBuf::from("C:\\ro")],
            rw_paths: vec![PathBuf::from("C:\\rw")],
            no_rwx: true,
            max_as_bytes: Some(256 * 1024 * 1024),
            max_cpu_secs: Some(15),
            ..SandboxPolicy::default()
        };
        let env = vec![
            EnvEntry {
                key: OsString::from("PATH"),
                value: OsString::from("C:\\Windows"),
            },
            EnvEntry {
                key: OsString::from("path"),
                value: OsString::from("C:\\Windows\\System32"),
            },
        ];
        let plan = build_windows_plan(&spec(policy), &env).unwrap();
        assert_eq!(
            plan.job_limit_flags & JOB_OBJECT_LIMIT_ACTIVE_PROCESS,
            JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        );
        assert_ne!(plan.job_limit_flags & JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, 0);
        assert_ne!(plan.job_limit_flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY, 0);
        assert_ne!(plan.job_limit_flags & JOB_OBJECT_LIMIT_PROCESS_TIME, 0);
        assert_eq!(plan.process_memory_limit, 256 * 1024 * 1024);
        assert_eq!(plan.per_process_user_time_limit, 150_000_000);
        assert_eq!(plan.active_process_limit, SANDBOX_ACTIVE_PROCESS_LIMIT);
        assert_ne!(
            plan.mitigation_policy & MITIGATION_PROHIBIT_DYNAMIC_CODE_ALWAYS_ON,
            0
        );
        assert_eq!(plan.grants.len(), 3);
        assert_eq!(plan.grants[2].access_mask, RW_GRANT_RIGHTS);
        assert_eq!(RW_GRANT_RIGHTS & FILE_EXECUTE_RIGHT, 0);
        assert_ne!(RO_GRANT_RIGHTS & FILE_EXECUTE_RIGHT, 0);
        assert_eq!(plan.grants[1].access_mask, RO_GRANT_RIGHTS);
        let cmd = String::from_utf16(&plan.command_line).unwrap();
        assert_eq!(
            cmd,
            "\"C:\\Tools\\my tool.exe\" \"a b\" \"q\\\"x\\\\\"\u{0}"
        );
        let block = String::from_utf16(&plan.environment_block).unwrap();
        assert_eq!(block, "path=C:\\Windows\\System32\u{0}\u{0}");
        assert_eq!(*plan.application.last().unwrap(), 0);

        let plain = build_windows_plan(&spec(SandboxPolicy::default()), &[]).unwrap();
        assert_eq!(plain.mitigation_policy, MITIGATION_BASELINE);
        assert_eq!(plain.environment_block, vec![0, 0]);
        let no_exec = SandboxPolicy {
            no_exec: true,
            ..SandboxPolicy::default()
        };
        assert!(build_windows_plan(&spec(no_exec), &[]).is_err());
        let again = build_windows_plan(&spec(SandboxPolicy::default()), &[]).unwrap();
        assert_ne!(plain.app_container_name, again.app_container_name);
        let name = String::from_utf16(&again.app_container_name).unwrap();
        let name = name.trim_end_matches('\u{0}');
        assert!(name.starts_with(APP_CONTAINER_PROFILE_PREFIX));
        assert!(name.len() <= MAX_APP_CONTAINER_NAME_CHARS);
        assert_eq!(
            app_container_profile_name(0x1234, 0xabcd),
            "gndli.sandbox.launch.00001234.000000000000abcd"
        );
        assert_eq!(
            windows_safe_path(DEFAULT_SYSTEM_ROOT),
            "C:\\Windows\\System32;C:\\Windows"
        );
    }
}
