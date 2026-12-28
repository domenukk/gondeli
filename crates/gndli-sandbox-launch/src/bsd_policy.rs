// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure FreeBSD Capsicum / OpenBSD `pledge` + `unveil` plan builders (tested on every host).
//!
//! The raw FFI applying these plans lives in `bsd_sys.rs` (FreeBSD/OpenBSD only).

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use crate::error::SandboxError;
use crate::policy::SandboxPolicy;

/// `unveil` permissions for `--ro` paths and the target program (read + execute).
pub const UNVEIL_READ_EXEC: &str = "rx";
/// `unveil` permissions for `--rw` paths (read + write + create/remove, no execute).
pub const UNVEIL_READ_WRITE_CREATE: &str = "rwc";

/// `pledge` promises always granted (basic I/O, read-only path access, executable mappings for
/// already-loaded code).
const BASE_PROMISES: &[&str] = &["stdio", "rpath", "prot_exec"];
/// `pledge` promises granted when `--rw` paths are present.
const WRITE_PROMISES: &[&str] = &["wpath", "cpath"];
/// `pledge` promises granted unless `no_net` is set (mirrors Linux, where `no_net` denies every
/// socket family including `AF_UNIX`).
const NET_PROMISES: &[&str] = &["inet", "unix", "dns"];
/// `pledge` promises granted unless `no_exec` is set.
const EXEC_PROMISES: &[&str] = &["proc", "exec"];

/// One `unveil(path, permissions)` call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnveilRule {
    /// Path to expose.
    pub path: PathBuf,
    /// `unveil` permission string.
    pub permissions: &'static str,
}

/// Build the ordered `unveil` rules for `policy` (plus `program`, when launching).
#[must_use]
pub fn unveil_rules(policy: &SandboxPolicy, program: Option<&Path>) -> Vec<UnveilRule> {
    let mut rules = Vec::with_capacity(policy.ro_paths.len() + policy.rw_paths.len() + 1);
    if let Some(prog) = program {
        rules.push(UnveilRule {
            path: prog.to_path_buf(),
            permissions: UNVEIL_READ_EXEC,
        });
    }
    rules.extend(policy.ro_paths.iter().map(|p| UnveilRule {
        path: p.clone(),
        permissions: UNVEIL_READ_EXEC,
    }));
    rules.extend(policy.rw_paths.iter().map(|p| UnveilRule {
        path: p.clone(),
        permissions: UNVEIL_READ_WRITE_CREATE,
    }));
    rules
}

/// Build the space-separated `pledge` promise string for `policy`.
///
/// `for_exec` builds `execpromises` for a launched child, which always keeps `proc exec` (the
/// launcher itself rejects `no_exec`).
#[must_use]
pub fn pledge_promises(policy: &SandboxPolicy, for_exec: bool) -> String {
    let mut promises: Vec<&str> = BASE_PROMISES.to_vec();
    if !policy.rw_paths.is_empty() {
        promises.extend_from_slice(WRITE_PROMISES);
    }
    if !policy.no_net {
        promises.extend_from_slice(NET_PROMISES);
    }
    if for_exec || !policy.no_exec {
        promises.extend_from_slice(EXEC_PROMISES);
    }
    promises.join(" ")
}

/// Validate that `policy` is expressible in Capsicum capability mode.
///
/// Capability mode revokes all global-namespace access (no `open` by path, no `execve`), so
/// path grants cannot be honored; callers must pre-open descriptors and pass empty path lists.
pub fn check_capsicum_policy(policy: &SandboxPolicy) -> Result<(), SandboxError> {
    if policy.ro_paths.is_empty() && policy.rw_paths.is_empty() {
        Ok(())
    } else {
        Err(SandboxError::Usage(
            "Capsicum capability mode cannot grant --ro/--rw paths; pre-open descriptors and pass none"
                .to_string(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unveil_rules_order_program_ro_rw() {
        let policy = SandboxPolicy {
            ro_paths: vec![PathBuf::from("/usr/lib")],
            rw_paths: vec![PathBuf::from("/tmp/out")],
            ..SandboxPolicy::default()
        };
        let rules = unveil_rules(&policy, Some(Path::new("/usr/bin/true")));
        let rendered: Vec<String> = rules
            .iter()
            .map(|r| format!("{}:{}", r.path.display(), r.permissions))
            .collect();
        assert_eq!(
            rendered,
            vec!["/usr/bin/true:rx", "/usr/lib:rx", "/tmp/out:rwc"]
        );
        assert!(unveil_rules(&SandboxPolicy::default(), None).is_empty());
    }

    #[test]
    fn pledge_promises_follow_policy_toggles() {
        let strict = SandboxPolicy {
            no_net: true,
            no_exec: true,
            ..SandboxPolicy::default()
        };
        assert_eq!(pledge_promises(&strict, false), "stdio rpath prot_exec");
        assert_eq!(
            pledge_promises(&strict, true),
            "stdio rpath prot_exec proc exec"
        );
        let open = SandboxPolicy {
            rw_paths: vec![PathBuf::from("/tmp")],
            ..SandboxPolicy::default()
        };
        assert_eq!(
            pledge_promises(&open, false),
            "stdio rpath prot_exec wpath cpath inet unix dns proc exec"
        );
        assert!(check_capsicum_policy(&SandboxPolicy::default()).is_ok());
        assert!(check_capsicum_policy(&open).is_err());
    }
}
