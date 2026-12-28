// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sanitized child-process environment shared by every launcher backend.
//!
//! The child never inherits the parent environment: it receives a fixed safe `PATH`, a short
//! allowlist of locale/terminal variables copied from the parent, and explicit `--setenv`
//! entries (already validated by the CLI parser). Dynamic-loader variables (`LD_*`, `DYLD_*`)
//! are stripped unconditionally as defense in depth.

#![forbid(unsafe_code)]

use std::ffi::{OsStr, OsString};

use crate::policy::EnvEntry;

/// Default sanitized `PATH` passed to the sandboxed child process on Unix.
pub const DEFAULT_SAFE_PATH: &str = "/usr/bin:/bin";

/// Name of the `PATH` environment variable.
pub const PATH_ENV_KEY: &str = "PATH";

/// Minimal locale/terminal environment variables forwarded when present on the parent (Unix).
pub const FORWARDED_ENV_KEYS: &[&str] = &["TERM", "LANG", "LC_ALL", "TZ"];

/// Dynamic-loader environment prefixes that are never forwarded to the child.
pub const LOADER_ENV_PREFIXES: &[&str] = &["LD_", "DYLD_"];

/// Return `true` when `key` names a dynamic-loader variable (`LD_*` or `DYLD_*`).
#[must_use]
pub fn is_loader_env_key(key: &OsStr) -> bool {
    let bytes = key.as_encoded_bytes();
    LOADER_ENV_PREFIXES
        .iter()
        .any(|prefix| bytes.starts_with(prefix.as_bytes()))
}

/// Build the sanitized child environment.
///
/// Order: `PATH=safe_path`, then each `forwarded_keys` entry present per `parent_lookup`, then
/// `explicit` entries. A later entry with the same key replaces the earlier one in place, and
/// loader variables are dropped regardless of origin.
pub fn sanitized_environment<F>(
    safe_path: &str,
    forwarded_keys: &[&str],
    explicit: &[EnvEntry],
    parent_lookup: F,
) -> Vec<EnvEntry>
where
    F: Fn(&str) -> Option<OsString>,
{
    let mut out: Vec<EnvEntry> = Vec::new();
    let mut push = |entry: EnvEntry| {
        if is_loader_env_key(&entry.key) {
            return;
        }
        if let Some(slot) = out.iter_mut().find(|existing| existing.key == entry.key) {
            *slot = entry;
        } else {
            out.push(entry);
        }
    };
    push(EnvEntry {
        key: OsString::from(PATH_ENV_KEY),
        value: OsString::from(safe_path),
    });
    for &key in forwarded_keys {
        if let Some(value) = parent_lookup(key) {
            push(EnvEntry {
                key: OsString::from(key),
                value,
            });
        }
    }
    for entry in explicit {
        push(entry.clone());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(key: &str, value: &str) -> EnvEntry {
        EnvEntry {
            key: OsString::from(key),
            value: OsString::from(value),
        }
    }

    #[test]
    fn env_is_allowlisted_deduplicated_and_loader_free() {
        let explicit = [
            entry("GONDELI_X", "1"),
            entry("LD_PRELOAD", "/tmp/evil.so"),
            entry("DYLD_INSERT_LIBRARIES", "/tmp/evil.dylib"),
            entry("TERM", "dumb"),
        ];
        let parent = |key: &str| match key {
            "TERM" => Some(OsString::from("xterm")),
            "SECRET" => Some(OsString::from("leak")),
            _ => None,
        };
        let env = sanitized_environment(DEFAULT_SAFE_PATH, FORWARDED_ENV_KEYS, &explicit, parent);
        assert_eq!(
            env,
            vec![
                entry(PATH_ENV_KEY, DEFAULT_SAFE_PATH),
                entry("TERM", "dumb"),
                entry("GONDELI_X", "1"),
            ]
        );
        assert!(is_loader_env_key(OsStr::new("DYLD_LIBRARY_PATH")));
        assert!(!is_loader_env_key(OsStr::new("XLD_FOO")));
    }
}
