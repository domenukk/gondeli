//! Strongly typed, monotonic analysis policy descriptors (e.g., `--no-decompile`).
//!
//! Designed for `#![no_std]` + `alloc` so CLI, MCP, agent, and WebAssembly layers share a
//! single source of truth for policy parsing, serialization, and downgrade prevention.

use alloc::format;
use alloc::string::ToString;
use core::fmt;

use serde::{Deserialize, Serialize};

use crate::error::ProgramError;

const fn default_true() -> bool {
    true
}

/// Strictly parse an optional `=true` / `=false` suffix on a boolean CLI flag.
fn parse_strict_bool(flag: &str, inline: Option<&str>) -> Result<bool, ProgramError> {
    match inline {
        None => Ok(true),
        Some(raw) if raw.eq_ignore_ascii_case("true") => Ok(true),
        Some(raw) if raw.eq_ignore_ascii_case("false") => Ok(false),
        Some(other) => Err(ProgramError::InvalidPolicy(format!(
            "invalid boolean value `{other}` for {flag} (expected `true` or `false`)"
        ))),
    }
}

/// Policy governing whether high-level source decompilation (e.g., C11/Rust emission and export)
/// is permitted.
///
/// Follows monotonic restriction semantics: once set to [`Self::Forbidden`], [`Self::merge`]
/// refuses to downgrade back to [`Self::Allowed`]. Disassembly, P-code, and Mid-IR inspection
/// remain governed independently by [`AnalysisPolicy`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum DecompilePolicy {
    /// High-level source decompilation and C/Rust export are permitted.
    #[default]
    Allowed,
    /// High-level source decompilation is forbidden (`--no-decompile`).
    Forbidden,
}

impl DecompilePolicy {
    /// Return `true` when decompilation is permitted.
    #[inline]
    #[must_use]
    pub const fn is_allowed(self) -> bool {
        matches!(self, Self::Allowed)
    }

    /// Return `true` when decompilation is forbidden.
    #[inline]
    #[must_use]
    pub const fn is_forbidden(self) -> bool {
        matches!(self, Self::Forbidden)
    }

    /// Return the canonical lowercase label (`"allowed"` or `"forbidden"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allowed => "allowed",
            Self::Forbidden => "forbidden",
        }
    }

    /// Strictly parse a `--no-decompile` / `--no-decompile=true` / `--no-decompile=false` flag.
    ///
    /// `None` (bare `--no-decompile`) and `Some("true")` map to [`Self::Forbidden`];
    /// `Some("false")` maps to [`Self::Allowed`]. Ambiguous values are rejected.
    pub fn parse_no_decompile_flag(flag: &str, inline: Option<&str>) -> Result<Self, ProgramError> {
        if parse_strict_bool(flag, inline)? {
            Ok(Self::Forbidden)
        } else {
            Ok(Self::Allowed)
        }
    }

    /// Merge a newly parsed [`DecompilePolicy`] into `self`, rejecting downgrades from
    /// [`Self::Forbidden`] back to [`Self::Allowed`].
    pub fn merge(self, next: Self) -> Result<Self, ProgramError> {
        match (self, next) {
            (Self::Forbidden, Self::Allowed) => Err(ProgramError::InvalidPolicy(
                "cannot downgrade --no-decompile to --no-decompile=false after --no-decompile was enabled"
                    .to_string(),
            )),
            (Self::Forbidden, Self::Forbidden) | (Self::Allowed, Self::Forbidden) => {
                Ok(Self::Forbidden)
            }
            (Self::Allowed, Self::Allowed) => Ok(Self::Allowed),
        }
    }

    /// Return [`ProgramError::PolicyDenied`] when decompilation is forbidden.
    pub fn check(self, action: &str) -> Result<(), ProgramError> {
        if self.is_forbidden() {
            return Err(ProgramError::PolicyDenied(format!(
                "decompilation action `{action}` is forbidden by --no-decompile policy"
            )));
        }
        Ok(())
    }
}

impl fmt::Display for DecompilePolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Composite analysis-output policy shared across CLI, MCP, agent, and WebAssembly layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AnalysisPolicy {
    /// Whether high-level C/Rust decompilation is allowed or forbidden.
    #[serde(default)]
    pub decompile: DecompilePolicy,
    /// Whether Mid-IR / P-code textual and structured output is allowed.
    #[serde(default = "default_true")]
    pub allow_ir_output: bool,
    /// Whether disassembly output is allowed.
    #[serde(default = "default_true")]
    pub allow_disasm: bool,
}

impl Default for AnalysisPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl AnalysisPolicy {
    /// Construct the default permissive [`AnalysisPolicy`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            decompile: DecompilePolicy::Allowed,
            allow_ir_output: true,
            allow_disasm: true,
        }
    }

    /// Construct a policy with decompilation forbidden while keeping disassembly and IR enabled.
    #[must_use]
    pub const fn no_decompile() -> Self {
        Self {
            decompile: DecompilePolicy::Forbidden,
            allow_ir_output: true,
            allow_disasm: true,
        }
    }

    /// Return a copy of `self` with the given [`DecompilePolicy`].
    #[must_use]
    pub const fn with_decompile(mut self, decompile: DecompilePolicy) -> Self {
        self.decompile = decompile;
        self
    }

    /// Return a copy of `self` with `allow_ir_output` updated.
    #[must_use]
    pub const fn with_ir_output(mut self, allow: bool) -> Self {
        self.allow_ir_output = allow;
        self
    }

    /// Return a copy of `self` with `allow_disasm` updated.
    #[must_use]
    pub const fn with_disasm(mut self, allow: bool) -> Self {
        self.allow_disasm = allow;
        self
    }

    /// Return `true` when high-level decompilation is permitted.
    #[inline]
    #[must_use]
    pub const fn allow_decompile(self) -> bool {
        self.decompile.is_allowed()
    }

    /// Check that high-level decompilation `action` is permitted.
    pub fn check_decompile(self, action: &str) -> Result<(), ProgramError> {
        self.decompile.check(action)
    }

    /// Check that IR / P-code output `action` is permitted.
    pub fn check_ir_output(self, action: &str) -> Result<(), ProgramError> {
        if !self.allow_ir_output {
            return Err(ProgramError::PolicyDenied(format!(
                "IR output action `{action}` is forbidden by analysis policy"
            )));
        }
        Ok(())
    }

    /// Check that disassembly output `action` is permitted.
    pub fn check_disasm(self, action: &str) -> Result<(), ProgramError> {
        if !self.allow_disasm {
            return Err(ProgramError::PolicyDenied(format!(
                "disassembly action `{action}` is forbidden by analysis policy"
            )));
        }
        Ok(())
    }

    /// Monotonically merge `next` into `self`, rejecting any attempt to relax an active
    /// restriction (decompilation, IR output, or disassembly).
    pub fn merge(self, next: Self) -> Result<Self, ProgramError> {
        let decompile = self.decompile.merge(next.decompile)?;
        if !self.allow_ir_output && next.allow_ir_output {
            return Err(ProgramError::InvalidPolicy(
                "cannot re-enable IR output after it was disabled".to_string(),
            ));
        }
        if !self.allow_disasm && next.allow_disasm {
            return Err(ProgramError::InvalidPolicy(
                "cannot re-enable disassembly after it was disabled".to_string(),
            ));
        }
        Ok(Self {
            decompile,
            allow_ir_output: self.allow_ir_output && next.allow_ir_output,
            allow_disasm: self.allow_disasm && next.allow_disasm,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decompile_policy_parse_and_monotonic_merge() {
        assert_eq!(
            DecompilePolicy::parse_no_decompile_flag("--no-decompile", None).expect("bare"),
            DecompilePolicy::Forbidden
        );
        assert_eq!(
            DecompilePolicy::parse_no_decompile_flag("--no-decompile", Some("TRUE")).expect("true"),
            DecompilePolicy::Forbidden
        );
        assert_eq!(
            DecompilePolicy::parse_no_decompile_flag("--no-decompile", Some("false"))
                .expect("false"),
            DecompilePolicy::Allowed
        );
        for bad in ["", "1", "0", "yes", "no", "false "] {
            assert!(DecompilePolicy::parse_no_decompile_flag("--no-decompile", Some(bad)).is_err());
        }

        assert_eq!(
            DecompilePolicy::Allowed
                .merge(DecompilePolicy::Forbidden)
                .expect("tighten"),
            DecompilePolicy::Forbidden
        );
        assert_eq!(
            DecompilePolicy::Forbidden
                .merge(DecompilePolicy::Forbidden)
                .expect("idempotent"),
            DecompilePolicy::Forbidden
        );
        assert!(
            DecompilePolicy::Forbidden
                .merge(DecompilePolicy::Allowed)
                .is_err()
        );
    }

    #[test]
    fn analysis_policy_checks_and_merge() {
        let p = AnalysisPolicy::no_decompile();
        assert!(!p.allow_decompile());
        assert!(p.check_decompile("export-c").is_err());
        assert!(p.check_ir_output("ir").is_ok());
        assert!(p.check_disasm("disasm").is_ok());

        let stricter = p.with_ir_output(false);
        assert!(stricter.check_ir_output("ir").is_err());
        assert!(stricter.merge(p).is_err());
        assert_eq!(p.merge(stricter).expect("merge stricter"), stricter);

        let encoded = postcard::to_allocvec(&p).expect("encode");
        let decoded: AnalysisPolicy = postcard::from_bytes(&encoded).expect("decode");
        assert_eq!(decoded, p);

        #[cfg(feature = "std")]
        {
            let from_empty: AnalysisPolicy = serde_json::from_str("{}").expect("empty json");
            assert_eq!(from_empty, AnalysisPolicy::default());
        }
    }
}
