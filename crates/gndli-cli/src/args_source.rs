// SPDX-License-Identifier: MIT OR Apache-2.0
//! Scoped `gndli project source-audit` tier options (`--scope`, `--tier-a`, `--layouts`,
//! `--jni`, `--align`, `--allow-tier-b`, `--compile-commands`).

#![forbid(unsafe_code)]

use std::path::PathBuf;

use gndli_agent::sandbox::parse_strict_bool;
use gndli_agent::{SourceAlignArg, SourceAuditScope};

use crate::args::take_val;
use crate::error::CliError;

/// Maximum `--align` specifications accepted on one invocation.
pub const MAX_CLI_ALIGN_SPECS: usize = 1_024;

/// Scoped source-audit tier options shared by `project source-audit`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SourceTierCliOpts {
    /// Visibility scope (`--scope binary|source|both`, default `both`).
    pub scope: SourceAuditScope,
    /// Optional supplied Tier-A bundle JSON (`--tier-a FILE`).
    pub tier_a: Option<PathBuf>,
    /// Optional source struct layouts JSON array (`--layouts FILE`).
    pub layouts: Option<PathBuf>,
    /// Optional JNI linking inputs JSON (`--jni FILE`).
    pub jni: Option<PathBuf>,
    /// Explicit alignment requests (`--align FILE:LINE=FUNC`, repeatable).
    pub align: Vec<SourceAlignArg>,
    /// Explicit Tier-B hermetic build opt-in (`--allow-tier-b`; denied under `--secure`).
    pub allow_tier_b: bool,
    /// Tier-B compilation database (`--compile-commands FILE`; requires `--allow-tier-b`).
    pub compile_commands: Option<PathBuf>,
}

impl SourceTierCliOpts {
    /// Try to consume one tier flag; returns `Ok(false)` when `flag` is not a tier option.
    pub fn try_parse_flag(
        &mut self,
        flag: &str,
        inline: Option<&str>,
        iter: &mut std::slice::Iter<'_, String>,
    ) -> Result<bool, CliError> {
        match flag {
            "--scope" => {
                let raw = take_val(flag, inline, iter)?;
                self.scope = SourceAuditScope::parse(&raw)
                    .map_err(|err| CliError::usage(err.to_string()))?;
            }
            "--tier-a" => self.tier_a = Some(PathBuf::from(take_val(flag, inline, iter)?)),
            "--layouts" => self.layouts = Some(PathBuf::from(take_val(flag, inline, iter)?)),
            "--jni" => self.jni = Some(PathBuf::from(take_val(flag, inline, iter)?)),
            "--align" => {
                if self.align.len() >= MAX_CLI_ALIGN_SPECS {
                    return Err(CliError::usage(format!(
                        "--align exceeds maximum of {MAX_CLI_ALIGN_SPECS} entries"
                    )));
                }
                let raw = take_val(flag, inline, iter)?;
                self.align.push(
                    SourceAlignArg::parse_cli(&raw)
                        .map_err(|err| CliError::usage(err.to_string()))?,
                );
            }
            "--allow-tier-b" => {
                self.allow_tier_b = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
            }
            "--compile-commands" => {
                self.compile_commands = Some(PathBuf::from(take_val(flag, inline, iter)?));
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Validate cross-flag invariants after parsing.
    pub fn validate(&self) -> Result<(), CliError> {
        if self.compile_commands.is_some() && !self.allow_tier_b {
            return Err(CliError::usage(
                "--compile-commands requires explicit --allow-tier-b (Tier-B runs untrusted build commands)",
            ));
        }
        if self.scope == SourceAuditScope::Binary
            && (self.tier_a.is_some()
                || self.allow_tier_b
                || !self.align.is_empty()
                || self.layouts.is_some()
                || self.jni.is_some())
        {
            return Err(CliError::usage(
                "--scope binary excludes source stages; drop --tier-a/--align/--layouts/--jni/--allow-tier-b or use --scope source|both",
            ));
        }
        Ok(())
    }
}
