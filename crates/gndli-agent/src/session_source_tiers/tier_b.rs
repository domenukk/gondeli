// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host-only opt-in Tier-B hermetic `compile_commands.json` builds via [`TierBRunner`].
//!
//! Every invocation is fail-closed: denied under `--secure`, denied without explicit
//! `--allow-tier-b`, and each entry runs inside `bwrap` with the source tree mounted read-only.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_query::{MAX_SOURCE_BYTES, TierBRunner, TierBRunnerConfig, parse_compile_commands_json};

use super::dto::{TierBEntryDto, TierBReportDto, TierBRequest};
use crate::error::AgentError;
use crate::sandbox::SandboxMode;
use crate::session::read_regular_file_bounded_checked;

/// Maximum `compile_commands.json` entries executed per audit.
const MAX_TIER_B_ENTRIES: usize = 32;

/// Maximum stderr bytes retained per Tier-B entry in the report.
const MAX_TIER_B_STDERR_EXCERPT: usize = 512;

/// Monotonic sequence disambiguating concurrent scratch work directories.
static NEXT_WORK_SEQ: AtomicU64 = AtomicU64::new(0);

/// Scratch read-write work directory removed on drop.
struct TierBWorkDir {
    path: PathBuf,
    armed: bool,
}

impl TierBWorkDir {
    fn create() -> Result<Self, AgentError> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = NEXT_WORK_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("gndli-tier-b-{}-{nanos}-{seq}", std::process::id()));
        fs::create_dir(&path)?;
        Ok(Self { path, armed: true })
    }

    fn finish(mut self) -> Option<String> {
        self.armed = false;
        match fs::remove_dir_all(&self.path) {
            Ok(()) => None,
            Err(err) => Some(format!("{}: {err}", self.path.display())),
        }
    }
}

impl Drop for TierBWorkDir {
    fn drop(&mut self) {
        if self.armed {
            // HYGIENE: best-effort cleanup on early-return unwinding; `finish` reports failures.
            let _rm = fs::remove_dir_all(&self.path);
        }
    }
}

fn stderr_excerpt(raw: &[u8]) -> String {
    let take = raw.len().min(MAX_TIER_B_STDERR_EXCERPT);
    String::from_utf8_lossy(&raw[..take]).trim().to_string()
}

/// Parse `req.compile_commands` and run each bounded entry inside the hermetic `bwrap` sandbox.
pub(crate) fn run_tier_b(
    root: &Path,
    req: &TierBRequest,
    sandbox: SandboxMode,
) -> Result<TierBReportDto, AgentError> {
    super::check_tier_b_allowed(req, sandbox)?;
    let raw = read_regular_file_bounded_checked(&req.compile_commands, MAX_SOURCE_BYTES, sandbox)?;
    let text = String::from_utf8(raw).map_err(|err| {
        AgentError::InvalidArgument(format!("compile_commands.json is not UTF-8: {err}"))
    })?;
    let entries = parse_compile_commands_json(&text)?;
    let runner = TierBRunner::new(TierBRunnerConfig {
        secure: sandbox.is_secure(),
        allow_untrusted_build: req.allow_untrusted_build,
        ..TierBRunnerConfig::default()
    });
    let work = TierBWorkDir::create()?;
    let mut report = TierBReportDto {
        compile_commands: req.compile_commands.display().to_string(),
        entries_total: entries.len(),
        ..TierBReportDto::default()
    };
    for entry in entries.iter().take(MAX_TIER_B_ENTRIES) {
        let dto = match runner.run_compile_entry(root, &work.path, entry) {
            Ok(out) => TierBEntryDto {
                file: entry.file.clone(),
                ok: out.exit_code == 0 && !out.timed_out,
                exit_code: Some(out.exit_code),
                timed_out: out.timed_out,
                stderr_excerpt: stderr_excerpt(&out.stderr),
                error: None,
            },
            Err(err) => TierBEntryDto {
                file: entry.file.clone(),
                ok: false,
                exit_code: None,
                timed_out: false,
                stderr_excerpt: String::new(),
                error: Some(err.to_string()),
            },
        };
        if dto.ok {
            report.succeeded += 1;
        }
        report.entries_run += 1;
        report.entries.push(dto);
    }
    report.cleanup_error = work.finish();
    Ok(report)
}
