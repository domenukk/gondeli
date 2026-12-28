//! Closed-loop compilation repair (`parse_compiler_diagnostics` + `plan_and_apply_compile_repair`)
//! reopening affected functions and callers in [`crate::WavefrontScheduler`].

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, DecodeProblemKind, DecodeProblemReport, FixupId, FuncId};
use serde::{Deserialize, Serialize};

use crate::error::AgentError;
use crate::session::ProjectSession;

/// Single normalized compiler diagnostic extracted from GCC/Clang or `rustc` stderr.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompileDiagnostic {
    /// Source file label as reported by the compiler.
    pub file: String,
    /// 1-based line number (`0` if unavailable).
    pub line: u32,
    /// 1-based column number (`0` if unavailable).
    pub col: u32,
    /// Severity (`"error"` or `"warning"`).
    pub severity: String,
    /// Optional compiler error code (e.g. `"E0308"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Diagnostic message body.
    pub message: String,
}

/// Parse deterministic [`CompileDiagnostic`] entries from GCC/Clang and `rustc` stderr output.
#[must_use]
pub fn parse_compiler_diagnostics(stderr: &str) -> Vec<CompileDiagnostic> {
    let mut out = Vec::new();
    let lines: Vec<&str> = stderr.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i].trim_end();
        // rustc format: `error[E0308]: mismatched types` followed by ` --> file.rs:12:5`
        if let Some(rest) = line
            .strip_prefix("error")
            .or_else(|| line.strip_prefix("warning"))
        {
            let severity = if line.starts_with("error") {
                "error"
            } else {
                "warning"
            };
            let (code, msg_opt) = if let Some(bracket) = rest.strip_prefix('[') {
                if let Some((c, after)) = bracket.split_once("]:") {
                    (Some(c.to_string()), Some(after.trim()))
                } else {
                    (None, None)
                }
            } else {
                (None, rest.strip_prefix(':').map(str::trim))
            };
            if let Some(msg) = msg_opt
                && let Some(next_line) = lines.get(i + 1)
                && let Some(loc) = next_line.trim_start().strip_prefix("-->")
                && let Some((file, ln, col)) = parse_file_line_col(loc.trim())
            {
                out.push(CompileDiagnostic {
                    file,
                    line: ln,
                    col,
                    severity: severity.to_string(),
                    code,
                    message: msg.to_string(),
                });
                i += 2;
                continue;
            }
        }
        // GCC/Clang format: `file.c:12:5: error: undeclared identifier`
        if let Some((loc_part, severity, msg)) = split_gcc_diagnostic(line)
            && let Some((file, ln, col)) = parse_file_line_col(loc_part)
        {
            out.push(CompileDiagnostic {
                file,
                line: ln,
                col,
                severity: severity.to_string(),
                code: None,
                message: msg.to_string(),
            });
        }
        i += 1;
    }
    out
}

fn split_gcc_diagnostic(line: &str) -> Option<(&str, &'static str, &str)> {
    for (marker, sev) in [
        (": fatal error:", "error"),
        (": error:", "error"),
        (": warning:", "warning"),
    ] {
        if let Some((left, right)) = line.split_once(marker) {
            return Some((left.trim(), sev, right.trim()));
        }
    }
    None
}

fn parse_file_line_col(raw: &str) -> Option<(String, u32, u32)> {
    let mut parts = raw.rsplitn(3, ':');
    let last = parts.next()?.trim();
    let mid = parts.next()?.trim();
    if let Some(first) = parts.next()
        && let (Ok(col), Ok(ln)) = (last.parse::<u32>(), mid.parse::<u32>())
    {
        return Some((first.trim().to_string(), ln, col));
    }
    if let Ok(ln) = last.parse::<u32>() {
        return Some((mid.to_string(), ln, 0));
    }
    None
}

/// Summary emitted by [`ProjectSession::plan_and_apply_compile_repair`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepairPlan {
    /// All parsed compiler diagnostics.
    pub diagnostics: Vec<CompileDiagnostic>,
    /// Error-severity diagnostics count.
    pub error_count: usize,
    /// Functions mapped from diagnostics (including evicted `decomp_cache` entries).
    pub affected_funcs: Vec<FuncId>,
    /// Guest addresses mapped from diagnostics.
    pub affected_addrs: Vec<Address>,
    /// Functions reopened in `WavefrontScheduler` (includes callers when available).
    pub reopened_funcs: Vec<FuncId>,
    /// Decode-problem report IDs filed with `StewardBarrier`.
    pub problem_ids: Vec<FixupId>,
    /// Error diagnostics that could not be mapped to any address or function.
    pub unresolved_errors: usize,
}

impl ProjectSession {
    /// Parse compiler stderr diagnostics, map errors back to guest addresses/functions via
    /// `line_map` (and fallback function-name mentions), evict stale `decomp_cache` entries,
    /// record [`DecodeProblemReport`]s on the steward barrier, and optionally reopen the
    /// affected functions and their callers inside the active [`crate::WavefrontScheduler`].
    pub fn plan_and_apply_compile_repair(
        &self,
        stderr: &str,
        line_map: &BTreeMap<(String, u32), Address>,
        reopen_wavefront: bool,
    ) -> Result<RepairPlan, AgentError> {
        let diagnostics = parse_compiler_diagnostics(stderr);
        let mut inner = self.lock()?;
        let view = inner.view()?;
        let rev = view.revision();

        let mut error_count = 0usize;
        let mut unresolved_errors = 0usize;
        let mut affected_addrs = BTreeSet::new();
        let mut affected_funcs = gndli_core::new_fast_set();
        let mut problem_ids = Vec::new();

        for diag in &diagnostics {
            if diag.severity != "error" {
                continue;
            }
            error_count += 1;
            let mapped_addr = line_map
                .get(&(diag.file.clone(), diag.line))
                .copied()
                .or_else(|| {
                    let base = std::path::Path::new(&diag.file)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(&diag.file);
                    line_map.get(&(base.to_string(), diag.line)).copied()
                });
            let func_hit = if let Some(addr) = mapped_addr {
                view.function_at(addr).or_else(|| {
                    view.functions().find(|f| {
                        f.entry.space == addr.space
                            && addr.offset >= f.entry.offset
                            && f.size
                                .is_some_and(|sz| addr.offset < f.entry.offset.saturating_add(sz))
                    })
                })
            } else {
                view.functions()
                    .find(|f| !f.name.is_empty() && diag.message.contains(&f.name))
            };

            let target_addr = mapped_addr.or_else(|| func_hit.map(|f| f.entry));
            let Some(addr) = target_addr else {
                unresolved_errors += 1;
                continue;
            };
            let _ia = affected_addrs.insert(addr);
            if let Some(f) = func_hit {
                let _if = affected_funcs.insert(f.id);
                let _ia2 = affected_addrs.insert(f.entry);
            }
            let saved = inner.fixups.report_decode_problem(DecodeProblemReport {
                id: FixupId(0),
                target_id: None,
                addr,
                func_id: func_hit.map(|f| f.id),
                raw_bytes: Vec::new(),
                kind: DecodeProblemKind::Other,
                detail: format!("{}:{}: {}", diag.file, diag.line, diag.message),
                suggested_loader_fixup: None,
                suggested_spec_fixup: None,
                reported_by: "compile_repair".to_string(),
            });
            problem_ids.push(saved.id);
        }

        for &fid in &affected_funcs {
            let _rem = inner.decomp_cache.remove(&(rev, fid));
            let _rem_r = inner.decomp_cache_has_rust.remove(&(rev, fid));
        }

        let mut reopen_entries = affected_addrs.clone();
        for &fid in &affected_funcs {
            if let Some(f) = view.function(fid) {
                let _ins = reopen_entries.insert(f.entry);
            }
        }
        let callers = inner.collect_callers_of(rev, &view, &reopen_entries);
        for &cid in &callers {
            let _rem = inner.decomp_cache.remove(&(rev, cid));
            let _rem_r = inner.decomp_cache_has_rust.remove(&(rev, cid));
            if let Some(f) = view.function(cid) {
                let _ins = reopen_entries.insert(f.entry);
            }
        }

        let reopened_funcs = if reopen_wavefront
            && !reopen_entries.is_empty()
            && let Some((_, ref sched)) = inner.wavefront
        {
            sched.reopen_addrs(&reopen_entries)?
        } else {
            Vec::new()
        };

        let mut affected_funcs_vec: Vec<FuncId> = affected_funcs.into_iter().collect();
        affected_funcs_vec.sort();
        Ok(RepairPlan {
            diagnostics,
            error_count,
            affected_funcs: affected_funcs_vec,
            affected_addrs: affected_addrs.into_iter().collect(),
            reopened_funcs,
            problem_ids,
            unresolved_errors,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gcc_and_rustc_diagnostics() {
        let stderr = "\
gndli_export.c:42:13: error: undeclared identifier 'x'\n\
gndli_export.c:50:1: warning: unused variable 'y'\n\
error[E0308]: mismatched types\n\
  --> gndli_export.rs:17:9\n\
   |\n\
17 |     foo(1);\n";
        let diags = parse_compiler_diagnostics(stderr);
        assert_eq!(diags.len(), 3);
        assert_eq!(diags[0].file, "gndli_export.c");
        assert_eq!(diags[0].line, 42);
        assert_eq!(diags[0].severity, "error");
        assert_eq!(diags[1].severity, "warning");
        assert_eq!(diags[2].file, "gndli_export.rs");
        assert_eq!(diags[2].line, 17);
        assert_eq!(diags[2].code.as_deref(), Some("E0308"));
    }
}
