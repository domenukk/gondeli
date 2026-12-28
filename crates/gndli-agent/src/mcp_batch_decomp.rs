// SPDX-License-Identifier: MIT OR Apache-2.0
//! Budget-aware strongly-typed batch decompilation handler for MCP `decomp` / `decompile`.

use gndli_decomp::TrivialKind;
use serde::Serialize;

use crate::budget::{ResponseBudget, truncate_text_middle_out};
use crate::codec::format_hex_addr;
use crate::error::AgentError;
use crate::mcp_tools_dto::{DecompMetricsDto, SourceMapPair};
use crate::mcp_v2_args::DecompArgs;
use crate::session::ProjectSession;

/// Maximum number of function selectors accepted in a single batch `decompile` call.
pub const MAX_BATCH_DECOMPILE: usize = 64;

/// Reserve bytes for the outer batch JSON wrapper keys (`format`, `items`, `truncated`, etc.).
const BATCH_ENVELOPE_OVERHEAD: usize = 256;

/// Minimum remaining budget required to emit a clipped single batch item.
const MIN_CLIPPED_ITEM_BUDGET: usize = 64;

/// Single decompiled function item inside [`BatchDecompileResponse`].
#[derive(Clone, Debug, Serialize)]
pub(crate) struct BatchDecompileOkItem {
    pub selector: String,
    pub func: String,
    pub entry: String,
    pub trivial_kind: TrivialKind,
    pub code: String,
    pub metrics: DecompMetricsDto,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub source_map: Vec<SourceMapPair>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncated: Option<bool>,
}

/// Single failed function item inside [`BatchDecompileResponse`].
#[derive(Clone, Debug, Serialize)]
pub(crate) struct BatchDecompileErrItem {
    pub selector: String,
    pub error: String,
    pub code: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

/// Per-selector outcome inside [`BatchDecompileResponse`].
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum BatchDecompileItem {
    Ok(Box<BatchDecompileOkItem>),
    Err(BatchDecompileErrItem),
}

/// Strongly-typed response returned by batch `decompile` / `decomp`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct BatchDecompileResponse {
    pub batch: bool,
    pub format: String,
    pub requested: usize,
    pub returned: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub items: Vec<BatchDecompileItem>,
    pub omitted_count: usize,
    pub remaining_selectors: Vec<String>,
    pub truncated: bool,
}

/// Parse the selector array (`funcs` or `addrs`) if present; returns `None` for single-function mode.
pub(crate) fn extract_batch_selectors(
    args: &DecompArgs,
) -> Result<Option<Vec<String>>, AgentError> {
    let has_single = args.func.is_some() || args.addr.is_some();
    let has_funcs = args.funcs.is_some();
    let has_addrs = args.addrs.is_some();
    if !has_funcs && !has_addrs {
        return Ok(None);
    }
    if has_single {
        return Err(AgentError::InvalidArgument(
            "specify either `func`/`addr` (single) or `funcs`/`addrs` (batch), not both"
                .to_string(),
        ));
    }
    if has_funcs && has_addrs {
        return Err(AgentError::InvalidArgument(
            "specify at most one of `funcs` or `addrs`".to_string(),
        ));
    }
    let (key, raw_list): (&str, Vec<&str>) = if let Some(ref fs) = args.funcs {
        ("funcs", fs.iter().map(|s| s.as_str()).collect())
    } else if let Some(ref addrs) = args.addrs {
        ("addrs", addrs.iter().map(|a| a.as_str()).collect())
    } else {
        return Ok(None);
    };
    if raw_list.is_empty() {
        return Err(AgentError::InvalidArgument(format!(
            "`{key}` must contain at least one selector"
        )));
    }
    if raw_list.len() > MAX_BATCH_DECOMPILE {
        return Err(AgentError::InvalidArgument(format!(
            "`{key}` length {} exceeds maximum batch size of {MAX_BATCH_DECOMPILE}",
            raw_list.len()
        )));
    }
    let mut selectors = Vec::with_capacity(raw_list.len());
    for (idx, item) in raw_list.into_iter().enumerate() {
        if item.trim().is_empty() {
            return Err(AgentError::InvalidArgument(format!(
                "{key}[{idx}] must be a non-empty string or integer address"
            )));
        }
        selectors.push(item.to_string());
    }
    Ok(Some(selectors))
}

/// Decompile `selectors` in order while honoring `max_bytes` early (stopping before exceeding the
/// budget and returning `truncated: true` plus `remaining_selectors`).
pub(crate) fn run_batch_decompile(
    session: &ProjectSession,
    selectors: &[String],
    args: &DecompArgs,
    budget_cap: usize,
) -> Result<BatchDecompileResponse, AgentError> {
    let format = args.format.as_deref().unwrap_or("c");
    if format != "c" && format != "rs" {
        return Err(AgentError::InvalidArgument(format!(
            "unknown format `{format}` (expected c|rs)"
        )));
    }
    let include_crt = args.include_crt.unwrap_or(true);
    let wavefront = args.wavefront.unwrap_or(false);
    let emit_rust = format == "rs";
    if wavefront {
        let _all = session.decompile_program_wavefront(crate::session::DecompileAllOptions {
            emit_rust,
            include_crt,
        })?;
    }
    let view = session.view()?;
    let include_source_map = args.include_source_map.unwrap_or(false);
    let effective_budget =
        ResponseBudget::new(budget_cap, budget_cap).resolve(args.budget.max_bytes);
    let soft_limit = effective_budget.saturating_sub(BATCH_ENVELOPE_OVERHEAD);

    let mut items: Vec<BatchDecompileItem> = Vec::with_capacity(selectors.len());
    let mut remaining: Vec<String> = Vec::new();
    let mut used_bytes = 0usize;
    let mut succeeded = 0usize;
    let mut failed = 0usize;
    let mut truncated = false;

    for (idx, sel) in selectors.iter().enumerate() {
        if truncated {
            remaining.push(sel.clone());
            continue;
        }
        let (mut entry_item, is_ok) = match session.resolve_function(sel).and_then(|frec| {
            if !include_crt && gndli_decomp::classify_exemption(&frec, &view).is_some() {
                return Err(AgentError::InvalidArgument(format!(
                    "function `{sel}` is exempt CRT/thunk (pass include_crt=true to include)"
                )));
            }
            session
                .decompile_function_with_format(frec.id, emit_rust)
                .map(|out| (frec, out))
        }) {
            Ok((frec, out)) => {
                let code = if emit_rust {
                    out.rs_code.clone()
                } else {
                    out.c_code.clone()
                };
                let source_map = if include_source_map {
                    out.source_map
                        .spans
                        .iter()
                        .map(|sp| SourceMapPair(sp.line, format_hex_addr(sp.addr.offset)))
                        .collect()
                } else {
                    Vec::new()
                };
                (
                    BatchDecompileItem::Ok(Box::new(BatchDecompileOkItem {
                        selector: sel.clone(),
                        func: frec.name,
                        entry: format_hex_addr(frec.entry.offset),
                        trivial_kind: out.trivial_kind.clone(),
                        code,
                        metrics: DecompMetricsDto {
                            loc: out.metrics.loc,
                            goto_count: out.metrics.goto_count,
                            cyclomatic_complexity: out.metrics.cyclomatic_complexity,
                            cast_count: out.metrics.cast_count,
                            void_ptr_deref_count: None,
                            spurious_abi_temp_ratio: None,
                            collapsed_empty: None,
                        },
                        source_map,
                        truncated: None,
                    })),
                    true,
                )
            }
            Err(err) => (
                BatchDecompileItem::Err(BatchDecompileErrItem {
                    selector: sel.clone(),
                    error: err.to_string(),
                    code: err.code(),
                    hint: err.hint(),
                }),
                false,
            ),
        };

        let entry_len =
            serde_json::to_vec(&entry_item).map_or(usize::MAX, |b| b.len().saturating_add(1));
        if used_bytes.saturating_add(entry_len) > soft_limit {
            if items.is_empty() && soft_limit > MIN_CLIPPED_ITEM_BUDGET {
                clip_single_batch_item(&mut entry_item, soft_limit);
                used_bytes = serde_json::to_vec(&entry_item).map_or(soft_limit, |b| b.len());
                items.push(entry_item);
                if is_ok {
                    succeeded += 1;
                } else {
                    failed += 1;
                }
                truncated = idx + 1 < selectors.len() || entry_len > soft_limit;
                continue;
            }
            truncated = true;
            remaining.push(sel.clone());
            continue;
        }
        used_bytes = used_bytes.saturating_add(entry_len);
        items.push(entry_item);
        if is_ok {
            succeeded += 1;
        } else {
            failed += 1;
        }
    }

    Ok(BatchDecompileResponse {
        batch: true,
        format: format.to_string(),
        requested: selectors.len(),
        returned: items.len(),
        succeeded,
        failed,
        items,
        omitted_count: remaining.len(),
        remaining_selectors: remaining,
        truncated,
    })
}

fn clip_single_batch_item(item: &mut BatchDecompileItem, soft_limit: usize) {
    match item {
        BatchDecompileItem::Ok(ok) => {
            ok.source_map.clear();
            ok.truncated = Some(true);
            let orig_code = std::mem::take(&mut ok.code);
            let overhead = serde_json::to_vec(&*ok).map_or(soft_limit, |b| b.len());
            let code_cap = soft_limit.saturating_sub(overhead);
            ok.code = truncate_text_middle_out(&orig_code, code_cap);
        }
        BatchDecompileItem::Err(err) => {
            err.hint = None;
            let orig = std::mem::take(&mut err.error);
            let overhead = serde_json::to_vec(&*err).map_or(soft_limit, |b| b.len());
            let cap = soft_limit.saturating_sub(overhead);
            err.error = truncate_text_middle_out(&orig, cap);
        }
    }
}
