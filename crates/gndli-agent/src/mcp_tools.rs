//! Strongly-typed MCP v2 read, query, verification, and binary-loading tool handlers.

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

use gndli_core::DEFAULT_RAM_SPACE;
use gndli_decomp::{SliceBudget, slice_mid_function};
use gndli_loader::{ArchiveImportStats, LoadOptions};
use gndli_query::{ConcolicConfig, PromotionConfig, QueryBudget};
use serde::Serialize;

use crate::budget::{Page, ResponseBudget, paginate};
use crate::codec::{
    encode_hex, format_hex_addr, parse_arch, parse_endian, parse_qualified_address,
};
use crate::error::{AgentError, SANDBOX_VIOLATION_PREFIX};
use crate::ground::ground_finding_identifiers;
use crate::mcp_batch_decomp::{
    BatchDecompileResponse, extract_batch_selectors, run_batch_decompile,
};
use crate::mcp_tools_args::{
    CweScanArgs, ListFunctionsArgs, ListSegmentsArgs, ListStringsArgs, ListSymbolsArgs,
    LoadBinaryArgs, ReadBytesArgs, RunGndqlArgs, SourceOverlayArgs, SymbexReachArgs,
    VerifyRungsArgs,
};
use crate::mcp_tools_dto::{
    CweFindingItemDto, CweScanResponse, DecompMetricsDto, DecompSliceMetaDto, DecompileAllItemDto,
    DecompileAllResponse, DecompileSingleResponse, DisasmResponse, FunctionItemDto, GndqlResultDto,
    LoadBinaryResponse, OverlayAddrQueryDto, OverlayCommentDto, OverlayFindingDto, OverlayLineDto,
    OverlayLineQueryDto, ReadBytesResponse, RunGndqlResponse, SegmentItemDto, SourceMapPair,
    SourceOverlayAddrResponse, SourceOverlayFullResponse, SourceOverlayLineResponse,
    SymbexReachResponse, SymbexWitnessDto, SymbolItemDto, VerifyRungOutcomeDto,
    VerifyRungsResponse,
};
use crate::mcp_v2_args::{DecompArgs, DisasmArgs};
use crate::sandbox::{SandboxMode, SmtBackend};
use crate::session::{IsaFeaturesDto, MAX_READ_BYTES, ProjectSession, StringEntry};
use crate::types_parse::format_type_brief;

const DEFAULT_FUNCTIONS_LIMIT: usize = 50;
const DEFAULT_LIST_LIMIT: usize = 100;
const MAX_LIST_LIMIT: usize = 500;
const DEFAULT_STRING_MIN_LEN: usize = 4;
const DEFAULT_DISASM_COUNT: usize = 100;
const DEFAULT_SLICE_MAX_OPS: usize = 256;
const MAX_GNDQL_LIMIT: usize = 10_000;
const MAX_GNDQL_ITERS: usize = 10_000;
const MAX_GNDQL_FACTS: usize = 1_000_000;
const MAX_SYMBEX_PATHS: usize = 4_096;
const MAX_SYMBEX_DEPTH: usize = 512;
const MAX_SYMBEX_TIMEOUT_MS: u64 = 30_000;

/// Polymorphic strongly-typed response for `decompile` / `decomp`.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum DecompileToolResponse {
    Single(Box<DecompileSingleResponse>),
    All(DecompileAllResponse),
    Batch(BatchDecompileResponse),
}

/// Polymorphic strongly-typed response for `source_overlay`.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum SourceOverlayToolResponse {
    Line(SourceOverlayLineResponse),
    Addr(SourceOverlayAddrResponse),
    Full(SourceOverlayFullResponse),
}

/// Resolve the requested [`SmtBackend`] from optional Z3 / Bitwuzla flags.
pub(crate) fn resolve_smt_backend(
    use_z3: Option<bool>,
    z3: Option<bool>,
    use_bitwuzla: Option<bool>,
    bitwuzla: Option<bool>,
) -> Result<SmtBackend, AgentError> {
    let want_z3 = use_z3.unwrap_or(false) || z3.unwrap_or(false);
    let want_bw = use_bitwuzla.unwrap_or(false) || bitwuzla.unwrap_or(false);
    if want_z3 && want_bw {
        return Err(AgentError::InvalidArgument(
            "specify at most one of `use_z3` or `use_bitwuzla`".to_string(),
        ));
    }
    Ok(if want_bw {
        SmtBackend::Bitwuzla
    } else if want_z3 {
        SmtBackend::Z3
    } else {
        SmtBackend::PureRust
    })
}

/// Load a binary into `session`, enforcing `--secure` restrictions on `sleigh_dir` / `cache_dir`
/// overrides and regular-file input checks.
pub(crate) fn tool_load_binary(
    session: &ProjectSession,
    args: &LoadBinaryArgs,
    sandbox: SandboxMode,
) -> Result<LoadBinaryResponse, AgentError> {
    let eff_sandbox = crate::sandbox::strict_meet_sandbox(sandbox, session.sandbox_mode()?);
    if let Some(sd) = args.sleigh_dir.as_deref() {
        if eff_sandbox.is_secure() && !sd.trim().is_empty() {
            return Err(AgentError::InvalidArgument(format!(
                "{SANDBOX_VIOLATION_PREFIX}overriding `sleigh_dir` via MCP is forbidden in --secure mode"
            )));
        }
        session.set_sleigh_dir(if sd.is_empty() {
            None
        } else {
            Some(PathBuf::from(sd))
        })?;
    }
    if let Some(cd) = args.cache_dir.as_deref() {
        if eff_sandbox.is_secure() && !cd.trim().is_empty() {
            return Err(AgentError::InvalidArgument(format!(
                "{SANDBOX_VIOLATION_PREFIX}overriding `cache_dir` via MCP is forbidden in --secure mode"
            )));
        }
        session.set_cache_dir(if cd.is_empty() {
            None
        } else {
            Some(PathBuf::from(cd))
        })?;
    }
    if let Some(ld) = args.lift_cache_dir.as_deref() {
        let dir = if ld.is_empty() {
            None
        } else {
            Some(PathBuf::from(ld))
        };
        session.set_lift_cache_dir_in_sandbox(dir, eff_sandbox)?;
    }
    let bytes = args.input.read_bytes_checked(eff_sandbox)?;
    let base_addr = match args.base.as_ref() {
        Some(b) => Some(b.parse_u64()?),
        None => None,
    };
    let mut opts = LoadOptions {
        base_addr,
        ..LoadOptions::default()
    };
    if let Some(a) = args.arch.as_deref() {
        opts.arch = Some(parse_arch(a)?);
    }
    if let Some(e) = args.endian.as_deref() {
        opts.endian = Some(parse_endian(e)?);
    }
    if let Some(dw) = args.load_dwarf {
        opts.load_dwarf = dw;
        opts.load_dwarf_lines = dw;
    }
    if let Some(pdb) = args.pdb_path.as_deref().filter(|s| !s.is_empty()) {
        #[cfg(not(target_arch = "wasm32"))]
        if !gndli_loader::set_optional_pdb_path(&mut opts, PathBuf::from(pdb)) {
            return Err(AgentError::Unsupported(
                "PDB loading requires building `gndli-loader` with `--features pdb`".to_string(),
            ));
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _unused = pdb;
            return Err(AgentError::Unsupported(
                "PDB file loading is unsupported on wasm32".to_string(),
            ));
        }
    }
    let auto_isa = args.auto_isa.unwrap_or(true);
    let (report, isa_loaded, isa_note) = session.load_binary_bytes(&bytes, &opts, auto_isa)?;
    let type_archives = apply_typed_load_binary_type_archives(session, args)?;
    let rev = session.revision().unwrap_or(report.revision);
    let entry_points: Vec<String> = report
        .entry_points
        .iter()
        .map(|a| format_hex_addr(a.offset))
        .collect();
    Ok(LoadBinaryResponse {
        format: report.format.to_string(),
        arch: report.arch.to_string(),
        endian: report.endian.to_string(),
        isa_features: IsaFeaturesDto {
            bits: report.isa_features.bits(),
            names: report
                .isa_features
                .names()
                .into_iter()
                .map(str::to_string)
                .collect(),
            display: report.isa_features.to_string(),
        },
        base_addr: format_hex_addr(report.base_addr),
        entry_points,
        segments: report.segment_count,
        symbols: report.symbol_count,
        functions: report.function_count,
        relocations: report.reloc_count,
        packer: report.packer,
        diagnostics: report.diagnostics.len(),
        revision: rev.seq,
        digest: rev.digest_hex(),
        isa_loaded,
        isa_note,
        type_archives,
    })
}

fn apply_typed_load_binary_type_archives(
    session: &ProjectSession,
    args: &LoadBinaryArgs,
) -> Result<Vec<ArchiveImportStats>, AgentError> {
    #[cfg(not(target_arch = "wasm32"))]
    let mut imported = Vec::new();
    #[cfg(target_arch = "wasm32")]
    let imported = Vec::new();
    if let Some(dir) = args.type_archive_dir.as_deref() {
        session.set_type_archive_dir(if dir.is_empty() {
            None
        } else {
            Some(PathBuf::from(dir))
        })?;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(ref paths) = args.type_archives {
            for p in paths {
                imported.push(session.import_type_archive_file(Path::new(p), None)?);
            }
        }
        let has_dir = args
            .type_archive_dir
            .as_deref()
            .is_some_and(|s| !s.is_empty());
        let auto_types = args.auto_types.or(args.auto).unwrap_or(has_dir);
        if auto_types {
            imported.extend(session.auto_load_type_archives(None)?);
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        if args.type_archives.is_some() || args.auto_types == Some(true) || args.auto == Some(true)
        {
            return Err(AgentError::Unsupported(
                "filesystem type-archive loading is unsupported on wasm32".to_string(),
            ));
        }
    }
    Ok(imported)
}

pub(crate) fn tool_list_functions(
    session: &ProjectSession,
    args: &ListFunctionsArgs,
) -> Result<Page<FunctionItemDto>, AgentError> {
    let view = session.view()?;
    let filter = args.filter.as_deref().map(str::to_ascii_lowercase);
    let addr_filter = match args.addr.as_ref() {
        Some(a) => Some(a.parse_u64()?),
        None => None,
    };
    let min_size = args.min_size.unwrap_or(0);
    let mut fns: Vec<_> = view
        .functions()
        .filter(|f| addr_filter.is_none_or(|a| f.entry.offset == a))
        .filter(|f| f.size.unwrap_or(0) >= min_size)
        .filter(|f| {
            filter
                .as_ref()
                .is_none_or(|n| f.name.to_ascii_lowercase().contains(n))
        })
        .collect();
    fns.sort_by_key(|f| (f.entry, f.id));
    let page = paginate(
        &fns,
        args.cursor.as_deref(),
        args.limit,
        DEFAULT_FUNCTIONS_LIMIT,
        MAX_LIST_LIMIT,
    )?;
    let items: Vec<FunctionItemDto> = page
        .items
        .into_iter()
        .map(|f| FunctionItemDto {
            id: f.id.0,
            name: f.name.clone(),
            entry: format_hex_addr(f.entry.offset),
            size: f.size,
            is_thunk: f.is_thunk,
            is_noreturn: f.is_noreturn,
            signature: f
                .signature
                .map(|tid| format_type_brief(view.types(), tid, 0)),
        })
        .collect();
    Ok(Page {
        items,
        total: page.total,
        next_cursor: page.next_cursor,
        truncated: page.truncated,
    })
}

pub(crate) fn tool_list_symbols(
    session: &ProjectSession,
    args: &ListSymbolsArgs,
) -> Result<Page<SymbolItemDto>, AgentError> {
    let view = session.view()?;
    let kind_filter = args.kind.as_deref().map(str::to_ascii_lowercase);
    let filter = args.filter.as_deref().map(str::to_ascii_lowercase);
    let addr_filter = match args.addr.as_ref() {
        Some(a) => Some(a.parse_u64()?),
        None => None,
    };
    let mut syms: Vec<_> = view
        .symbols()
        .filter(|s| addr_filter.is_none_or(|a| s.addr.offset == a))
        .filter(|s| {
            kind_filter
                .as_ref()
                .is_none_or(|k| s.kind.to_string().eq_ignore_ascii_case(k))
        })
        .filter(|s| {
            filter
                .as_ref()
                .is_none_or(|n| s.name.to_ascii_lowercase().contains(n))
        })
        .collect();
    syms.sort_by_key(|s| (s.addr, s.id));
    let page = paginate(
        &syms,
        args.cursor.as_deref(),
        args.limit,
        DEFAULT_LIST_LIMIT,
        MAX_LIST_LIMIT,
    )?;
    let items: Vec<SymbolItemDto> = page
        .items
        .into_iter()
        .map(|s| SymbolItemDto {
            id: s.id.0,
            name: s.name.clone(),
            addr: format_hex_addr(s.addr.offset),
            size: s.size,
            kind: s.kind.to_string(),
            ty: s.ty.map(|tid| format_type_brief(view.types(), tid, 0)),
            provenance: s.provenance.kind.to_string(),
        })
        .collect();
    Ok(Page {
        items,
        total: page.total,
        next_cursor: page.next_cursor,
        truncated: page.truncated,
    })
}

pub(crate) fn tool_list_strings(
    session: &ProjectSession,
    args: &ListStringsArgs,
) -> Result<Page<StringEntry>, AgentError> {
    let min_len = args.min_len.unwrap_or(DEFAULT_STRING_MIN_LEN);
    let all = session.list_strings(min_len, args.filter.as_deref())?;
    paginate(
        &all,
        args.cursor.as_deref(),
        args.limit,
        DEFAULT_LIST_LIMIT,
        MAX_LIST_LIMIT,
    )
}

pub(crate) fn tool_list_segments(
    session: &ProjectSession,
    args: &ListSegmentsArgs,
) -> Result<Page<SegmentItemDto>, AgentError> {
    let view = session.view()?;
    let all: Vec<SegmentItemDto> = view
        .segments()
        .map(|s| SegmentItemDto {
            name: s.name.clone(),
            space: s.range.space.0,
            start: format_hex_addr(s.range.start),
            end: format_hex_addr(s.range.end),
            size: s.range.len(),
            initialized_len: s.initialized_len,
            zero_fill: s.zero_fill,
            perms: s.perms.to_string(),
        })
        .collect();
    paginate(
        &all,
        args.cursor.as_deref(),
        args.limit,
        DEFAULT_LIST_LIMIT,
        MAX_LIST_LIMIT,
    )
}

pub(crate) fn tool_read_bytes(
    session: &ProjectSession,
    args: &ReadBytesArgs,
) -> Result<ReadBytesResponse, AgentError> {
    let view = session.view()?;
    let default_space = view.default_space().map_or(DEFAULT_RAM_SPACE, |s| s.id);
    if args.len == 0 || args.len > MAX_READ_BYTES {
        return Err(AgentError::InvalidArgument(format!(
            "`len` must be in 1..={MAX_READ_BYTES} (got {})",
            args.len
        )));
    }
    let addr = parse_qualified_address(args.addr.as_str(), default_space)?;
    let bytes = view.read_bytes(addr, args.len)?;
    let ascii: String = bytes
        .iter()
        .map(|&b| {
            if (0x20..=0x7e).contains(&b) {
                b as char
            } else {
                '.'
            }
        })
        .collect();
    Ok(ReadBytesResponse {
        addr: format_hex_addr(addr.offset),
        len: bytes.len(),
        hex: encode_hex(&bytes),
        ascii,
    })
}

pub(crate) fn tool_disasm(
    session: &ProjectSession,
    args: &DisasmArgs,
) -> Result<DisasmResponse, AgentError> {
    let func = args.func.as_ref().map(|s| s.as_str());
    let addr = args.addr.as_ref().map(|a| a.as_str());
    let count = args.count.unwrap_or(DEFAULT_DISASM_COUNT);
    let lines = session.disasm(func, addr, count)?;
    Ok(DisasmResponse {
        count: lines.len(),
        instructions: lines,
    })
}

pub(crate) fn tool_decompile(
    session: &ProjectSession,
    args: &DecompArgs,
    budget_cap: usize,
) -> Result<DecompileToolResponse, AgentError> {
    if let Some(selectors) = extract_batch_selectors(args)? {
        let cap = ResponseBudget::new(budget_cap, budget_cap).resolve(args.budget.max_bytes);
        return run_batch_decompile(session, &selectors, args, cap)
            .map(DecompileToolResponse::Batch);
    }
    let sel = args
        .func
        .as_ref()
        .map(|s| s.as_str().to_string())
        .or_else(|| args.addr.as_ref().map(|a| a.as_str().to_string()))
        .ok_or_else(|| {
            AgentError::InvalidArgument("decompile requires `func` or `addr`".to_string())
        })?;
    let format = args.format.as_deref().unwrap_or("c");
    if format != "c" && format != "rs" {
        return Err(AgentError::InvalidArgument(format!(
            "unknown format `{format}` (expected c|rs)"
        )));
    }
    let emit_rust = format == "rs";
    let include_crt = args.include_crt.unwrap_or(false);
    if sel.eq_ignore_ascii_case("all") {
        let view = session.view()?;
        let outputs = session.decompile_program_wavefront(crate::session::DecompileAllOptions {
            emit_rust,
            include_crt,
        })?;
        let items: Vec<DecompileAllItemDto> = outputs
            .into_iter()
            .map(|(entry, out)| {
                let name = view
                    .function_at(entry)
                    .map_or_else(|| format!("sub_{:x}", entry.offset), |f| f.name.clone());
                let code = if emit_rust {
                    out.rs_code.clone()
                } else {
                    out.c_code.clone()
                };
                DecompileAllItemDto {
                    func: name,
                    entry: format_hex_addr(entry.offset),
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
                }
            })
            .collect();
        return Ok(DecompileToolResponse::All(DecompileAllResponse {
            batch: true,
            format: format.to_string(),
            include_crt,
            returned: items.len(),
            items,
            truncated: false,
        }));
    }
    let frec = session.resolve_function(&sel)?;
    let out = if args.wavefront.unwrap_or(false) {
        let all = session.decompile_program_wavefront(crate::session::DecompileAllOptions {
            emit_rust,
            include_crt: true,
        })?;
        match all.get(&frec.entry) {
            Some(found) => Arc::clone(found),
            None => session.decompile_function_with_format(frec.id, emit_rust)?,
        }
    } else {
        session.decompile_function_with_format(frec.id, emit_rust)?
    };
    let raw_code = if emit_rust {
        out.rs_code.as_str()
    } else {
        out.c_code.as_str()
    };

    let mut slice_meta: Option<DecompSliceMetaDto> = None;
    let mut slice_count: Option<usize> = None;
    let mut code = raw_code.to_string();

    if args.slice_index.is_some() || args.max_slice_ops.is_some() {
        let mid = session.build_mid_for_func(frec.id)?;
        let budget = SliceBudget {
            max_bytes: None,
            max_ops: args.max_slice_ops.or(Some(DEFAULT_SLICE_MAX_OPS)),
        };
        let slices = slice_mid_function(&mid, budget);
        slice_count = Some(slices.len());
        if let Some(idx) = args.slice_index {
            let sl = slices.get(idx).ok_or_else(|| {
                AgentError::InvalidArgument(format!(
                    "slice_index {idx} out of range (slice_count={})",
                    slices.len()
                ))
            })?;
            let ranges: Vec<_> = sl
                .blocks
                .iter()
                .filter_map(|bid| mid.blocks.get(bid).map(|b| b.origin_range))
                .collect();
            let mut keep_lines: gndli_core::FastSet<u32> = gndli_core::new_fast_set();
            let _ins = keep_lines.insert(1);
            for sp in &out.source_map.spans {
                if ranges.iter().any(|r| r.contains(sp.addr)) {
                    let _i = keep_lines.insert(sp.line);
                }
            }
            if keep_lines.len() > 1 {
                let filtered: Vec<&str> = raw_code
                    .lines()
                    .enumerate()
                    .filter(|(i, _)| keep_lines.contains(&((i + 1) as u32)))
                    .map(|(_, line)| line)
                    .collect();
                code = filtered.join("\n");
            }
            slice_meta = Some(DecompSliceMetaDto {
                index: sl.index,
                start_addr: format_hex_addr(sl.start_addr.offset),
                blocks: sl.blocks.iter().map(|b| b.0).collect(),
                total_bytes: sl.total_bytes,
                total_ops: sl.total_ops,
                external_out_edges: sl.external_out_edges.iter().map(|b| b.0).collect(),
                exceeds_single_block_budget: sl.exceeds_single_block_budget,
            });
        }
    }

    let include_source_map = args.include_source_map.unwrap_or(true);
    let compact_map: Vec<SourceMapPair> = if include_source_map {
        out.source_map
            .spans
            .iter()
            .map(|sp| SourceMapPair(sp.line, format_hex_addr(sp.addr.offset)))
            .collect()
    } else {
        Vec::new()
    };

    Ok(DecompileToolResponse::Single(Box::new(
        DecompileSingleResponse {
            func: frec.name,
            entry: format_hex_addr(frec.entry.offset),
            format: format.to_string(),
            trivial_kind: out.trivial_kind.clone(),
            code,
            metrics: DecompMetricsDto {
                loc: out.metrics.loc,
                goto_count: out.metrics.goto_count,
                cyclomatic_complexity: out.metrics.cyclomatic_complexity,
                cast_count: out.metrics.cast_count,
                void_ptr_deref_count: Some(out.metrics.void_ptr_deref_count),
                spurious_abi_temp_ratio: Some(out.metrics.spurious_abi_temp_ratio),
                collapsed_empty: Some(out.metrics.collapsed_empty),
            },
            source_map: compact_map,
            slice_count,
            slice: slice_meta,
            truncated: false,
        },
    )))
}

pub(crate) fn tool_source_overlay(
    session: &ProjectSession,
    args: &SourceOverlayArgs,
) -> Result<SourceOverlayToolResponse, AgentError> {
    let sel =
        args.func.as_ref().map(|s| s.as_str()).ok_or_else(|| {
            AgentError::InvalidArgument("source_overlay requires `func`".to_string())
        })?;
    let view = session.view()?;
    let default_space = view.default_space().map_or(DEFAULT_RAM_SPACE, |s| s.id);
    let frec = session.resolve_function(sel)?;
    let overlay = session.source_overlay(frec.id)?;

    if let Some(line_no) = args.line {
        let info = overlay
            .line_info(line_no)
            .ok_or_else(|| AgentError::NotFound {
                kind: "line",
                id: line_no.to_string(),
            })?;
        let line_dto = overlay_line_to_dto(info);
        return Ok(SourceOverlayToolResponse::Line(SourceOverlayLineResponse {
            func: overlay.func_name,
            entry: format_hex_addr(overlay.func_entry.offset),
            query: OverlayLineQueryDto { line: line_no },
            line: line_dto,
        }));
    }

    if let Some(ref addr_val) = args.addr {
        let target = parse_qualified_address(addr_val.as_str(), default_space)?;
        let matching_lines = overlay.lines_for_addr(target).to_vec();
        let line_objs: Vec<OverlayLineDto> = matching_lines
            .iter()
            .filter_map(|&ln| overlay.line_info(ln).map(overlay_line_to_dto))
            .collect();
        return Ok(SourceOverlayToolResponse::Addr(SourceOverlayAddrResponse {
            func: overlay.func_name,
            entry: format_hex_addr(overlay.func_entry.offset),
            query: OverlayAddrQueryDto {
                addr: format_hex_addr(target.offset),
            },
            matching_lines,
            lines: line_objs,
        }));
    }

    let lines: Vec<OverlayLineDto> = overlay.lines.iter().map(overlay_line_to_dto).collect();
    let addr_to_lines: BTreeMap<String, Vec<u32>> = overlay
        .addr_to_lines
        .iter()
        .map(|(a, ls)| (format_hex_addr(a.offset), ls.clone()))
        .collect();
    Ok(SourceOverlayToolResponse::Full(SourceOverlayFullResponse {
        func: overlay.func_name,
        entry: format_hex_addr(overlay.func_entry.offset),
        line_count: lines.len(),
        lines,
        addr_to_lines,
        truncated: false,
    }))
}

fn overlay_line_to_dto(line: &crate::overlay::OverlayLine) -> OverlayLineDto {
    OverlayLineDto {
        line: line.line,
        text: line.text.clone(),
        addrs: line
            .addrs
            .iter()
            .map(|a| format_hex_addr(a.offset))
            .collect(),
        ttd_hits: line.ttd_hits,
        findings: line
            .findings
            .iter()
            .map(|f| OverlayFindingDto {
                id: f.id.clone(),
                rule_id: f.rule_id.clone(),
                cwe: f.cwe.clone(),
                severity: f.severity.to_string(),
                fidelity: f.fidelity.to_string(),
                message: f.message.clone(),
            })
            .collect(),
        comments: line
            .comments
            .iter()
            .map(|c| OverlayCommentDto {
                addr: format_hex_addr(c.addr.offset),
                key: c.key.clone(),
                text: c.text.clone(),
                provenance: c.provenance.to_string(),
            })
            .collect(),
        diff_marker: line.diff_marker,
        watch_badges: line.watch_badges.clone(),
        ttd_regs: line.ttd_regs.clone(),
    }
}

pub(crate) fn tool_run_gndql(
    session: &ProjectSession,
    args: &RunGndqlArgs,
) -> Result<RunGndqlResponse, AgentError> {
    let mut budget = QueryBudget::default();
    if let Some(lim) = args.limit {
        budget.max_results = lim.clamp(1, MAX_GNDQL_LIMIT);
    }
    if let Some(iters) = args.max_iterations {
        budget.max_iterations = iters.clamp(1, MAX_GNDQL_ITERS);
    }
    if let Some(facts) = args.max_facts {
        budget.max_total_facts = facts.clamp(1, MAX_GNDQL_FACTS);
    }
    let report = session.run_gndql(&args.query, budget)?;
    let results: Vec<GndqlResultDto> = report
        .results
        .into_iter()
        .map(|qr| {
            let rows: Vec<Vec<String>> = qr
                .rows
                .into_iter()
                .map(|r| r.into_iter().map(|a| a.to_string()).collect())
                .collect();
            GndqlResultDto {
                columns: qr.columns,
                row_count: rows.len(),
                rows,
            }
        })
        .collect();
    Ok(RunGndqlResponse {
        iterations: report.iterations,
        facts_derived: report.facts_derived,
        strata: report.strata,
        results,
        truncated: false,
    })
}

pub(crate) fn tool_cwe_scan(
    session: &ProjectSession,
    args: &CweScanArgs,
) -> Result<CweScanResponse, AgentError> {
    let promote_f3 = args.promote_f3.unwrap_or(false);
    let backend = resolve_smt_backend(args.use_z3, args.z3, args.use_bitwuzla, args.bitwuzla)?;
    let use_z3 = backend == SmtBackend::Z3;
    let dedup = args.dedup.unwrap_or(false);
    let dedup_threshold = args
        .dedup_threshold
        .unwrap_or(crate::ground::DEFAULT_FINDING_JACCARD_THRESHOLD);
    let ground = args.ground_identifiers.unwrap_or(false);
    let (raw_all, promos) = if promote_f3 {
        let (fs, ps) =
            session.cwe_scan_promoted_with_solver(backend, PromotionConfig::default())?;
        (fs, Some(ps))
    } else {
        (session.cwe_scan()?, None)
    };
    let (all, dedup_dropped) = if dedup {
        let rep = crate::ground::deduplicate_findings(raw_all, dedup_threshold);
        (rep.kept, rep.dropped_count)
    } else {
        (raw_all, 0)
    };
    let promo_by_id: gndli_core::FastMap<&str, _> = promos
        .as_ref()
        .map(|ps| ps.iter().map(|p| (p.finding.id.as_str(), p)).collect())
        .unwrap_or_default();
    let page = paginate(
        &all,
        args.cursor.as_deref(),
        args.limit,
        DEFAULT_FUNCTIONS_LIMIT,
        MAX_LIST_LIMIT,
    )?;
    let mut code_cache: gndli_core::FastMap<u64, String> = gndli_core::new_fast_map();
    let (policy, base_symbols) = if ground {
        let pol = session.analysis_policy()?;
        let mut sym_buf = String::new();
        if let Ok(view) = session.view() {
            for func in view.functions() {
                sym_buf.push_str(&func.name);
                sym_buf.push('\n');
            }
            for sym in view.symbols() {
                sym_buf.push_str(&sym.name);
                sym_buf.push('\n');
            }
            for seg in view.segments() {
                sym_buf.push_str(&seg.name);
                sym_buf.push('\n');
            }
        }
        (pol, sym_buf)
    } else {
        (gndli_core::AnalysisPolicy::default(), String::new())
    };
    let items: Vec<CweFindingItemDto> = page
        .items
        .into_iter()
        .map(|f| {
            let promo = promo_by_id.get(f.id.as_str());
            let ungrounded_identifiers = if ground {
                let code = code_cache.entry(f.func_addr.offset).or_insert_with(|| {
                    build_finding_grounding_corpus(
                        session,
                        policy,
                        f.func_addr.offset,
                        &base_symbols,
                    )
                });
                Some(ground_finding_identifiers(code, &f.message))
            } else {
                None
            };
            CweFindingItemDto {
                id: f.id,
                rule_id: f.rule_id,
                cwe: f.cwe,
                title: f.title,
                severity: f.severity.to_string(),
                fidelity: f.fidelity.to_string(),
                func_addr: format_hex_addr(f.func_addr.offset),
                site_addr: format_hex_addr(f.site_addr.offset),
                message: f.message,
                evidence: f.evidence,
                oracle_reason: promo.and_then(|p| p.oracle_reason.clone()),
                probes_run: promo.map(|p| p.probes_run),
                witness: promo.and_then(|p| p.witness.clone()),
                ungrounded_identifiers,
            }
        })
        .collect();
    Ok(CweScanResponse {
        promote_f3,
        use_z3: promote_f3 && use_z3,
        solver: if promote_f3 { backend.as_str() } else { "none" },
        dedup,
        dedup_dropped,
        items,
        total: page.total,
        next_cursor: page.next_cursor,
        truncated: page.truncated,
    })
}

fn build_finding_grounding_corpus(
    session: &ProjectSession,
    policy: gndli_core::AnalysisPolicy,
    func_offset: u64,
    base_symbols: &str,
) -> String {
    const NON_DECOMP_DISASM_CAP: usize = 512;
    const FALLBACK_LINEAR_DISASM_CAP: usize = 64;

    let sel = format_hex_addr(func_offset);
    let mut corpus = String::from(base_symbols);
    if policy.allow_decompile()
        && let Ok(frec) = session.resolve_function(&sel)
        && let Ok(out) = session.decompile_function(frec.id)
    {
        corpus.push('\n');
        corpus.push_str(&out.c_code);
        corpus.push('\n');
        corpus.push_str(&out.rs_code);
        return corpus;
    }
    if policy.allow_disasm {
        let lines = session
            .disasm(Some(&sel), None, NON_DECOMP_DISASM_CAP)
            .or_else(|_err| session.disasm(None, Some(&sel), FALLBACK_LINEAR_DISASM_CAP));
        if let Ok(dis) = lines {
            for line in dis {
                corpus.push('\n');
                corpus.push_str(&line.mnemonic);
                corpus.push(' ');
                corpus.push_str(&line.operands);
            }
        }
    }
    if policy.allow_ir_output
        && let Ok(ir) = session.format_function_ir(
            &sel,
            crate::session_ir::IrOutputMode::Opt,
            &gndli_ir::IrFormatOptions::default(),
        )
    {
        corpus.push('\n');
        corpus.push_str(&ir.text);
    }
    corpus
}

pub(crate) fn tool_symbex_reach(
    session: &ProjectSession,
    args: &SymbexReachArgs,
) -> Result<SymbexReachResponse, AgentError> {
    let backend = resolve_smt_backend(args.use_z3, args.z3, args.use_bitwuzla, args.bitwuzla)?;
    let mut cfg = ConcolicConfig::default();
    if let Some(mp) = args.max_paths {
        cfg.max_paths = mp.clamp(1, MAX_SYMBEX_PATHS);
    }
    if let Some(md) = args.max_depth {
        cfg.max_depth = md.clamp(1, MAX_SYMBEX_DEPTH);
    }
    if let Some(ms) = args.timeout_ms {
        cfg.solver_timeout_ms = ms.clamp(1, MAX_SYMBEX_TIMEOUT_MS);
    }
    let report = session.symbex_reach_with_solver(
        args.func.as_str(),
        args.target_block,
        args.addr.as_ref().map(|a| a.as_str()),
        backend,
        cfg,
    )?;
    let witnesses: Vec<SymbexWitnessDto> = report
        .witnesses
        .into_iter()
        .map(|w| {
            let model: BTreeMap<String, String> = w
                .model
                .into_iter()
                .map(|(k, v)| (k, format!("0x{v:x}")))
                .collect();
            SymbexWitnessDto {
                model,
                path_blocks: w.path_blocks.into_iter().map(|b| b.0).collect(),
                path_constraints: w.path_constraints,
            }
        })
        .collect();
    Ok(SymbexReachResponse {
        paths_explored: report.paths_explored,
        budget_exhausted: report.budget_exhausted,
        exhausted_reason: report.exhausted_reason,
        witness_count: witnesses.len(),
        witnesses,
        solver_stats: report.solver_stats,
    })
}

pub(crate) fn tool_verify_rungs(
    session: &ProjectSession,
    args: &VerifyRungsArgs,
) -> Result<VerifyRungsResponse, AgentError> {
    let rungs: Vec<String> = args.rungs.clone().map_or_else(Vec::new, |r| r.into_vec());
    let use_z3 = args.use_z3.unwrap_or(false) || args.z3.unwrap_or(false);
    let dyn_opts = crate::session_verify_dyn::DynRungOptions {
        f3_inputs: args.f3_inputs.clone().unwrap_or_default(),
        max_insns: args.max_insns,
        f4_checkpoint_interval: args.f4_checkpoint_interval,
        f4_parity: args.f4_parity.clone(),
    };
    let report = session.verify_rungs_with(
        &rungs,
        args.func.as_ref().map(|f| f.as_str()),
        args.cand_func.as_ref().map(|f| f.as_str()),
        args.cand_spans.as_deref(),
        use_z3,
        &dyn_opts,
    )?;
    let outcomes: Vec<VerifyRungOutcomeDto> = report
        .outcomes
        .iter()
        .map(|o| {
            let (status, detail) = match &o.status {
                gndli_query::RungStatus::Pass { detail } => ("Pass", detail.clone()),
                gndli_query::RungStatus::Fail { reason, .. } => ("Fail", reason.clone()),
                gndli_query::RungStatus::Inconclusive { reason } => {
                    ("Inconclusive", reason.clone())
                }
            };
            VerifyRungOutcomeDto {
                rung: o.rung.to_string(),
                status,
                verified: o.status.is_verified(),
                detail,
                score_bps: o.score_bps,
            }
        })
        .collect();
    Ok(VerifyRungsResponse {
        revision: report.revision.seq,
        subject: report.subject.clone(),
        highest_passed: report.highest_passed_rung().map(|r| r.to_string()),
        digest: encode_hex(&report.digest),
        outcomes,
    })
}
