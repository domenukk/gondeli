//! Listing, disassembly, Mid-IR, and decompilation RPC handlers for [`crate::Workbench`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_core::{Address, DEFAULT_RAM_SPACE, ProgramView, SymbolKind};
use gndli_decomp::{SourceMap, emit_rs_func};
use gndli_ir::{OptConfig, build_mid_func};
use gndli_lift::{Lifter, lift_function};
use gndli_query::format_perms;

use crate::engine::{
    DEFAULT_DISASM_COUNT, DEFAULT_PAGE_LIMIT, MAX_DISASM_COUNT, MAX_PAGE_LIMIT, Workbench,
};
use crate::error::WebError;
use crate::format::{
    encode_hex, format_address, format_mid_func, parse_qualified_address_str, parse_symbol_kind,
};
use crate::rpc_types::{
    AddrInput, CursorInput, DecompDiagnosticDto, DecompileBatchItemDto, DecompileBatchParams,
    DecompileBatchResponse, DecompileParams, DecompileResponse, DisasmInstDto, DisasmParams,
    DisasmResponse, FunctionItemDto, ListFunctionsParams, ListFunctionsResponse,
    ListSegmentsResponse, ListSymbolsParams, ListSymbolsResponse, MidIrResponse, SegmentItemDto,
    SourceSpanDto, SymbolItemDto, TargetInput, TargetParams,
};

/// Default function count decompiled per `decompile_batch` request.
const DEFAULT_DECOMPILE_BATCH: usize = 8;

/// Hard maximum functions decompiled in a single `decompile_batch` call.
const MAX_DECOMPILE_BATCH: usize = 64;

struct PageWindow {
    offset: usize,
    limit: usize,
}

struct ResolvedTarget {
    addr: Address,
    name: Option<String>,
    is_func: bool,
}

impl Workbench {
    pub(crate) fn op_list_functions(
        &self,
        params: &ListFunctionsParams,
    ) -> Result<ListFunctionsResponse, WebError> {
        let view = self.require_view()?;
        let page = parse_pagination(
            params.offset.as_ref().or(params.cursor.as_ref()),
            params.limit,
            DEFAULT_PAGE_LIMIT,
            MAX_PAGE_LIMIT,
        )?;
        let filter = normalize_filter(params.filter.as_deref());

        let mut funcs: Vec<_> = view
            .functions()
            .filter(|f| {
                filter.as_ref().is_none_or(|needle| {
                    f.name.to_ascii_lowercase().contains(needle)
                        || format_address(f.entry)
                            .to_ascii_lowercase()
                            .contains(needle)
                })
            })
            .collect();
        funcs.sort_by_key(|f| (f.entry, f.id));

        let total = funcs.len();
        let start = page.offset.min(total);
        let end = start.saturating_add(page.limit).min(total);
        let items: Vec<FunctionItemDto> = funcs[start..end]
            .iter()
            .map(|f| FunctionItemDto {
                id: f.id.0,
                name: f.name.clone(),
                addr: format_address(f.entry),
                offset: f.entry.offset,
                size: f.size,
                is_noreturn: f.is_noreturn,
                is_thunk: f.is_thunk,
            })
            .collect();
        let next_offset = (end < total).then_some(end);
        Ok(ListFunctionsResponse {
            items,
            total,
            offset: start,
            limit: page.limit,
            next_offset,
            truncated: end < total,
        })
    }

    pub(crate) fn op_list_segments(&self) -> Result<ListSegmentsResponse, WebError> {
        let view = self.require_view()?;
        let items: Vec<SegmentItemDto> = view
            .segments()
            .map(|seg| SegmentItemDto {
                name: seg.name.clone(),
                space: seg.range.space.0,
                start: format_address(seg.range.start_addr()),
                end: format_address(seg.range.end_addr()),
                start_offset: seg.range.start,
                end_offset: seg.range.end,
                size: seg.range.len(),
                perms: format_perms(seg.perms).to_string(),
                initialized_len: seg.initialized_len,
                zero_fill: seg.zero_fill,
                file_offset: seg.file_offset,
            })
            .collect();
        let total = items.len();
        Ok(ListSegmentsResponse { items, total })
    }

    pub(crate) fn op_list_symbols(
        &self,
        params: &ListSymbolsParams,
    ) -> Result<ListSymbolsResponse, WebError> {
        let view = self.require_view()?;
        let page = parse_pagination(
            params.offset.as_ref().or(params.cursor.as_ref()),
            params.limit,
            DEFAULT_PAGE_LIMIT,
            MAX_PAGE_LIMIT,
        )?;
        let filter = normalize_filter(params.filter.as_deref());
        let kind_filter = match params.kind.as_deref() {
            Some(s) if !s.trim().is_empty() => Some(parse_symbol_kind(s)?),
            _ => None,
        };

        let mut syms: Vec<_> = view
            .symbols()
            .filter(|s| kind_filter.is_none_or(|k| s.kind == k))
            .filter(|s| {
                filter.as_ref().is_none_or(|needle| {
                    s.name.to_ascii_lowercase().contains(needle)
                        || format_address(s.addr).to_ascii_lowercase().contains(needle)
                })
            })
            .collect();
        syms.sort_by_key(|s| (s.addr, s.id));

        let total = syms.len();
        let start = page.offset.min(total);
        let end = start.saturating_add(page.limit).min(total);
        let items: Vec<SymbolItemDto> = syms[start..end]
            .iter()
            .map(|s| SymbolItemDto {
                id: s.id.0,
                name: s.name.clone(),
                addr: format_address(s.addr),
                offset: s.addr.offset,
                size: s.size,
                kind: s.kind.to_string(),
            })
            .collect();
        let next_offset = (end < total).then_some(end);
        Ok(ListSymbolsResponse {
            items,
            total,
            offset: start,
            limit: page.limit,
            next_offset,
            truncated: end < total,
        })
    }

    pub(crate) fn op_disasm(&self, params: &DisasmParams) -> Result<DisasmResponse, WebError> {
        self.policy.check_disasm("disasm")?;
        let view = self.require_view()?;
        let isa = self.require_isa()?;
        let target = resolve_target(
            &view,
            params.func.as_ref().or(params.name.as_ref()),
            params.addr.as_ref(),
        )?;
        let explicit_count = match params.count {
            Some(0) => return Err(WebError::invalid_param("count", "must be >= 1")),
            Some(raw) => Some(
                usize::try_from(raw)
                    .unwrap_or(MAX_DISASM_COUNT)
                    .min(MAX_DISASM_COUNT),
            ),
            None => None,
        };
        let linear = params.linear.unwrap_or(false);

        let lifter = Lifter::from_compiled_isa_arc(Arc::clone(&isa), Arc::clone(&self.lift_cache));
        let mut instructions = Vec::new();
        let mut diagnostics = Vec::new();
        let mut truncated = false;

        let mut used_cfg = false;
        if target.is_func
            && !linear
            && let Ok(lifted) = lift_function(&lifter, &view, target.addr, None)
            && !lifted.blocks.is_empty()
        {
            used_cfg = true;
            let limit = explicit_count.unwrap_or(MAX_DISASM_COUNT);
            let mut by_addr = BTreeMap::new();
            for block in lifted.blocks.values() {
                for inst in &block.insts {
                    by_addr.entry(inst.decoded.addr).or_insert(inst);
                }
            }
            for diag in &lifted.diagnostics {
                diagnostics.push(diag.to_string());
            }
            for (_addr, inst) in by_addr {
                if instructions.len() >= limit {
                    truncated = true;
                    break;
                }
                let raw_bytes = view
                    .memory()
                    .read_available(inst.decoded.addr, usize::from(inst.decoded.len));
                let comment = self.comment_at(&view, inst.decoded.addr);
                instructions.push(DisasmInstDto {
                    addr: format_address(inst.decoded.addr),
                    offset: inst.decoded.addr.offset,
                    len: inst.decoded.len,
                    bytes_hex: encode_hex(&raw_bytes),
                    mnemonic: inst.decoded.mnemonic.clone(),
                    operands: inst.decoded.operands_text.clone(),
                    text: inst.decoded.display_text(),
                    pcode_count: inst.decoded.ops.len(),
                    comment,
                });
            }
        }

        if !used_cfg {
            let limit = explicit_count.unwrap_or(DEFAULT_DISASM_COUNT);
            let (mut cur_addr, mut cur_ctx) = lifter.resolve_entry_context(&view, target.addr);
            for _ in 0..limit {
                match lifter.lift_insn_in_view(&view, cur_addr, cur_ctx) {
                    Ok(inst) => {
                        let raw_bytes = view
                            .memory()
                            .read_available(inst.decoded.addr, usize::from(inst.decoded.len));
                        let comment = self.comment_at(&view, inst.decoded.addr);
                        let next_addr = inst.decoded.fallthrough_addr();
                        let next_ctx = inst.decoded.next_context;
                        let step = inst.total_bytes();
                        instructions.push(DisasmInstDto {
                            addr: format_address(inst.decoded.addr),
                            offset: inst.decoded.addr.offset,
                            len: inst.decoded.len,
                            bytes_hex: encode_hex(&raw_bytes),
                            mnemonic: inst.decoded.mnemonic.clone(),
                            operands: inst.decoded.operands_text.clone(),
                            text: inst.decoded.display_text(),
                            pcode_count: inst.decoded.ops.len(),
                            comment,
                        });
                        if step == 0 || next_addr.offset <= cur_addr.offset {
                            break;
                        }
                        cur_addr = next_addr;
                        cur_ctx = next_ctx;
                    }
                    Err(err) => {
                        if instructions.is_empty() {
                            return Err(WebError::Lift(err));
                        }
                        diagnostics.push(err.to_string());
                        break;
                    }
                }
            }
        }

        let count = instructions.len();
        Ok(DisasmResponse {
            function: target.name,
            start_addr: format_address(target.addr),
            start_offset: target.addr.offset,
            mode: if used_cfg { "cfg" } else { "linear" },
            count,
            truncated,
            instructions,
            diagnostics,
        })
    }

    pub(crate) fn op_mid_ir(&self, params: &TargetParams) -> Result<MidIrResponse, WebError> {
        self.policy.check_ir_output("mid_ir")?;
        let view = self.require_view()?;
        let isa = self.require_isa()?;
        let target = resolve_target(
            &view,
            params.func.as_ref().or(params.name.as_ref()),
            params.addr.as_ref(),
        )?;
        let lifter = Lifter::from_compiled_isa_arc(Arc::clone(&isa), Arc::clone(&self.lift_cache));
        let lifted = lift_function(&lifter, &view, target.addr, None)?;
        if lifted.blocks.is_empty() {
            return Err(WebError::NotFound(format!(
                "no decodable instructions at {}",
                format_address(target.addr)
            )));
        }

        let mut cfg = OptConfig::default();
        let mut diagnostics = Vec::new();
        let mut mid = match build_mid_func(&lifted, &isa, &view, &cfg) {
            Ok(mf) => mf,
            Err(first_err) if cfg.verify_after_build => {
                diagnostics.push(format!(
                    "IR verification failed ({first_err}); retried without verification"
                ));
                cfg.verify_after_build = false;
                build_mid_func(&lifted, &isa, &view, &cfg)?
            }
            Err(err) => return Err(WebError::Ir(err)),
        };
        if let Some(ref name) = target.name
            && !name.is_empty()
            && mid.name.starts_with("sub_")
        {
            mid.name = name.clone();
        }
        for d in &mid.diagnostics {
            diagnostics.push(format!("{d:?}"));
        }

        let formatted = format_mid_func(&mid, &isa, &view);
        let effect_count: usize = formatted.blocks.iter().map(|b| b.effect_count).sum();
        Ok(MidIrResponse {
            function: mid.name,
            addr: format_address(mid.entry_addr),
            offset: mid.entry_addr.offset,
            block_count: mid.blocks.len(),
            value_count: mid.values.len(),
            effect_count,
            slot_count: mid.slots.len(),
            param_count: mid.params.len(),
            return_count: mid.returns.len(),
            text: formatted.text,
            blocks: formatted.blocks,
            diagnostics,
        })
    }

    pub(crate) fn op_decompile(
        &self,
        params: &DecompileParams,
    ) -> Result<DecompileResponse, WebError> {
        self.policy.check_decompile("decompile")?;
        let view = self.require_view()?;
        let isa = self.require_isa()?;
        let target = resolve_target(
            &view,
            params.func.as_ref().or(params.name.as_ref()),
            params.addr.as_ref(),
        )?;
        let is_rust = parse_decomp_format(params.format.as_deref())?;
        self.decompile_one(&view, &isa, target.addr, is_rust)
    }

    /// Decompile a paginated batch of functions.
    ///
    /// Each entry in `items` carries `{ func, addr, offset, ok, ... }`; successful entries embed
    /// the full single-function `decompile` payload under `items[i].data` (matching `wasm.ts`),
    /// while failed entries carry `items[i].error` without aborting the remaining batch.
    pub(crate) fn op_decompile_batch(
        &self,
        params: &DecompileBatchParams,
    ) -> Result<DecompileBatchResponse, WebError> {
        self.policy.check_decompile("decompile_batch")?;
        let view = self.require_view()?;
        let isa = self.require_isa()?;
        let is_rust = parse_decomp_format(params.format.as_deref())?;
        let page = parse_pagination(
            params.offset.as_ref().or(params.cursor.as_ref()),
            params.limit,
            DEFAULT_DECOMPILE_BATCH,
            MAX_DECOMPILE_BATCH,
        )?;

        let mut all_targets: Vec<ResolvedTarget> = Vec::new();
        if let Some(ref entries) = params.funcs {
            for entry in entries {
                all_targets.push(resolve_target(&view, Some(entry), None)?);
            }
        } else {
            let mut funcs: Vec<_> = view.functions().collect();
            funcs.sort_by_key(|f| (f.entry, f.id));
            for func in funcs {
                all_targets.push(ResolvedTarget {
                    addr: func.entry,
                    name: Some(func.name.clone()),
                    is_func: true,
                });
            }
        }

        let total = all_targets.len();
        let start = page.offset.min(total);
        let end = start.saturating_add(page.limit).min(total);
        let mut items = Vec::with_capacity(end.saturating_sub(start));
        let mut succeeded = 0usize;
        let mut failed = 0usize;
        for target in &all_targets[start..end] {
            let addr_str = format_address(target.addr);
            let func_label = target.name.clone().unwrap_or_else(|| addr_str.clone());
            match self.decompile_one(&view, &isa, target.addr, is_rust) {
                Ok(data) => {
                    succeeded += 1;
                    items.push(DecompileBatchItemDto {
                        func: func_label,
                        addr: addr_str,
                        offset: target.addr.offset,
                        ok: true,
                        data: Some(data),
                        error: None,
                    });
                }
                Err(err) => {
                    failed += 1;
                    items.push(DecompileBatchItemDto {
                        func: func_label,
                        addr: addr_str,
                        offset: target.addr.offset,
                        ok: false,
                        data: None,
                        error: Some(err.to_string()),
                    });
                }
            }
        }
        let next_offset = (end < total).then_some(end);
        Ok(DecompileBatchResponse {
            items,
            total,
            offset: start,
            limit: page.limit,
            next_offset,
            truncated: end < total,
            succeeded,
            failed,
            format: if is_rust { "rs" } else { "c" },
        })
    }

    fn decompile_one(
        &self,
        view: &ProgramView,
        isa: &Arc<gndli_sleigh::CompiledIsa>,
        target_addr: Address,
        is_rust: bool,
    ) -> Result<DecompileResponse, WebError> {
        let lifter = Lifter::from_compiled_isa_arc(Arc::clone(isa), Arc::clone(&self.lift_cache));
        let lifted = lift_function(&lifter, view, target_addr, None)?;
        if lifted.blocks.is_empty() {
            return Err(WebError::NotFound(format!(
                "no decodable instructions at {}",
                format_address(target_addr)
            )));
        }

        let out = self.decompiler.decompile_function(&lifted, isa, view)?;
        let (code, source_map) = if is_rust {
            emit_rs_func(&out.ast)
        } else {
            (out.c_code.clone(), out.source_map.clone())
        };
        let spans = serialize_source_map(&source_map);
        let mut comments = BTreeMap::new();
        for span in &source_map.spans {
            let key = format_address(span.addr);
            if !comments.contains_key(&key)
                && let Some(text) = self.comment_at(view, span.addr)
            {
                let _prev = comments.insert(key, text);
            }
        }
        let diagnostics: Vec<DecompDiagnosticDto> = out
            .diagnostics
            .iter()
            .map(|d| DecompDiagnosticDto {
                code: d.code.clone(),
                addr: format_address(d.addr),
                message: d.message.clone(),
            })
            .collect();

        Ok(DecompileResponse {
            function: out.ast.name,
            addr: format_address(target_addr),
            offset: target_addr.offset,
            format: if is_rust { "rs" } else { "c" },
            code,
            metrics: out.metrics,
            source_map: spans,
            comments,
            trivial_kind: format!("{:?}", out.trivial_kind),
            diagnostics,
        })
    }
}

fn parse_decomp_format(raw: Option<&str>) -> Result<bool, WebError> {
    let format_raw = raw.unwrap_or("c");
    match format_raw.trim().to_ascii_lowercase().as_str() {
        "c" | "c11" => Ok(false),
        "rs" | "rust" => Ok(true),
        other => Err(WebError::invalid_param(
            "format",
            format!("expected `c` or `rs`, got `{other}`"),
        )),
    }
}

fn serialize_source_map(map: &SourceMap) -> Vec<SourceSpanDto> {
    map.spans
        .iter()
        .map(|s| SourceSpanDto {
            line: s.line,
            col_start: s.col_start,
            col_end: s.col_end,
            byte_start: s.byte_start,
            byte_end: s.byte_end,
            addr: format_address(s.addr),
            offset: s.addr.offset,
        })
        .collect()
}

fn parse_pagination(
    cursor: Option<&CursorInput>,
    limit: Option<u64>,
    default_limit: usize,
    max_limit: usize,
) -> Result<PageWindow, WebError> {
    let offset = match cursor {
        Some(c) => c.parse_offset()?,
        None => 0,
    };
    let resolved_limit = match limit {
        Some(raw) => usize::try_from(raw)
            .unwrap_or(max_limit)
            .clamp(1, max_limit),
        None => default_limit,
    };
    Ok(PageWindow {
        offset,
        limit: resolved_limit,
    })
}

fn normalize_filter(filter: Option<&str>) -> Option<String> {
    let trimmed = filter?.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_ascii_lowercase())
    }
}

fn resolve_target(
    view: &ProgramView,
    func: Option<&TargetInput>,
    addr: Option<&AddrInput>,
) -> Result<ResolvedTarget, WebError> {
    let space = view
        .default_space()
        .map_or(DEFAULT_RAM_SPACE, |space_info| space_info.id);

    if let Some(func_val) = func {
        match func_val {
            TargetInput::Str(s) if !s.trim().is_empty() => {
                let query = s.trim();
                if let Some(f) = view.function_by_name(query) {
                    return Ok(ResolvedTarget {
                        addr: f.entry,
                        name: Some(f.name.clone()),
                        is_func: true,
                    });
                }
                if let Some(sym) = view
                    .symbols_by_name(query)
                    .into_iter()
                    .find(|sym| sym.kind != SymbolKind::Mapping)
                {
                    let is_func = view.function_at(sym.addr).is_some();
                    return Ok(ResolvedTarget {
                        addr: sym.addr,
                        name: Some(sym.name.clone()),
                        is_func,
                    });
                }
                if let Ok(parsed) = parse_qualified_address_str(query, space) {
                    let name = view.function_at(parsed).map(|f| f.name.clone());
                    let is_func = name.is_some();
                    return Ok(ResolvedTarget {
                        addr: parsed,
                        name,
                        is_func,
                    });
                }
                return Err(WebError::NotFound(format!("function `{query}`")));
            }
            TargetInput::Num(offset) => {
                let parsed = Address::new(space, *offset);
                let name = view.function_at(parsed).map(|f| f.name.clone());
                let is_func = name.is_some();
                return Ok(ResolvedTarget {
                    addr: parsed,
                    name,
                    is_func,
                });
            }
            TargetInput::Str(_) => {
                return Err(WebError::invalid_param(
                    "func",
                    "expected non-empty string or address",
                ));
            }
        }
    }

    if let Some(addr_val) = addr {
        let parsed = addr_val.into_qualified(space, "addr")?;
        let name = view.function_at(parsed).map(|f| f.name.clone());
        let is_func = name.is_some();
        return Ok(ResolvedTarget {
            addr: parsed,
            name,
            is_func,
        });
    }

    Err(WebError::invalid_param(
        "func",
        "specify either `func` or `addr`",
    ))
}
