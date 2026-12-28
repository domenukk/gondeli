//! Staging and resolution helpers for [`crate::session_mut::MutationOp`].

use gndli_core::{
    AddressSpaceId, Annotation, FuncId, Function, IndirectEdge, ParamDef, ProgramTx, ProgramView,
    Provenance, SymbolKind, TypeDef, TypeId,
};
use gndli_sleigh::emit_nop_sled;

use super::{MAX_FUNC_PARAMS, MAX_FUNC_SLOTS, MAX_PATCH_MUTATION_BYTES, MutationOp, OpSummary};
use crate::codec::{decode_hex, format_hex_addr, parse_qualified_address};
use crate::error::AgentError;
use crate::types_parse::{intern_type_spec, is_void_pointer};

pub(super) struct PendingVoidCheck {
    pub(super) op_index: usize,
    pub(super) kind: VoidCheckKind,
}

pub(super) enum VoidCheckKind {
    Param {
        func_id: FuncId,
        func_name: String,
        calling_conv: Option<String>,
        param_index: usize,
    },
    Slot {
        func_id: FuncId,
        func_name: String,
        slot_index: usize,
    },
    Global {
        addr: gndli_core::Address,
        sym_name: String,
    },
}

pub(super) fn stage_op(
    op_index: usize,
    tx: &mut ProgramTx<'_>,
    op: &MutationOp,
    default_space: AddressSpaceId,
    ptr_bytes: u32,
    prov: &Provenance,
    checks: &mut Vec<PendingVoidCheck>,
) -> Result<OpSummary, AgentError> {
    match op {
        MutationOp::SetSymbol {
            addr,
            name,
            kind,
            size,
        } => {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                return Err(AgentError::InvalidArgument(
                    "symbol `name` must not be empty".to_string(),
                ));
            }
            let parsed = parse_qualified_address(addr, default_space)?;
            let sym_kind = parse_symbol_kind(kind.as_deref())?;
            let existing = tx
                .snapshot()
                .symbols
                .values()
                .find(|s| s.addr == parsed)
                .cloned();
            if let Some(mut sym) = existing {
                sym.name = trimmed.to_string();
                if kind.is_some() {
                    sym.kind = sym_kind;
                }
                if let Some(sz) = size {
                    sym.size = *sz;
                }
                sym.provenance = prov.clone();
                tx.put_symbol(sym)?;
            } else {
                let _id = tx.add_symbol(
                    trimmed,
                    parsed,
                    size.unwrap_or(0),
                    sym_kind,
                    None,
                    prov.clone(),
                )?;
            }
            if let Some(mut frec) = tx
                .snapshot()
                .functions
                .values()
                .find(|f| f.entry == parsed)
                .cloned()
                && (sym_kind == SymbolKind::Function || kind.is_none())
            {
                frec.name = trimmed.to_string();
                frec.provenance = prov.clone();
                tx.put_function(frec)?;
            }
            Ok(OpSummary {
                op: "set_symbol".to_string(),
                detail: format!("{trimmed} @ {}", format_hex_addr(parsed.offset)),
                type_id: None,
            })
        }
        MutationOp::SetComment { addr, text, key } => {
            let parsed = parse_qualified_address(addr, default_space)?;
            let k = key
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("comment")
                .to_string();
            tx.put_annotation(Annotation {
                addr: parsed,
                key: k.clone(),
                text: text.clone(),
                provenance: prov.clone(),
            })?;
            Ok(OpSummary {
                op: "set_comment".to_string(),
                detail: format!("{k} @ {}", format_hex_addr(parsed.offset)),
                type_id: None,
            })
        }
        MutationOp::SetType {
            ty,
            func,
            addr,
            symbol,
            param_index,
            slot_index,
        } => {
            let tid: TypeId = intern_type_spec(tx, ty, ptr_bytes)?;
            let void_ptr = is_void_pointer(&tx.snapshot().types, tid);

            if let Some(slot_idx) = *slot_index {
                if slot_idx >= MAX_FUNC_SLOTS {
                    return Err(AgentError::InvalidArgument(format!(
                        "`slot_index` {slot_idx} exceeds maximum {MAX_FUNC_SLOTS}"
                    )));
                }
                let sel = func.as_deref().or(addr.as_deref()).ok_or_else(|| {
                    AgentError::InvalidArgument(
                        "`func` or `addr` required when setting `slot_index` type".to_string(),
                    )
                })?;
                let frec = resolve_func_in_snapshot(tx.snapshot(), sel, default_space)?;
                if void_ptr {
                    checks.push(PendingVoidCheck {
                        op_index,
                        kind: VoidCheckKind::Slot {
                            func_id: frec.id,
                            func_name: frec.name.clone(),
                            slot_index: slot_idx,
                        },
                    });
                }
                tx.put_annotation(Annotation {
                    addr: frec.entry,
                    key: format!("slot_type.{slot_idx}"),
                    text: format!("type#{}", tid.0),
                    provenance: prov.clone(),
                })?;
                return Ok(OpSummary {
                    op: "set_type".to_string(),
                    detail: format!("{}.slot_{slot_idx} = type#{}", frec.name, tid.0),
                    type_id: Some(tid.0),
                });
            }

            if let Some(p_idx) = *param_index {
                if p_idx >= MAX_FUNC_PARAMS {
                    return Err(AgentError::InvalidArgument(format!(
                        "`param_index` {p_idx} exceeds maximum {MAX_FUNC_PARAMS}"
                    )));
                }
                let sel = func.as_deref().or(addr.as_deref()).ok_or_else(|| {
                    AgentError::InvalidArgument(
                        "`func` or `addr` required when setting `param_index` type".to_string(),
                    )
                })?;
                let mut frec = resolve_func_in_snapshot(tx.snapshot(), sel, default_space)?;
                if void_ptr {
                    checks.push(PendingVoidCheck {
                        op_index,
                        kind: VoidCheckKind::Param {
                            func_id: frec.id,
                            func_name: frec.name.clone(),
                            calling_conv: frec.calling_conv.clone(),
                            param_index: p_idx,
                        },
                    });
                }
                let void_id = tx.intern_type(TypeDef::Void)?;
                let (ret, mut params, variadic, cc) = match frec
                    .signature
                    .and_then(|sid| tx.snapshot().types.get(sid).cloned())
                {
                    Some(TypeDef::FuncProto {
                        ret,
                        params,
                        variadic,
                        calling_conv,
                    }) => (ret, params, variadic, calling_conv),
                    _ => (void_id, Vec::new(), false, frec.calling_conv.clone()),
                };
                while params.len() <= p_idx {
                    params.push(ParamDef {
                        name: Some(format!("param_{}", params.len())),
                        ty: void_id,
                    });
                }
                params[p_idx].ty = tid;
                let proto_id = tx.intern_type(TypeDef::FuncProto {
                    ret,
                    params,
                    variadic,
                    calling_conv: cc,
                })?;
                frec.signature = Some(proto_id);
                frec.provenance = prov.clone();
                let fname = frec.name.clone();
                tx.put_function(frec)?;
                return Ok(OpSummary {
                    op: "set_type".to_string(),
                    detail: format!("{fname}.param_{p_idx} = type#{}", tid.0),
                    type_id: Some(tid.0),
                });
            }

            if let Some(sel) = func.as_deref() {
                let frec = resolve_func_in_snapshot(tx.snapshot(), sel, default_space)?;
                let resolved = tx.snapshot().types.resolve_typedefs(tid)?;
                let proto_def = tx.snapshot().types.get(resolved).cloned();
                let Some(TypeDef::FuncProto {
                    params,
                    calling_conv,
                    ..
                }) = proto_def
                else {
                    return Err(AgentError::InvalidTypeSpec(
                        "attaching a type directly to a function requires a FuncProto (pass `param_index` or `slot_index` for parameter/slot types)".to_string(),
                    ));
                };
                if params.len() > MAX_FUNC_PARAMS {
                    return Err(AgentError::InvalidArgument(format!(
                        "prototype has {} parameters (maximum {MAX_FUNC_PARAMS})",
                        params.len()
                    )));
                }
                for (p_idx, p) in params.iter().enumerate() {
                    if is_void_pointer(&tx.snapshot().types, p.ty) {
                        checks.push(PendingVoidCheck {
                            op_index,
                            kind: VoidCheckKind::Param {
                                func_id: frec.id,
                                func_name: frec.name.clone(),
                                calling_conv: calling_conv
                                    .clone()
                                    .or_else(|| frec.calling_conv.clone()),
                                param_index: p_idx,
                            },
                        });
                    }
                }
                let mut frec_mut = frec;
                frec_mut.signature = Some(tid);
                frec_mut.provenance = prov.clone();
                let fname = frec_mut.name.clone();
                tx.put_function(frec_mut)?;
                return Ok(OpSummary {
                    op: "set_type".to_string(),
                    detail: format!("{fname} = type#{}", tid.0),
                    type_id: Some(tid.0),
                });
            }

            if let Some(sym_name) = symbol.as_deref() {
                let mut sym = tx
                    .snapshot()
                    .symbols
                    .values()
                    .find(|s| s.name == sym_name)
                    .cloned()
                    .ok_or_else(|| AgentError::NotFound {
                        kind: "symbol",
                        id: sym_name.to_string(),
                    })?;
                if void_ptr {
                    checks.push(PendingVoidCheck {
                        op_index,
                        kind: VoidCheckKind::Global {
                            addr: sym.addr,
                            sym_name: sym.name.clone(),
                        },
                    });
                }
                sym.ty = Some(tid);
                sym.provenance = prov.clone();
                tx.put_symbol(sym)?;
                return Ok(OpSummary {
                    op: "set_type".to_string(),
                    detail: format!("symbol {sym_name} = type#{}", tid.0),
                    type_id: Some(tid.0),
                });
            }

            if let Some(a_str) = addr.as_deref() {
                let parsed = parse_qualified_address(a_str, default_space)?;
                let mut sym = tx
                    .snapshot()
                    .symbols
                    .values()
                    .find(|s| s.addr == parsed)
                    .cloned()
                    .ok_or_else(|| AgentError::NotFound {
                        kind: "symbol",
                        id: a_str.to_string(),
                    })?;
                if void_ptr {
                    checks.push(PendingVoidCheck {
                        op_index,
                        kind: VoidCheckKind::Global {
                            addr: sym.addr,
                            sym_name: sym.name.clone(),
                        },
                    });
                }
                sym.ty = Some(tid);
                sym.provenance = prov.clone();
                let sname = sym.name.clone();
                tx.put_symbol(sym)?;
                return Ok(OpSummary {
                    op: "set_type".to_string(),
                    detail: format!(
                        "{sname} @ {} = type#{}",
                        format_hex_addr(parsed.offset),
                        tid.0
                    ),
                    type_id: Some(tid.0),
                });
            }

            Ok(OpSummary {
                op: "set_type".to_string(),
                detail: format!("interned type#{}", tid.0),
                type_id: Some(tid.0),
            })
        }
        MutationOp::SetPrototype {
            func,
            addr,
            ret,
            params,
            variadic,
            calling_conv,
        } => {
            if params.len() > MAX_FUNC_PARAMS {
                return Err(AgentError::InvalidArgument(format!(
                    "set_prototype has {} parameters (maximum {MAX_FUNC_PARAMS})",
                    params.len()
                )));
            }
            let sel = func.as_deref().or(addr.as_deref()).ok_or_else(|| {
                AgentError::InvalidArgument(
                    "either `func` or `addr` required for set_prototype".to_string(),
                )
            })?;
            let mut frec = resolve_func_in_snapshot(tx.snapshot(), sel, default_space)?;
            let ret_id = intern_type_spec(tx, ret, ptr_bytes)?;
            let mut pdefs = Vec::with_capacity(params.len());
            for (p_idx, p) in params.iter().enumerate() {
                let ptid = intern_type_spec(tx, &p.ty, ptr_bytes)?;
                if is_void_pointer(&tx.snapshot().types, ptid) {
                    checks.push(PendingVoidCheck {
                        op_index,
                        kind: VoidCheckKind::Param {
                            func_id: frec.id,
                            func_name: frec.name.clone(),
                            calling_conv: calling_conv
                                .clone()
                                .or_else(|| frec.calling_conv.clone()),
                            param_index: p_idx,
                        },
                    });
                }
                pdefs.push(ParamDef {
                    name: p.name.clone(),
                    ty: ptid,
                });
            }
            let cc = calling_conv.clone().or_else(|| frec.calling_conv.clone());
            let proto_id = tx.intern_type(TypeDef::FuncProto {
                ret: ret_id,
                params: pdefs,
                variadic: *variadic,
                calling_conv: cc.clone(),
            })?;
            frec.signature = Some(proto_id);
            if calling_conv.is_some() {
                frec.calling_conv = cc;
            }
            frec.provenance = prov.clone();
            let fname = frec.name.clone();
            tx.put_function(frec)?;
            Ok(OpSummary {
                op: "set_prototype".to_string(),
                detail: format!("{fname} prototype = type#{}", proto_id.0),
                type_id: Some(proto_id.0),
            })
        }
        MutationOp::PatchBytes { addr, bytes_hex } => {
            let parsed = parse_qualified_address(addr, default_space)?;
            let bytes = decode_hex(bytes_hex)?;
            if bytes.is_empty() || bytes.len() > MAX_PATCH_MUTATION_BYTES {
                return Err(AgentError::InvalidArgument(format!(
                    "patch_bytes length {} must be in 1..={MAX_PATCH_MUTATION_BYTES}",
                    bytes.len()
                )));
            }
            tx.patch_bytes(parsed, &bytes)?;
            Ok(OpSummary {
                op: "patch_bytes".to_string(),
                detail: format!(
                    "patched {}B @ {}",
                    bytes.len(),
                    format_hex_addr(parsed.offset)
                ),
                type_id: None,
            })
        }
        MutationOp::NopRange { addr, len } => {
            if *len == 0 || *len > MAX_PATCH_MUTATION_BYTES {
                return Err(AgentError::InvalidArgument(format!(
                    "nop_range len {len} must be in 1..={MAX_PATCH_MUTATION_BYTES}"
                )));
            }
            let parsed = parse_qualified_address(addr, default_space)?;
            let arch = tx.snapshot().arch;
            let nops = emit_nop_sled(arch, *len)?;
            tx.patch_bytes(parsed, &nops)?;
            Ok(OpSummary {
                op: "nop_range".to_string(),
                detail: format!(
                    "NOP-filled {}B ({arch}) @ {}",
                    nops.len(),
                    format_hex_addr(parsed.offset)
                ),
                type_id: None,
            })
        }
        MutationOp::PutIndirectEdge { from, to } => {
            let from_addr = parse_qualified_address(from, default_space)?;
            let to_addr = parse_qualified_address(to, default_space)?;
            tx.put_indirect_edge(IndirectEdge {
                from: from_addr,
                to: to_addr,
                provenance: prov.clone(),
            })?;
            Ok(OpSummary {
                op: "put_indirect_edge".to_string(),
                detail: format!(
                    "{} -> {}",
                    format_hex_addr(from_addr.offset),
                    format_hex_addr(to_addr.offset)
                ),
                type_id: None,
            })
        }
        MutationOp::AddFunction { addr, name, size } => {
            let parsed = parse_qualified_address(addr, default_space)?;
            if tx.snapshot().memory.segment_at(parsed).is_none() {
                return Err(AgentError::InvalidArgument(format!(
                    "add_function {} is not inside any mapped segment",
                    format_hex_addr(parsed.offset)
                )));
            }
            let fn_name = name
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map_or_else(|| format!("sub_{:x}", parsed.offset), str::to_owned);
            let fid = if let Some(existing) =
                tx.snapshot().functions.values().find(|f| f.entry == parsed)
            {
                existing.id
            } else {
                tx.add_function(parsed, fn_name.clone(), *size, None, prov.clone())?
            };
            if !tx
                .snapshot()
                .symbols
                .values()
                .any(|s| s.addr == parsed && s.kind == SymbolKind::Function)
            {
                let _sid = tx.add_symbol(
                    fn_name.clone(),
                    parsed,
                    size.unwrap_or(0),
                    SymbolKind::Function,
                    None,
                    prov.clone(),
                )?;
            }
            Ok(OpSummary {
                op: "add_function".to_string(),
                detail: format!("{fn_name} ({fid}) @ {}", format_hex_addr(parsed.offset)),
                type_id: None,
            })
        }
    }
}

pub(crate) fn resolve_func_in_view(
    view: &ProgramView,
    selector: &str,
    default_space: AddressSpaceId,
) -> Result<Function, AgentError> {
    resolve_func_in_snapshot(view.snapshot(), selector, default_space)
}

pub(crate) fn resolve_func_in_snapshot(
    snap: &gndli_core::ProgramSnapshot,
    selector: &str,
    default_space: AddressSpaceId,
) -> Result<Function, AgentError> {
    let trimmed = selector.trim();
    if trimmed.is_empty() {
        return Err(AgentError::InvalidArgument(
            "empty function selector".to_string(),
        ));
    }
    if let Some(id_str) = trimmed.strip_prefix("func#")
        && let Ok(raw) = id_str.parse::<u64>()
        && let Some(f) = snap.functions.get(&FuncId(raw))
    {
        return Ok(f.clone());
    }
    if let Some(f) = snap.functions.values().find(|f| f.name == trimmed) {
        return Ok(f.clone());
    }
    if let Ok(addr) = parse_qualified_address(trimmed, default_space) {
        let norm_off = if matches!(
            snap.arch,
            gndli_core::ArchId::Arm | gndli_core::ArchId::Thumb
        ) {
            addr.offset & !1
        } else {
            addr.offset
        };
        if let Some(f) = snap.functions.values().find(|f| {
            f.entry == addr || f.entry.offset == addr.offset || f.entry.offset == norm_off
        }) {
            return Ok(f.clone());
        }
    }
    Err(AgentError::NotFound {
        kind: "function",
        id: trimmed.to_string(),
    })
}

fn parse_symbol_kind(raw: Option<&str>) -> Result<SymbolKind, AgentError> {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        None | Some("function" | "func" | "fn") => Ok(SymbolKind::Function),
        Some("data" | "global") => Ok(SymbolKind::Data),
        Some("import") => Ok(SymbolKind::Import),
        Some("export") => Ok(SymbolKind::Export),
        Some("label") => Ok(SymbolKind::Label),
        Some("mapping") => Ok(SymbolKind::Mapping),
        Some("section") => Ok(SymbolKind::Section),
        Some("unknown") => Ok(SymbolKind::Unknown),
        Some(other) => Err(AgentError::InvalidArgument(format!(
            "unknown symbol kind `{other}`"
        ))),
    }
}
