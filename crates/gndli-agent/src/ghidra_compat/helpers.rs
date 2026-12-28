// SPDX-License-Identifier: MIT OR Apache-2.0
//! Helper handlers for Ghidra-compatibility prototype parsing, variable typing, scopes, and xrefs.

use std::collections::BTreeSet;

use gndli_core::TypeDef;

use super::args::{
    GhidraCompatArgs, GhidraRenameVarResponse, GhidraScopesResponse, GhidraXrefItem,
    GhidraXrefsResponse,
};
use super::{effective_addr, effective_filter, effective_func};
use crate::budget::paginate;
use crate::codec::format_hex_addr;
use crate::error::AgentError;
use crate::mcp_mut::{handle_set_comment, handle_set_prototype, handle_set_type};
use crate::mcp_tools_args::{SetCommentArgs, SetPrototypeArgs, SetTypeArgs};
use crate::mcp_types::HexAddr;
use crate::mcp_v2_args::ProtoParamInput;
use crate::session::{AgentWorkspace, MutationOutcome, ProjectSession};
use crate::types_parse::{ParamSpec, TypeSpec};

const DEFAULT_SCOPE_LIMIT: usize = 100;
const MAX_SCOPE_LIMIT: usize = 500;

/// Return type, parameters, and variadic flag of a parsed C-like function prototype.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ParsedCPrototype {
    /// Return type text.
    pub(super) ret: TypeSpec,
    /// Named (or synthesized `param_N`) parameters in declaration order.
    pub(super) params: Vec<ProtoParamInput>,
    /// `true` when the parameter list ends in `...`.
    pub(super) variadic: bool,
}

/// Parse a C-like function prototype string (e.g. `"int foo(int a, char *b)"`, `"void f(void)"`,
/// `"long g(int x, ...)"`) into a [`ParsedCPrototype`] for `C2` `set_function_prototype`.
pub(super) fn parse_c_prototype_str(raw: &str) -> Result<ParsedCPrototype, AgentError> {
    let trimmed = raw.trim().trim_end_matches(';').trim();
    let Some(open) = trimmed.find('(') else {
        return Err(AgentError::InvalidArgument(format!(
            "invalid C prototype `{raw}` (missing `(`)"
        )));
    };
    let Some(close) = trimmed.rfind(')') else {
        return Err(AgentError::InvalidArgument(format!(
            "invalid C prototype `{raw}` (missing `)`)"
        )));
    };
    if close < open {
        return Err(AgentError::InvalidArgument(format!(
            "invalid C prototype `{raw}` (mismatched parentheses)"
        )));
    }
    let head = trimmed[..open].trim();
    let params_str = trimmed[open + 1..close].trim();
    if head.is_empty() {
        return Err(AgentError::InvalidArgument(format!(
            "invalid C prototype `{raw}` (missing return type)"
        )));
    }
    // Split return type from trailing function name identifier (handling `char *foo`).
    let ret_str = strip_trailing_c_ident(head).unwrap_or(head).trim();
    if ret_str.is_empty() {
        return Err(AgentError::InvalidArgument(format!(
            "invalid C prototype `{raw}` (empty return type)"
        )));
    }

    let mut params = Vec::new();
    let mut variadic = false;
    if !params_str.is_empty() && params_str != "void" {
        for (idx, part) in params_str.split(',').enumerate() {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            if p == "..." {
                variadic = true;
                continue;
            }
            let (ty_text, param_name) = split_c_param(p, idx);
            params.push(ProtoParamInput::Spec(ParamSpec {
                name: Some(param_name),
                ty: TypeSpec::Text(ty_text),
            }));
        }
    }
    Ok(ParsedCPrototype {
        ret: TypeSpec::Text(ret_str.to_string()),
        params,
        variadic,
    })
}

fn strip_trailing_c_ident(s: &str) -> Option<&str> {
    let trimmed = s.trim_end();
    let mut idx = trimmed.len();
    for (pos, ch) in trimmed.char_indices().rev() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            idx = pos;
        } else {
            break;
        }
    }
    if idx == 0 || idx == trimmed.len() {
        return None;
    }
    let before = trimmed[..idx].trim_end();
    if before.is_empty() {
        return None;
    }
    Some(before)
}

fn split_c_param(raw: &str, idx: usize) -> (String, String) {
    let trimmed = raw.trim();
    let mut ident_start = trimmed.len();
    for (pos, ch) in trimmed.char_indices().rev() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            ident_start = pos;
        } else {
            break;
        }
    }
    let tail = &trimmed[ident_start..];
    let head = trimmed[..ident_start].trim();
    let is_type_kw = matches!(
        tail,
        "void"
            | "char"
            | "short"
            | "int"
            | "long"
            | "float"
            | "double"
            | "signed"
            | "unsigned"
            | "bool"
            | "_Bool"
            | "size_t"
            | "ssize_t"
            | "int8_t"
            | "int16_t"
            | "int32_t"
            | "int64_t"
            | "uint8_t"
            | "uint16_t"
            | "uint32_t"
            | "uint64_t"
            | "uintptr_t"
            | "intptr_t"
    );
    if !head.is_empty() && !tail.is_empty() && !is_type_kw {
        (head.to_string(), tail.to_string())
    } else {
        (trimmed.to_string(), format!("param_{idx}"))
    }
}

pub(super) fn handle_ghidra_set_prototype(
    sess: &ProjectSession,
    args: &GhidraCompatArgs,
) -> Result<MutationOutcome, AgentError> {
    let ParsedCPrototype {
        ret,
        params,
        variadic,
    } = if let Some(ref ret_ty) = args.ret {
        let params = args.params.clone().ok_or_else(|| {
            AgentError::InvalidArgument("set_function_prototype requires `params`".to_string())
        })?;
        ParsedCPrototype {
            ret: ret_ty.clone(),
            params,
            variadic: args.variadic.unwrap_or(false),
        }
    } else if let Some(proto_str) = args.prototype.as_deref() {
        let parsed = parse_c_prototype_str(proto_str)?;
        ParsedCPrototype {
            variadic: args.variadic.unwrap_or(parsed.variadic),
            ..parsed
        }
    } else {
        return Err(AgentError::InvalidArgument(
            "set_function_prototype requires `prototype` or (`ret` + `params`)".to_string(),
        ));
    };
    handle_set_prototype(
        sess,
        SetPrototypeArgs {
            func: effective_func(args),
            target: None,
            addr: effective_addr(args),
            ret,
            params,
            variadic,
            calling_conv: args.calling_conv.clone(),
            budget: args.budget,
        },
    )
}

fn parse_indexed_var_name(name: &str) -> (Option<usize>, Option<usize>) {
    let lower = name.trim().to_ascii_lowercase();
    for prefix in ["param_", "arg_", "param", "arg"] {
        if let Some(rest) = lower.strip_prefix(prefix)
            && !rest.is_empty()
            && rest.bytes().all(|b| b.is_ascii_digit())
            && let Ok(n) = rest.parse::<usize>()
        {
            return (Some(n), None);
        }
    }
    for prefix in ["slot_", "local_", "var_", "stack_"] {
        if let Some(rest) = lower.strip_prefix(prefix)
            && !rest.is_empty()
            && rest.bytes().all(|b| b.is_ascii_digit())
            && let Ok(n) = rest.parse::<usize>()
        {
            return (None, Some(n));
        }
    }
    (None, None)
}

pub(super) fn handle_ghidra_set_local_var_type(
    sess: &ProjectSession,
    args: &GhidraCompatArgs,
) -> Result<MutationOutcome, AgentError> {
    let ty = args
        .ty
        .clone()
        .or_else(|| args.new_type.clone())
        .or_else(|| args.data_type.clone())
        .ok_or_else(|| {
            AgentError::InvalidArgument(
                "set_local_variable_type requires `new_type` (or `type`)".to_string(),
            )
        })?;
    let var_name = args
        .variable_name
        .as_deref()
        .or(args.var_name.as_deref())
        .filter(|s| !s.trim().is_empty());
    let (inferred_param, inferred_slot) =
        var_name.map(parse_indexed_var_name).unwrap_or((None, None));
    let param_index = args.param_index.or(inferred_param);
    let slot_index = args.slot_index.or(inferred_slot);

    let func = effective_func(args);
    let addr = effective_addr(args);

    if param_index.is_some() || slot_index.is_some() || args.symbol.is_some() || var_name.is_none()
    {
        return handle_set_type(
            sess,
            SetTypeArgs {
                ty,
                func,
                target: None,
                addr,
                symbol: args.symbol.clone(),
                param_index,
                slot_index,
                budget: args.budget,
            },
        );
    }

    // Named local variable without numeric slot/param index: record typed annotation on function entry.
    let vname = var_name.unwrap_or("local");
    let target_sel = func
        .as_ref()
        .map(|s| s.as_str())
        .or_else(|| addr.as_ref().map(|a| a.as_str()))
        .ok_or_else(|| {
            AgentError::InvalidArgument(
                "set_local_variable_type requires `function_name`/`func` or `addr`".to_string(),
            )
        })?;
    let frec = sess.resolve_function(target_sel)?;
    let ty_label = match ty {
        TypeSpec::Text(s) => s,
        TypeSpec::Object(ref spec) => serde_json::to_string(spec)?,
    };
    handle_set_comment(
        sess,
        SetCommentArgs {
            addr: HexAddr(format_hex_addr(frec.entry.offset)),
            text: ty_label,
            key: Some(format!("var.type.{vname}")),
            budget: args.budget,
        },
    )
}

pub(super) fn handle_list_scopes(
    sess: &ProjectSession,
    args: &GhidraCompatArgs,
    include_types: bool,
) -> Result<GhidraScopesResponse, AgentError> {
    let view = sess.view()?;
    let filter = effective_filter(args).map(|s| s.to_ascii_lowercase());
    let mut scopes: BTreeSet<String> = BTreeSet::new();
    let mut record_prefixes = |full: &str| {
        let mut rest = full;
        while let Some((prefix, _tail)) = rest.rsplit_once("::") {
            let trimmed = prefix.trim();
            if !trimmed.is_empty() {
                let _ins = scopes.insert(trimmed.to_string());
            }
            rest = trimmed;
        }
    };
    for f in view.functions() {
        record_prefixes(&f.name);
    }
    for s in view.symbols() {
        record_prefixes(&s.name);
    }
    if include_types {
        for (_tid, td) in view.types().iter() {
            let name = match td {
                TypeDef::Struct { name, .. }
                | TypeDef::Union { name, .. }
                | TypeDef::Enum { name, .. } => name.as_str(),
                _ => "",
            };
            if !name.is_empty() {
                let _ins = scopes.insert(name.to_string());
            }
        }
    }
    let items: Vec<String> = scopes
        .into_iter()
        .filter(|name| {
            filter
                .as_ref()
                .is_none_or(|needle| name.to_ascii_lowercase().contains(needle))
        })
        .collect();
    let page = paginate(
        &items,
        args.cursor.as_deref(),
        args.limit,
        DEFAULT_SCOPE_LIMIT,
        MAX_SCOPE_LIMIT,
    )?;
    Ok(GhidraScopesResponse {
        kind: if include_types { "class" } else { "namespace" },
        items: page.items,
        total: page.total,
        next_cursor: page.next_cursor,
        truncated: page.truncated,
    })
}

pub(super) fn handle_xrefs(
    workspace: &AgentWorkspace,
    args: &GhidraCompatArgs,
    to_target: bool,
) -> Result<GhidraXrefsResponse, AgentError> {
    let parsed = match effective_addr(args) {
        Some(a) => a.parse_u64()?,
        None => {
            return Err(AgentError::InvalidArgument(format!(
                "{} requires `addr` (or `address`)",
                if to_target {
                    "get_xrefs_to"
                } else {
                    "get_xrefs_from"
                }
            )));
        }
    };
    let sess = workspace.active_session();
    let view = sess.view()?;
    let mut xrefs: Vec<GhidraXrefItem> = Vec::new();
    let mut seen: BTreeSet<(String, String, String)> = BTreeSet::new();

    for edge in view.indirect_edges() {
        let matched = if to_target {
            edge.to.offset == parsed
        } else {
            edge.from.offset == parsed
        };
        if matched {
            let from_s = format_hex_addr(edge.from.offset);
            let to_s = format_hex_addr(edge.to.offset);
            if seen.insert((from_s.clone(), to_s.clone(), "indirect".to_string())) {
                xrefs.push(GhidraXrefItem {
                    kind: "indirect",
                    reloc_kind: None,
                    from_func: None,
                    from: from_s,
                    name: None,
                    to: to_s,
                    text: None,
                });
            }
        }
    }
    for reloc in view.relocations() {
        let target_off = reloc.target_addr.map(|a| a.offset);
        let matched = if to_target {
            target_off == Some(parsed)
        } else {
            reloc.addr.offset == parsed
        };
        if matched && let Some(t_off) = target_off {
            let from_s = format_hex_addr(reloc.addr.offset);
            let to_s = format_hex_addr(t_off);
            if seen.insert((from_s.clone(), to_s.clone(), "reloc".to_string())) {
                xrefs.push(GhidraXrefItem {
                    kind: "reloc",
                    reloc_kind: Some(reloc.kind.clone()),
                    from_func: None,
                    from: from_s,
                    name: None,
                    to: to_s,
                    text: None,
                });
            }
        }
    }

    let q_call = if to_target {
        format!(
            "select From, Site, Name, To from call_edge(From, Site, Name, To) where To == 0x{parsed:x}."
        )
    } else {
        format!(
            "select From, Site, Name, To from call_edge(From, Site, Name, To) where From == 0x{parsed:x}."
        )
    };
    if let Ok(rep) = sess.run_gndql(&q_call, gndli_query::QueryBudget::default()) {
        for qr in rep.results {
            for row in qr.rows {
                if row.len() >= 4 {
                    let from_s = row[0].to_string();
                    let site_s = row[1].to_string();
                    let name_s = row[2].to_string();
                    let to_s = row[3].to_string();
                    if seen.insert((site_s.clone(), to_s.clone(), "call".to_string())) {
                        xrefs.push(GhidraXrefItem {
                            kind: "call",
                            reloc_kind: None,
                            from_func: Some(from_s),
                            from: site_s,
                            name: Some(name_s),
                            to: to_s,
                            text: None,
                        });
                    }
                }
            }
        }
    }

    let q_str = if to_target {
        format!(
            "select Fn, Site, StrAddr, Text from string_ref(Fn, Site, StrAddr, Text) where StrAddr == 0x{parsed:x}."
        )
    } else {
        format!(
            "select Fn, Site, StrAddr, Text from string_ref(Fn, Site, StrAddr, Text) where Fn == 0x{parsed:x} || Site == 0x{parsed:x}."
        )
    };
    if let Ok(rep) = sess.run_gndql(&q_str, gndli_query::QueryBudget::default()) {
        for qr in rep.results {
            for row in qr.rows {
                if row.len() >= 4 {
                    let fn_s = row[0].to_string();
                    let site_s = row[1].to_string();
                    let str_s = row[2].to_string();
                    let text_s = row[3].to_string();
                    if seen.insert((site_s.clone(), str_s.clone(), "string".to_string())) {
                        xrefs.push(GhidraXrefItem {
                            kind: "string_ref",
                            reloc_kind: None,
                            from_func: Some(fn_s),
                            from: site_s,
                            name: None,
                            to: str_s,
                            text: Some(text_s),
                        });
                    }
                }
            }
        }
    }

    Ok(GhidraXrefsResponse {
        direction: if to_target { "to" } else { "from" },
        addr: format_hex_addr(parsed),
        count: xrefs.len(),
        xrefs,
    })
}

pub(super) fn handle_rename_variable(
    sess: &ProjectSession,
    args: &GhidraCompatArgs,
) -> Result<GhidraRenameVarResponse, AgentError> {
    let func_sel = effective_func(args)
        .map(|s| s.0)
        .or_else(|| effective_addr(args).map(|a| a.0))
        .ok_or_else(|| {
            AgentError::InvalidArgument(
                "rename_variable requires `func` (or `function_name`/`addr`)".to_string(),
            )
        })?;
    let var_name = args
        .old_name
        .as_deref()
        .or(args.var_name.as_deref())
        .or(args.variable_name.as_deref())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            AgentError::InvalidArgument(
                "rename_variable requires `old_name` (or `var_name`/`variable_name`)".to_string(),
            )
        })?;
    let new_name = args
        .new_name
        .as_deref()
        .or(args.name.as_deref())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            AgentError::InvalidArgument(
                "rename_variable requires `new_name` (or `name`)".to_string(),
            )
        })?;
    let frec = sess.resolve_function(&func_sel)?;
    let key = format!("var.rename.{var_name}");
    let outcome = handle_set_comment(
        sess,
        SetCommentArgs {
            addr: HexAddr(format_hex_addr(frec.entry.offset)),
            text: new_name.to_string(),
            key: Some(key),
            budget: args.budget,
        },
    )?;
    Ok(GhidraRenameVarResponse {
        func: frec.name,
        entry: format_hex_addr(frec.entry.offset),
        old_name: var_name.to_string(),
        new_name: new_name.to_string(),
        stored_as: format!("annotation:var.rename.{var_name}"),
        outcome,
    })
}
