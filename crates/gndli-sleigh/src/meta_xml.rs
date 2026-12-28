//! Clean-room `roxmltree` parsers for Ghidra `.ldefs`, `.pspec`, and `.cspec` metadata.

use std::collections::BTreeMap;

use gndli_core::Endianness;
use roxmltree::{Document, Node};

use crate::error::SleighError;
use crate::model::{
    CallingConvSpec, CompilerRef, CompilerSpec, ContextSetEntry, DefaultMemoryBlock, DefaultSymbol,
    LanguageDef, ParamEntry, ProcessorSpec, StackPointerSpec, StorageLocation, TrackedSetEntry,
};
use crate::overlay::{CallFixup, CallOtherFixup};

/// Parses a Ghidra `.ldefs` language-definitions document.
pub fn parse_ldefs(xml: &str) -> Result<Vec<LanguageDef>, SleighError> {
    let doc = parse_xml("ldefs", xml)?;
    let root = doc.root_element();
    if root.tag_name().name() != "language_definitions" {
        return Err(xml_err(
            "ldefs",
            format!(
                "expected <language_definitions>, found <{}>",
                root.tag_name().name()
            ),
        ));
    }

    let mut defs = Vec::new();
    for node in root.children().filter(|n| n.has_tag_name("language")) {
        let id = req_attr("ldefs", node, "id")?.to_string();
        let processor = req_attr("ldefs", node, "processor")?.to_string();
        let endian = match req_attr("ldefs", node, "endian")? {
            "little" => Endianness::Little,
            "big" => Endianness::Big,
            other => {
                return Err(xml_err(
                    "ldefs",
                    format!("invalid endian `{other}` on language `{id}`"),
                ));
            }
        };
        let size_str = req_attr("ldefs", node, "size")?;
        let size = parse_u64_auto(size_str)
            .and_then(|v| u32::try_from(v).map_err(|err| err.to_string()))
            .map_err(|msg| {
                xml_err(
                    "ldefs",
                    format!("invalid size `{size_str}` on `{id}`: {msg}"),
                )
            })?;
        let variant = node.attribute("variant").unwrap_or("default").to_string();
        let version = node.attribute("version").unwrap_or("1.0").to_string();
        let sla_file = req_attr("ldefs", node, "slafile")?.to_string();
        let processor_spec = req_attr("ldefs", node, "processorspec")?.to_string();
        let deprecated = node.attribute("deprecated") == Some("true");

        let mut description = String::new();
        let mut compilers = Vec::new();
        let mut external_names = Vec::new();

        for child in node.children().filter(Node::is_element) {
            match child.tag_name().name() {
                "description" => {
                    if let Some(text) = child.text() {
                        description = text.trim().to_string();
                    }
                }
                "compiler" => {
                    compilers.push(CompilerRef {
                        id: req_attr("ldefs", child, "id")?.to_string(),
                        name: child.attribute("name").unwrap_or_default().to_string(),
                        spec: req_attr("ldefs", child, "spec")?.to_string(),
                    });
                }
                "external_name" => {
                    if let (Some(tool), Some(name)) =
                        (child.attribute("tool"), child.attribute("name"))
                    {
                        external_names.push((tool.to_string(), name.to_string()));
                    }
                }
                _ => {}
            }
        }

        defs.push(LanguageDef {
            id,
            processor,
            endian,
            size,
            variant,
            version,
            sla_file,
            processor_spec,
            description,
            compilers,
            external_names,
            deprecated,
        });
    }
    Ok(defs)
}

/// Parses a Ghidra `.pspec` processor-specification document.
pub fn parse_pspec(xml: &str) -> Result<ProcessorSpec, SleighError> {
    let doc = parse_xml("pspec", xml)?;
    let root = doc.root_element();
    if root.tag_name().name() != "processor_spec" {
        return Err(xml_err(
            "pspec",
            format!(
                "expected <processor_spec>, found <{}>",
                root.tag_name().name()
            ),
        ));
    }

    let mut spec = ProcessorSpec::default();
    for child in root.children().filter(Node::is_element) {
        match child.tag_name().name() {
            "programcounter" => {
                if let Some(reg) = child.attribute("register") {
                    spec.program_counter = Some(reg.to_string());
                }
            }
            "properties" => {
                for prop in child.children().filter(|n| n.has_tag_name("property")) {
                    if let (Some(k), Some(v)) = (prop.attribute("key"), prop.attribute("value")) {
                        spec.properties.insert(k.to_string(), v.to_string());
                    }
                }
            }
            "context_data" => parse_context_data(child, &mut spec)?,
            "register_data" => {
                for reg in child.children().filter(|n| n.has_tag_name("register")) {
                    if let (Some(name), Some(alias)) =
                        (reg.attribute("name"), reg.attribute("alias"))
                    {
                        spec.register_aliases
                            .insert(alias.to_string(), name.to_string());
                    }
                }
            }
            "default_symbols" => parse_default_symbols(child, &mut spec.default_symbols)?,
            "default_memory_blocks" => {
                parse_default_memory_blocks(child, &mut spec.default_memory_blocks)?;
            }
            _ => {}
        }
    }
    Ok(spec)
}

fn parse_context_data(node: Node<'_, '_>, spec: &mut ProcessorSpec) -> Result<(), SleighError> {
    for child in node.children().filter(Node::is_element) {
        match child.tag_name().name() {
            "context_set" => {
                let space = child.attribute("space").map(str::to_string);
                for set in child.children().filter(|n| n.has_tag_name("set")) {
                    let name = req_attr("pspec", set, "name")?.to_string();
                    let val_str = req_attr("pspec", set, "val")?;
                    let value = parse_u64_auto(val_str).map_err(|msg| {
                        xml_err(
                            "pspec",
                            format!("invalid context_set `{name}` val `{val_str}`: {msg}"),
                        )
                    })?;
                    spec.context_set.push(ContextSetEntry {
                        space: space.clone(),
                        name,
                        value,
                    });
                }
            }
            "tracked_set" => {
                let space = child.attribute("space").map(str::to_string);
                for set in child.children().filter(|n| n.has_tag_name("set")) {
                    let name = req_attr("pspec", set, "name")?.to_string();
                    let val_str = req_attr("pspec", set, "val")?;
                    let value = parse_u64_auto(val_str).map_err(|msg| {
                        xml_err(
                            "pspec",
                            format!("invalid tracked_set `{name}` val `{val_str}`: {msg}"),
                        )
                    })?;
                    spec.tracked_set.push(TrackedSetEntry {
                        space: space.clone(),
                        name,
                        value,
                    });
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_default_symbols(
    node: Node<'_, '_>,
    out: &mut Vec<DefaultSymbol>,
) -> Result<(), SleighError> {
    let mut prev_space: Option<String> = None;
    for sym in node.children().filter(|n| n.has_tag_name("symbol")) {
        let name = req_attr("pspec", sym, "name")?.to_string();
        let addr_raw = req_attr("pspec", sym, "address")?.trim().to_string();
        let (space, offset, is_next) = if addr_raw == "next" {
            (prev_space.clone(), None, true)
        } else {
            let (sp, off) = parse_scoped_addr("pspec", &addr_raw)?;
            prev_space = sp.clone();
            (sp, Some(off), false)
        };
        let size = match sym.attribute("size") {
            Some(raw) => Some(
                parse_u64_auto(raw)
                    .and_then(|v| u32::try_from(v).map_err(|err| err.to_string()))
                    .map_err(|msg| {
                        xml_err(
                            "pspec",
                            format!("invalid symbol `{name}` size `{raw}`: {msg}"),
                        )
                    })?,
            ),
            None => None,
        };
        let entry = sym.attribute("entry") == Some("true");
        let symbol_type = sym.attribute("type").map(str::to_string);
        out.push(DefaultSymbol {
            name,
            space,
            offset,
            is_next,
            raw_address: addr_raw,
            size,
            entry,
            symbol_type,
        });
    }
    Ok(())
}

fn parse_default_memory_blocks(
    node: Node<'_, '_>,
    out: &mut Vec<DefaultMemoryBlock>,
) -> Result<(), SleighError> {
    for blk in node.children().filter(|n| n.has_tag_name("memory_block")) {
        let name = req_attr("pspec", blk, "name")?.to_string();
        let start_raw = req_attr("pspec", blk, "start_address")?;
        let (start_space, start_offset) = parse_scoped_addr("pspec", start_raw)?;
        let len_raw = req_attr("pspec", blk, "length")?;
        let length = parse_u64_auto(len_raw).map_err(|msg| {
            xml_err(
                "pspec",
                format!("invalid memory_block `{name}` length `{len_raw}`: {msg}"),
            )
        })?;
        let initialized = blk.attribute("initialized") == Some("true");
        let volatile = blk.attribute("volatile") == Some("true");
        let mode = blk.attribute("mode").map(str::to_string);
        out.push(DefaultMemoryBlock {
            name,
            start_space,
            start_offset,
            length,
            initialized,
            volatile,
            mode,
        });
    }
    Ok(())
}

/// Parses a Ghidra `.cspec` compiler-specification document.
pub fn parse_cspec(xml: &str) -> Result<CompilerSpec, SleighError> {
    let doc = parse_xml("cspec", xml)?;
    let root = doc.root_element();
    if root.tag_name().name() != "compiler_spec" {
        return Err(xml_err(
            "cspec",
            format!(
                "expected <compiler_spec>, found <{}>",
                root.tag_name().name()
            ),
        ));
    }

    let mut stack_pointer: Option<StackPointerSpec> = None;
    let mut return_address: Vec<StorageLocation> = Vec::new();
    let mut default_proto: Option<CallingConvSpec> = None;
    let mut prototypes: BTreeMap<String, CallingConvSpec> = BTreeMap::new();
    let mut call_fixups: Vec<CallFixup> = Vec::new();
    let mut call_other_fixups: Vec<CallOtherFixup> = Vec::new();

    for child in root.children().filter(Node::is_element) {
        match child.tag_name().name() {
            "stackpointer" => {
                stack_pointer = Some(StackPointerSpec {
                    register: req_attr("cspec", child, "register")?.to_string(),
                    space: child.attribute("space").unwrap_or("ram").to_string(),
                    growth_positive: child.attribute("growth") == Some("positive"),
                });
            }
            "returnaddress" => {
                return_address = parse_storage_children("cspec", child)?;
            }
            _ => {}
        }
    }

    for child in root.children().filter(Node::is_element) {
        match child.tag_name().name() {
            "default_proto" => {
                if let Some(proto_node) = child.children().find(|n| n.has_tag_name("prototype")) {
                    let proto = parse_prototype(
                        proto_node,
                        true,
                        stack_pointer.as_ref().map(|sp| sp.register.as_str()),
                        &return_address,
                    )?;
                    prototypes.insert(proto.name.clone(), proto.clone());
                    default_proto = Some(proto);
                }
            }
            "prototype" => {
                let proto = parse_prototype(
                    child,
                    false,
                    stack_pointer.as_ref().map(|sp| sp.register.as_str()),
                    &return_address,
                )?;
                prototypes.insert(proto.name.clone(), proto);
            }
            "callfixup" => {
                call_fixups.push(parse_callfixup(child)?);
            }
            "callotherfixup" => {
                call_other_fixups.push(parse_callotherfixup(child)?);
            }
            _ => {}
        }
    }

    Ok(CompilerSpec {
        stack_pointer,
        return_address,
        default_proto,
        prototypes,
        call_fixups,
        call_other_fixups,
    })
}

fn parse_prototype(
    node: Node<'_, '_>,
    is_default: bool,
    stack_pointer: Option<&str>,
    default_ret_addr: &[StorageLocation],
) -> Result<CallingConvSpec, SleighError> {
    let name = req_attr("cspec", node, "name")?.to_string();
    let extrapop = match node.attribute("extrapop") {
        None | Some("unknown") => None,
        Some(raw) => Some(parse_i64_auto(raw).map_err(|msg| {
            xml_err(
                "cspec",
                format!("invalid extrapop `{raw}` on `{name}`: {msg}"),
            )
        })?),
    };
    let stack_shift = match node.attribute("stackshift") {
        None => 0,
        Some(raw) => parse_i64_auto(raw).map_err(|msg| {
            xml_err(
                "cspec",
                format!("invalid stackshift `{raw}` on `{name}`: {msg}"),
            )
        })?,
    };

    let mut params = Vec::new();
    let mut returns = Vec::new();
    let mut killed_by_call = Vec::new();
    let mut unaffected = Vec::new();
    let mut return_address = default_ret_addr.to_vec();
    let mut stack_align: Option<u32> = None;

    for child in node.children().filter(Node::is_element) {
        match child.tag_name().name() {
            "input" => {
                parse_pentry_container(child, &mut params, &mut stack_align, None)?;
            }
            "output" => {
                parse_pentry_container(child, &mut returns, &mut None, None)?;
            }
            "killedbycall" => {
                killed_by_call.extend(parse_storage_children("cspec", child)?);
            }
            "unaffected" => {
                unaffected.extend(parse_storage_children("cspec", child)?);
            }
            "returnaddress" => {
                return_address = parse_storage_children("cspec", child)?;
            }
            _ => {}
        }
    }

    Ok(CallingConvSpec {
        name,
        is_default,
        stack_pointer: stack_pointer.map(str::to_string),
        stack_shift,
        stack_align,
        extrapop,
        return_address,
        params,
        returns,
        killed_by_call,
        unaffected,
    })
}

fn parse_pentry_container(
    node: Node<'_, '_>,
    out: &mut Vec<ParamEntry>,
    stack_align: &mut Option<u32>,
    group_id: Option<u32>,
) -> Result<(), SleighError> {
    let mut next_group = 0u32;
    for child in node.children().filter(Node::is_element) {
        match child.tag_name().name() {
            "pentry" => {
                let entry = parse_pentry(child, group_id)?;
                if stack_align.is_none()
                    && matches!(
                        entry.location,
                        StorageLocation::Addr { ref space, .. } if space == "stack"
                    )
                {
                    *stack_align = entry.align;
                }
                out.push(entry);
            }
            "group" => {
                let gid = next_group;
                next_group = next_group.saturating_add(1);
                parse_pentry_container(child, out, stack_align, Some(gid))?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_pentry(node: Node<'_, '_>, group_id: Option<u32>) -> Result<ParamEntry, SleighError> {
    let min_size = parse_opt_u32("cspec", node, "minsize")?.unwrap_or(1);
    let max_size = parse_opt_u32("cspec", node, "maxsize")?.unwrap_or(min_size);
    let align = parse_opt_u32("cspec", node, "align")?;
    let metatype = node.attribute("metatype").map(str::to_string);
    let locs = parse_storage_children("cspec", node)?;
    let location = locs.into_iter().next().ok_or_else(|| {
        xml_err(
            "cspec",
            "<pentry> missing storage location element".to_string(),
        )
    })?;
    Ok(ParamEntry {
        min_size,
        max_size,
        align,
        metatype,
        location,
        group_id,
    })
}

fn parse_storage_children(
    kind: &'static str,
    node: Node<'_, '_>,
) -> Result<Vec<StorageLocation>, SleighError> {
    let mut out = Vec::new();
    for child in node.children().filter(Node::is_element) {
        match child.tag_name().name() {
            "register" => {
                out.push(StorageLocation::Register {
                    name: req_attr(kind, child, "name")?.to_string(),
                });
            }
            "addr" | "varnode" => {
                let space = req_attr(kind, child, "space")?.to_string();
                let off_raw = child.attribute("offset").unwrap_or("0");
                let offset = parse_i64_auto(off_raw)
                    .map_err(|msg| xml_err(kind, format!("invalid offset `{off_raw}`: {msg}")))?
                    as u64;
                let size = parse_opt_u32(kind, child, "size")?;
                out.push(StorageLocation::Addr {
                    space,
                    offset,
                    size,
                });
            }
            "join" => {
                let mut pieces = Vec::new();
                for idx in 1..=8 {
                    let attr_name = format!("piece{idx}");
                    if let Some(raw) = child.attribute(attr_name.as_str()) {
                        pieces.push(parse_join_piece(kind, raw)?);
                    }
                }
                out.push(StorageLocation::Join { pieces });
            }
            _ => {}
        }
    }
    Ok(out)
}

fn parse_join_piece(kind: &'static str, raw: &str) -> Result<(String, u64, u32), SleighError> {
    let parts: Vec<&str> = raw.split(':').collect();
    if parts.len() != 3 {
        return Err(xml_err(kind, format!("invalid <join> piece `{raw}`")));
    }
    let space = parts[0].trim().to_string();
    let offset = parse_u64_auto(parts[1])
        .map_err(|msg| xml_err(kind, format!("invalid <join> piece offset `{raw}`: {msg}")))?;
    let size = parse_u64_auto(parts[2])
        .and_then(|v| u32::try_from(v).map_err(|err| err.to_string()))
        .map_err(|msg| xml_err(kind, format!("invalid <join> piece size `{raw}`: {msg}")))?;
    Ok((space, offset, size))
}

fn parse_callfixup(node: Node<'_, '_>) -> Result<CallFixup, SleighError> {
    let name = req_attr("cspec", node, "name")?.to_string();
    let mut targets = Vec::new();
    let mut pcode_body = String::new();
    for child in node.children().filter(Node::is_element) {
        match child.tag_name().name() {
            "target" => {
                if let Some(t) = child.attribute("name") {
                    targets.push(t.to_string());
                }
            }
            "pcode" => {
                if let Some(body) = child.children().find(|n| n.has_tag_name("body"))
                    && let Some(text) = body.text()
                {
                    pcode_body = text.trim().to_string();
                }
            }
            _ => {}
        }
    }
    Ok(CallFixup {
        name,
        targets,
        pcode_body,
        compiled_ops: None,
    })
}

fn parse_callotherfixup(node: Node<'_, '_>) -> Result<CallOtherFixup, SleighError> {
    let target_op = req_attr("cspec", node, "targetop")?.to_string();
    let mut inputs = Vec::new();
    let mut output = None;
    let mut pcode_body = String::new();
    if let Some(pcode) = node.children().find(|n| n.has_tag_name("pcode")) {
        for child in pcode.children().filter(Node::is_element) {
            match child.tag_name().name() {
                "input" => {
                    if let Some(n) = child.attribute("name") {
                        inputs.push(n.to_string());
                    }
                }
                "output" => {
                    if let Some(n) = child.attribute("name") {
                        output = Some(n.to_string());
                    }
                }
                "body" => {
                    if let Some(text) = child.text() {
                        pcode_body = text.trim().to_string();
                    }
                }
                _ => {}
            }
        }
    }
    Ok(CallOtherFixup {
        target_op,
        inputs,
        output,
        pcode_body,
        compiled_ops: None,
    })
}

fn parse_scoped_addr(kind: &'static str, raw: &str) -> Result<(Option<String>, u64), SleighError> {
    let trimmed = raw.trim();
    let (space, off_str) = match trimmed.split_once(':') {
        Some((sp, off)) => (Some(sp.trim().to_string()), off.trim()),
        None => (None, trimmed),
    };
    // In Ghidra `.pspec` XML, both `SPACE:OFFSET` and unscoped offsets (e.g. `RAM:0128`, `FFFA`,
    // `0x0200`) are hexadecimal (`AddressFactory::getAddress`).
    let hex = off_str
        .strip_prefix("0x")
        .or_else(|| off_str.strip_prefix("0X"))
        .unwrap_or(off_str);
    let offset = u64::from_str_radix(hex, 16)
        .map_err(|msg| xml_err(kind, format!("invalid address `{raw}`: {msg}")))?;
    Ok((space, offset))
}

fn parse_opt_u32(
    kind: &'static str,
    node: Node<'_, '_>,
    attr: &str,
) -> Result<Option<u32>, SleighError> {
    match node.attribute(attr) {
        None => Ok(None),
        Some(raw) => {
            let val = parse_u64_auto(raw)
                .and_then(|v| u32::try_from(v).map_err(|err| err.to_string()))
                .map_err(|msg| xml_err(kind, format!("invalid `{attr}` value `{raw}`: {msg}")))?;
            Ok(Some(val))
        }
    }
}

fn parse_u64_auto(raw: &str) -> Result<u64, String> {
    let s = raw.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|err| err.to_string())
    } else {
        s.parse::<u64>().map_err(|err| err.to_string())
    }
}

fn parse_i64_auto(raw: &str) -> Result<i64, String> {
    let s = raw.trim();
    if let Some(rest) = s.strip_prefix('-') {
        let mag = parse_u64_auto(rest)?;
        if mag == (i64::MAX as u64) + 1 {
            Ok(i64::MIN)
        } else {
            i64::try_from(mag)
                .map(|v| -v)
                .map_err(|err| err.to_string())
        }
    } else {
        let rest = s.strip_prefix('+').unwrap_or(s);
        let mag = parse_u64_auto(rest)?;
        i64::try_from(mag).map_err(|err| err.to_string())
    }
}

fn parse_xml<'a>(kind: &'static str, xml: &'a str) -> Result<Document<'a>, SleighError> {
    Document::parse(xml).map_err(|err| xml_err(kind, err.to_string()))
}

fn req_attr<'a>(
    kind: &'static str,
    node: Node<'a, '_>,
    attr: &str,
) -> Result<&'a str, SleighError> {
    node.attribute(attr).ok_or_else(|| {
        xml_err(
            kind,
            format!(
                "missing required attribute `{attr}` on <{}>",
                node.tag_name().name()
            ),
        )
    })
}

fn xml_err(kind: &'static str, message: String) -> SleighError {
    SleighError::Xml { kind, message }
}
