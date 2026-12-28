//! WebAssembly binary module parser backed by `wasmparser`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use wasmparser::{Name, NameSectionReader, Parser, Payload, TypeRef};

use crate::error::LoaderError;
use crate::polyglot::{
    MAX_POLYGLOT_ENTRIES, RuntimeEngine, RuntimeInspection, RuntimeKind, RuntimeSymbol,
    check_size_cap, parse_err,
};

/// Summary of one top-level WebAssembly section.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmSectionSummary {
    /// Section name (e.g. `"type"`, `"import"`, `"function"`, `"custom:name"`).
    pub name: String,
    /// Byte offset inside the module.
    pub offset: u64,
    /// Payload byte length.
    pub size: u64,
}

/// Imported WebAssembly item.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmImportInfo {
    /// Import module name.
    pub module: String,
    /// Import field name.
    pub name: String,
    /// Kind label (`"func"`, `"table"`, `"memory"`, `"global"`, `"tag"`).
    pub kind: String,
    /// Assigned index within that kind's index space (for functions).
    pub index: u32,
}

/// Exported WebAssembly item.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmExportInfo {
    /// Export name.
    pub name: String,
    /// Kind label (`"func"`, `"table"`, `"memory"`, `"global"`, `"tag"`).
    pub kind: String,
    /// Exported item index.
    pub index: u32,
}

/// Defined WebAssembly function summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmFuncInfo {
    /// Global function index (after imported functions).
    pub index: u32,
    /// Signature type index.
    pub type_index: u32,
    /// Optional name resolved from the custom `name` section or exports.
    pub name: Option<String>,
    /// Optional code-body byte offset.
    pub code_offset: Option<u64>,
    /// Optional code-body byte length.
    pub code_size: Option<u64>,
}

/// WebAssembly linear memory declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmMemoryInfo {
    /// Initial size in 64 KiB pages.
    pub initial: u64,
    /// Optional maximum size in 64 KiB pages.
    pub maximum: Option<u64>,
    /// `true` for 64-bit memory (`memory64`).
    pub memory64: bool,
    /// `true` for shared memory (threads).
    pub shared: bool,
}

/// Parsed summary of a WebAssembly binary module.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmInfo {
    /// Binary format version (`1`).
    pub version: u16,
    /// Ordered section summaries.
    pub sections: Vec<WasmSectionSummary>,
    /// Total type entries declared.
    pub type_count: usize,
    /// Imported items.
    pub imports: Vec<WasmImportInfo>,
    /// Exported items.
    pub exports: Vec<WasmExportInfo>,
    /// Defined (non-imported) functions.
    pub functions: Vec<WasmFuncInfo>,
    /// Defined linear memories.
    pub memories: Vec<WasmMemoryInfo>,
    /// Optional module name from the custom `name` section.
    pub module_name: Option<String>,
    /// Custom `name` section function names keyed by function index.
    pub func_names: BTreeMap<u32, String>,
}

/// Parse a WebAssembly binary module using `wasmparser` (strictly capped).
pub fn parse_wasm(bytes: &[u8]) -> Result<WasmInfo, LoaderError> {
    check_size_cap(bytes.len(), "wasm")?;
    if bytes.len() < 8 || &bytes[..4] != b"\0asm" {
        return Err(parse_err("missing \\0asm magic"));
    }
    let mut info = WasmInfo {
        version: 0,
        sections: Vec::new(),
        type_count: 0,
        imports: Vec::new(),
        exports: Vec::new(),
        functions: Vec::new(),
        memories: Vec::new(),
        module_name: None,
        func_names: BTreeMap::new(),
    };
    let mut imported_funcs = 0u32;
    let mut code_cursor = 0usize;
    let mut export_func_names: BTreeMap<u32, String> = BTreeMap::new();

    for payload in Parser::new(0).parse_all(bytes) {
        let payload = payload.map_err(|e| parse_err(format!("wasmparser: {e}")))?;
        if info.sections.len() >= MAX_POLYGLOT_ENTRIES {
            return Err(parse_err("wasm section count exceeds limit"));
        }
        match payload {
            Payload::Version { num, encoding, .. } => {
                if encoding != wasmparser::Encoding::Module {
                    return Err(parse_err(
                        "WebAssembly components are not supported (expected core module)",
                    ));
                }
                info.version = num;
            }
            Payload::TypeSection(reader) => {
                let r = reader.range();
                info.sections.push(WasmSectionSummary {
                    name: "type".into(),
                    offset: r.start,
                    size: r.end.saturating_sub(r.start),
                });
                info.type_count = info.type_count.saturating_add(reader.count() as usize);
            }
            Payload::ImportSection(reader) => {
                let r = reader.range();
                info.sections.push(WasmSectionSummary {
                    name: "import".into(),
                    offset: r.start,
                    size: r.end.saturating_sub(r.start),
                });
                for imp_group in reader {
                    let imp_group =
                        imp_group.map_err(|e| parse_err(format!("wasm import: {e}")))?;
                    for imp in imp_group {
                        let (_off, imp) =
                            imp.map_err(|e| parse_err(format!("wasm import: {e}")))?;
                        if info.imports.len() >= MAX_POLYGLOT_ENTRIES {
                            return Err(parse_err("wasm import count exceeds limit"));
                        }
                        let (kind, idx) = match imp.ty {
                            TypeRef::Func(_) | TypeRef::FuncExact(_) => {
                                let i = imported_funcs;
                                imported_funcs = imported_funcs.saturating_add(1);
                                ("func", i)
                            }
                            TypeRef::Table(_) => ("table", 0),
                            TypeRef::Memory(_) => ("memory", 0),
                            TypeRef::Global(_) => ("global", 0),
                            TypeRef::Tag(_) => ("tag", 0),
                        };
                        info.imports.push(WasmImportInfo {
                            module: imp.module.to_string(),
                            name: imp.name.to_string(),
                            kind: kind.to_string(),
                            index: idx,
                        });
                    }
                }
            }
            Payload::FunctionSection(reader) => {
                let r = reader.range();
                info.sections.push(WasmSectionSummary {
                    name: "function".into(),
                    offset: r.start,
                    size: r.end.saturating_sub(r.start),
                });
                for (i, ty) in reader.into_iter().enumerate() {
                    if info.functions.len() >= MAX_POLYGLOT_ENTRIES {
                        return Err(parse_err("wasm function count exceeds limit"));
                    }
                    let type_index = ty.map_err(|e| parse_err(format!("wasm func: {e}")))?;
                    info.functions.push(WasmFuncInfo {
                        index: imported_funcs.saturating_add(i as u32),
                        type_index,
                        name: None,
                        code_offset: None,
                        code_size: None,
                    });
                }
            }
            Payload::MemorySection(reader) => {
                let r = reader.range();
                info.sections.push(WasmSectionSummary {
                    name: "memory".into(),
                    offset: r.start,
                    size: r.end.saturating_sub(r.start),
                });
                for mem in reader {
                    if info.memories.len() >= MAX_POLYGLOT_ENTRIES {
                        break;
                    }
                    let m = mem.map_err(|e| parse_err(format!("wasm memory: {e}")))?;
                    info.memories.push(WasmMemoryInfo {
                        initial: m.initial,
                        maximum: m.maximum,
                        memory64: m.memory64,
                        shared: m.shared,
                    });
                }
            }
            Payload::ExportSection(reader) => {
                let r = reader.range();
                info.sections.push(WasmSectionSummary {
                    name: "export".into(),
                    offset: r.start,
                    size: r.end.saturating_sub(r.start),
                });
                for exp in reader {
                    if info.exports.len() >= MAX_POLYGLOT_ENTRIES {
                        return Err(parse_err("wasm export count exceeds limit"));
                    }
                    let e = exp.map_err(|e| parse_err(format!("wasm export: {e}")))?;
                    let kind = match e.kind {
                        wasmparser::ExternalKind::Func | wasmparser::ExternalKind::FuncExact => {
                            export_func_names
                                .entry(e.index)
                                .or_insert_with(|| e.name.to_string());
                            "func"
                        }
                        wasmparser::ExternalKind::Table => "table",
                        wasmparser::ExternalKind::Memory => "memory",
                        wasmparser::ExternalKind::Global => "global",
                        wasmparser::ExternalKind::Tag => "tag",
                    };
                    info.exports.push(WasmExportInfo {
                        name: e.name.to_string(),
                        kind: kind.to_string(),
                        index: e.index,
                    });
                }
            }
            Payload::CodeSectionStart {
                unchecked_range, ..
            } => {
                if unchecked_range.end > bytes.len() as u64 {
                    return Err(parse_err("wasm code section exceeds module bounds"));
                }
                info.sections.push(WasmSectionSummary {
                    name: "code".into(),
                    offset: unchecked_range.start,
                    size: unchecked_range.end.saturating_sub(unchecked_range.start),
                });
            }
            Payload::CodeSectionEntry(body) => {
                let r = body.range();
                if let Some(f) = info.functions.get_mut(code_cursor) {
                    f.code_offset = Some(r.start);
                    f.code_size = Some(r.end.saturating_sub(r.start));
                }
                code_cursor += 1;
            }
            Payload::CustomSection(reader) => {
                let cname = reader.name();
                let r = reader.range();
                info.sections.push(WasmSectionSummary {
                    name: format!("custom:{cname}"),
                    offset: r.start,
                    size: r.end.saturating_sub(r.start),
                });
                if cname == "name" {
                    let nr = NameSectionReader::new(wasmparser::BinaryReader::new(
                        reader.data(),
                        reader.data_offset(),
                    ));
                    for sub in nr {
                        let Ok(sub) = sub else { break };
                        match sub {
                            Name::Module { name, .. } => info.module_name = Some(name.to_string()),
                            Name::Function(map) => {
                                for naming in map {
                                    if info.func_names.len() >= MAX_POLYGLOT_ENTRIES {
                                        break;
                                    }
                                    if let Ok(n) = naming {
                                        let _p =
                                            info.func_names.insert(n.index, n.name.to_string());
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            Payload::End(_) => break,
            _ => {}
        }
    }

    for f in &mut info.functions {
        f.name = info
            .func_names
            .get(&f.index)
            .cloned()
            .or_else(|| export_func_names.get(&f.index).cloned());
    }
    Ok(info)
}

/// [`RuntimeEngine`] for WebAssembly binary modules.
#[derive(Clone, Copy, Debug, Default)]
pub struct WasmEngine;

impl RuntimeEngine for WasmEngine {
    fn kind(&self) -> RuntimeKind {
        RuntimeKind::Wasm
    }

    fn detect(&self, bytes: &[u8]) -> bool {
        bytes.len() >= 8 && &bytes[..4] == b"\0asm"
    }

    fn inspect(&self, bytes: &[u8]) -> Result<RuntimeInspection, LoaderError> {
        let info = parse_wasm(bytes)?;
        let mut symbols = Vec::new();
        for imp in &info.imports {
            if imp.kind == "func" {
                symbols.push(RuntimeSymbol {
                    name: format!("{}::{}", imp.module, imp.name),
                    address: None,
                    size: 0,
                    is_import: true,
                    is_export: false,
                });
            }
        }
        let exported: std::collections::BTreeSet<u32> = info
            .exports
            .iter()
            .filter(|e| e.kind == "func")
            .map(|e| e.index)
            .collect();
        for f in &info.functions {
            let name = f
                .name
                .clone()
                .unwrap_or_else(|| format!("wasm_func_{}", f.index));
            symbols.push(RuntimeSymbol {
                name,
                address: f.code_offset,
                size: f.code_size.unwrap_or(0),
                is_import: false,
                is_export: exported.contains(&f.index),
            });
        }
        let mut metadata = BTreeMap::new();
        let _p = metadata.insert("types".into(), info.type_count.to_string());
        let _p = metadata.insert("imports".into(), info.imports.len().to_string());
        let _p = metadata.insert("exports".into(), info.exports.len().to_string());
        let _p = metadata.insert("functions".into(), info.functions.len().to_string());
        let _p = metadata.insert("memories".into(), info.memories.len().to_string());
        if let Some(ref m) = info.module_name {
            let _p = metadata.insert("module_name".into(), m.clone());
        }
        Ok(RuntimeInspection {
            kind: RuntimeKind::Wasm,
            format_version: Some(info.version.to_string()),
            summary: format!(
                "wasm v{}: {} types, {} imports, {} exports, {} funcs, {} memories",
                info.version,
                info.type_count,
                info.imports.len(),
                info.exports.len(),
                info.functions.len(),
                info.memories.len()
            ),
            entries: info.sections.iter().map(|s| s.name.clone()).collect(),
            symbols,
            metadata,
            diagnostics: Vec::new(),
        })
    }
}
