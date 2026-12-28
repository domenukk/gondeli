// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Ghidra `.gdt` table extraction and deterministic `TypeStore` interning.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{FieldDef, ParamDef, ProgramTx, TypeDef, TypeId};

use crate::error::LoaderError;
use crate::type_archive::gdt_db4::{
    Db4File, FT_BINARY, FT_BOOL, FT_BYTE, FT_INT, FT_LONG, FT_SHORT, FT_STRING, TableSchema,
    gdt_err, unpack_gdt_container,
};
use crate::type_archive::{
    ArchiveImportStats, DataModel, ExistingNameCache, ImportedPrototype, TypeArchiveFormat,
    TypeArchiveIndex, TypeArchiveOptions, align_up_u64, default_ptr_for_tx, sanitize_align,
};

const MAX_RESOLVE_DEPTH: usize = 64;

/// Expected DB4 schema signature `(version, key_type, field_types)`.
struct ExpectedSchema {
    name: &'static str,
    version: i32,
    key_type: u8,
    field_types: &'static [u8],
}

const MASTER_FIELD_TYPES: &[u8] = &[
    FT_STRING, FT_INT, FT_INT, FT_BYTE, FT_BINARY, FT_STRING, FT_INT, FT_LONG, FT_INT,
];
const SCHEMA_DTM: ExpectedSchema = ExpectedSchema {
    name: "DataTypeManager",
    version: 0,
    key_type: FT_STRING,
    field_types: &[FT_STRING],
};
const SCHEMA_CC: ExpectedSchema = ExpectedSchema {
    name: "Calling Conventions",
    version: 0,
    key_type: FT_BYTE,
    field_types: &[FT_STRING],
};
const SCHEMA_BUILTINS: ExpectedSchema = ExpectedSchema {
    name: "Built-in datatypes",
    version: 0,
    key_type: FT_LONG,
    field_types: &[FT_STRING, FT_STRING, FT_LONG],
};
const SCHEMA_POINTERS: ExpectedSchema = ExpectedSchema {
    name: "Pointers",
    version: 2,
    key_type: FT_LONG,
    field_types: &[FT_LONG, FT_LONG, FT_BYTE],
};
const SCHEMA_ARRAYS: ExpectedSchema = ExpectedSchema {
    name: "Arrays",
    version: 1,
    key_type: FT_LONG,
    field_types: &[FT_LONG, FT_INT, FT_INT, FT_LONG],
};
const SCHEMA_TYPEDEFS: ExpectedSchema = ExpectedSchema {
    name: "Typedefs",
    version: 2,
    key_type: FT_LONG,
    field_types: &[
        FT_LONG, FT_SHORT, FT_STRING, FT_LONG, FT_LONG, FT_LONG, FT_LONG, FT_LONG,
    ],
};
const SCHEMA_COMPOSITES: ExpectedSchema = ExpectedSchema {
    name: "Composite Data Types",
    version: 6,
    key_type: FT_LONG,
    field_types: &[
        FT_STRING, FT_STRING, FT_BOOL, FT_LONG, FT_INT, FT_INT, FT_INT, FT_LONG, FT_LONG, FT_LONG,
        FT_LONG, FT_INT, FT_INT,
    ],
};
const SCHEMA_COMPONENTS: ExpectedSchema = ExpectedSchema {
    name: "Component Data Types",
    version: 0,
    key_type: FT_LONG,
    field_types: &[
        FT_LONG, FT_INT, FT_LONG, FT_STRING, FT_STRING, FT_INT, FT_INT,
    ],
};
const SCHEMA_ENUMS: ExpectedSchema = ExpectedSchema {
    name: "Enumeration Data Types",
    version: 1,
    key_type: FT_LONG,
    field_types: &[
        FT_STRING, FT_STRING, FT_LONG, FT_BYTE, FT_LONG, FT_LONG, FT_LONG, FT_LONG,
    ],
};
const SCHEMA_ENUM_VALS: ExpectedSchema = ExpectedSchema {
    name: "Enumeration Values",
    version: 1,
    key_type: FT_LONG,
    field_types: &[FT_STRING, FT_LONG, FT_LONG, FT_STRING],
};
const SCHEMA_FUNCS: ExpectedSchema = ExpectedSchema {
    name: "Function Definitions",
    version: 2,
    key_type: FT_LONG,
    field_types: &[
        FT_STRING, FT_STRING, FT_LONG, FT_LONG, FT_BYTE, FT_BYTE, FT_LONG, FT_LONG, FT_LONG,
        FT_LONG,
    ],
};
const SCHEMA_PARAMS: ExpectedSchema = ExpectedSchema {
    name: "Function Parameters",
    version: 1,
    key_type: FT_LONG,
    field_types: &[FT_LONG, FT_LONG, FT_STRING, FT_STRING, FT_INT, FT_INT],
};

struct BuiltinRow {
    name: String,
    class_name: String,
}

struct PointerRow {
    pointee_id: i64,
    length: i8,
}

struct ArrayRow {
    elem_id: i64,
    dimension: i32,
}

struct TypedefRow {
    target_id: i64,
    name: String,
}

struct CompositeRow {
    name: String,
    is_union: bool,
    length: i32,
    alignment: i32,
    pack: i32,
}

struct ComponentRow {
    key: i64,
    offset: i32,
    dt_id: i64,
    field_name: String,
    comp_size: i32,
    ordinal: i32,
}

struct EnumRow {
    name: String,
    size_bytes: i8,
}

struct EnumValRow {
    name: String,
    value: i64,
}

struct FuncRow {
    name: String,
    ret_id: i64,
    flags: u8,
    cc_id: i8,
}

struct ParamRow {
    key: i64,
    dt_id: i64,
    name: Option<String>,
    ordinal: i32,
}

struct ParsedGdtTables {
    item_name: String,
    dtm: BTreeMap<String, String>,
    calling_convs: BTreeMap<i8, String>,
    builtins: BTreeMap<i64, BuiltinRow>,
    pointers: BTreeMap<i64, PointerRow>,
    arrays: BTreeMap<i64, ArrayRow>,
    typedefs: BTreeMap<i64, TypedefRow>,
    composites: BTreeMap<i64, CompositeRow>,
    components: BTreeMap<i64, Vec<ComponentRow>>,
    enums: BTreeMap<i64, EnumRow>,
    enum_vals: BTreeMap<i64, Vec<EnumValRow>>,
    funcs: BTreeMap<i64, FuncRow>,
    params: BTreeMap<i64, Vec<ParamRow>>,
}

fn check_schema<'a>(
    tables: &'a BTreeMap<String, TableSchema>,
    expected: &ExpectedSchema,
) -> Result<Option<&'a TableSchema>, LoaderError> {
    let Some(schema) = tables.get(expected.name) else {
        return Ok(None);
    };
    if schema.version != expected.version {
        return Err(gdt_err(format!(
            "unsupported `{}` table schema version {} (expected {})",
            expected.name, schema.version, expected.version
        )));
    }
    if schema.key_type != expected.key_type || schema.field_types.as_slice() != expected.field_types
    {
        return Err(gdt_err(format!(
            "unexpected `{}` table column layout (key_type={}, fields={:?})",
            expected.name, schema.key_type, schema.field_types
        )));
    }
    Ok(Some(schema))
}

fn extract_tables(bytes: &[u8], max_uncompressed: usize) -> Result<ParsedGdtTables, LoaderError> {
    let unpacked = unpack_gdt_container(bytes, max_uncompressed)?;
    let db = Db4File::open(&unpacked.buffer_file)?;
    let master_root = db.master_root_id()?;
    if master_root < 0 {
        return Err(gdt_err(format!(
            "missing DB4 master table root buffer ({master_root})"
        )));
    }
    let master_rows = db.scan_long_key_table(master_root, MASTER_FIELD_TYPES)?;

    let mut tables = BTreeMap::new();
    for row in master_rows {
        let idx_col = row.fields[6].as_int();
        if idx_col != -1 {
            continue;
        }
        let Some(name) = row.fields[0].as_str() else {
            continue;
        };
        let _prev = tables.insert(
            name.to_string(),
            TableSchema {
                version: row.fields[1].as_int(),
                root_id: row.fields[2].as_int(),
                key_type: row.fields[3].as_byte() as u8,
                field_types: row.fields[4].as_bin().to_vec(),
            },
        );
    }

    let dtm = match check_schema(&tables, &SCHEMA_DTM)? {
        Some(s) => db.scan_string_kv_table(s.root_id)?,
        None => BTreeMap::new(),
    };
    let calling_convs = match check_schema(&tables, &SCHEMA_CC)? {
        Some(s) => db.scan_byte_string_table(s.root_id)?,
        None => BTreeMap::new(),
    };

    let mut builtins = BTreeMap::new();
    if let Some(s) = check_schema(&tables, &SCHEMA_BUILTINS)? {
        for r in db.scan_long_key_table(s.root_id, SCHEMA_BUILTINS.field_types)? {
            let _prev = builtins.insert(
                r.key,
                BuiltinRow {
                    name: r.fields[0].as_str().unwrap_or_default().to_string(),
                    class_name: r.fields[1].as_str().unwrap_or_default().to_string(),
                },
            );
        }
    }

    let mut pointers = BTreeMap::new();
    if let Some(s) = check_schema(&tables, &SCHEMA_POINTERS)? {
        for r in db.scan_long_key_table(s.root_id, SCHEMA_POINTERS.field_types)? {
            let _prev = pointers.insert(
                r.key,
                PointerRow {
                    pointee_id: r.fields[0].as_long(),
                    length: r.fields[2].as_byte(),
                },
            );
        }
    }

    let mut arrays = BTreeMap::new();
    if let Some(s) = check_schema(&tables, &SCHEMA_ARRAYS)? {
        for r in db.scan_long_key_table(s.root_id, SCHEMA_ARRAYS.field_types)? {
            let _prev = arrays.insert(
                r.key,
                ArrayRow {
                    elem_id: r.fields[0].as_long(),
                    dimension: r.fields[1].as_int(),
                },
            );
        }
    }

    let mut typedefs = BTreeMap::new();
    if let Some(s) = check_schema(&tables, &SCHEMA_TYPEDEFS)? {
        for r in db.scan_long_key_table(s.root_id, SCHEMA_TYPEDEFS.field_types)? {
            let _prev = typedefs.insert(
                r.key,
                TypedefRow {
                    target_id: r.fields[0].as_long(),
                    name: r.fields[2].as_str().unwrap_or_default().to_string(),
                },
            );
        }
    }

    let mut composites = BTreeMap::new();
    if let Some(s) = check_schema(&tables, &SCHEMA_COMPOSITES)? {
        for r in db.scan_long_key_table(s.root_id, SCHEMA_COMPOSITES.field_types)? {
            let _prev = composites.insert(
                r.key,
                CompositeRow {
                    name: r.fields[0].as_str().unwrap_or_default().to_string(),
                    is_union: r.fields[2].as_bool(),
                    length: r.fields[4].as_int(),
                    alignment: r.fields[5].as_int(),
                    pack: r.fields[11].as_int(),
                },
            );
        }
    }

    let mut components: BTreeMap<i64, Vec<ComponentRow>> = BTreeMap::new();
    if let Some(s) = check_schema(&tables, &SCHEMA_COMPONENTS)? {
        for r in db.scan_long_key_table(s.root_id, SCHEMA_COMPONENTS.field_types)? {
            let parent = r.fields[0].as_long();
            components.entry(parent).or_default().push(ComponentRow {
                key: r.key,
                offset: r.fields[1].as_int(),
                dt_id: r.fields[2].as_long(),
                field_name: r.fields[3].as_str().unwrap_or_default().to_string(),
                comp_size: r.fields[5].as_int(),
                ordinal: r.fields[6].as_int(),
            });
        }
    }
    for list in components.values_mut() {
        list.sort_by_key(|c| (c.ordinal, c.offset, c.key));
    }

    let mut enums = BTreeMap::new();
    if let Some(s) = check_schema(&tables, &SCHEMA_ENUMS)? {
        for r in db.scan_long_key_table(s.root_id, SCHEMA_ENUMS.field_types)? {
            let _prev = enums.insert(
                r.key,
                EnumRow {
                    name: r.fields[0].as_str().unwrap_or_default().to_string(),
                    size_bytes: r.fields[3].as_byte(),
                },
            );
        }
    }

    let mut enum_vals: BTreeMap<i64, Vec<EnumValRow>> = BTreeMap::new();
    if let Some(s) = check_schema(&tables, &SCHEMA_ENUM_VALS)? {
        for r in db.scan_long_key_table(s.root_id, SCHEMA_ENUM_VALS.field_types)? {
            let parent = r.fields[2].as_long();
            enum_vals.entry(parent).or_default().push(EnumValRow {
                name: r.fields[0].as_str().unwrap_or_default().to_string(),
                value: r.fields[1].as_long(),
            });
        }
    }
    for list in enum_vals.values_mut() {
        list.sort_by(|a, b| a.value.cmp(&b.value).then_with(|| a.name.cmp(&b.name)));
    }

    let mut funcs = BTreeMap::new();
    if let Some(s) = check_schema(&tables, &SCHEMA_FUNCS)? {
        for r in db.scan_long_key_table(s.root_id, SCHEMA_FUNCS.field_types)? {
            let _prev = funcs.insert(
                r.key,
                FuncRow {
                    name: r.fields[0].as_str().unwrap_or_default().to_string(),
                    ret_id: r.fields[3].as_long(),
                    flags: r.fields[4].as_byte() as u8,
                    cc_id: r.fields[5].as_byte(),
                },
            );
        }
    }

    let mut params: BTreeMap<i64, Vec<ParamRow>> = BTreeMap::new();
    if let Some(s) = check_schema(&tables, &SCHEMA_PARAMS)? {
        for r in db.scan_long_key_table(s.root_id, SCHEMA_PARAMS.field_types)? {
            let parent = r.fields[0].as_long();
            params.entry(parent).or_default().push(ParamRow {
                key: r.key,
                dt_id: r.fields[1].as_long(),
                name: r.fields[2]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string),
                ordinal: r.fields[4].as_int(),
            });
        }
    }
    for list in params.values_mut() {
        list.sort_by_key(|p| (p.ordinal, p.key));
    }

    Ok(ParsedGdtTables {
        item_name: unpacked.item_name,
        dtm,
        calling_convs,
        builtins,
        pointers,
        arrays,
        typedefs,
        composites,
        components,
        enums,
        enum_vals,
        funcs,
        params,
    })
}

fn infer_data_model(dtm: &BTreeMap<String, String>, fallback_ptr: u32) -> DataModel {
    let lang = dtm.get("Language ID").map(String::as_str).unwrap_or("");
    let cc = dtm
        .get("Compiler Spec ID")
        .map(String::as_str)
        .unwrap_or("");
    let is_windows = cc.eq_ignore_ascii_case("windows");
    let default_ptr = if lang.contains(":64:") {
        8
    } else if lang.contains(":32:") {
        4
    } else if lang.contains(":16:") {
        2
    } else {
        fallback_ptr
    };
    let pointer_bytes = dtm
        .get("dataOrg.pointer_size")
        .and_then(|s| parse_u32_opt(s))
        .unwrap_or(default_ptr)
        .clamp(1, 64);
    let default_long = if is_windows || pointer_bytes <= 4 {
        4
    } else {
        8
    };
    let long_bytes = dtm
        .get("dataOrg.long_size")
        .and_then(|s| parse_u32_opt(s))
        .unwrap_or(default_long)
        .clamp(1, 16);
    let default_wchar = if is_windows { 2 } else { 4 };
    let wchar_bytes = dtm
        .get("dataOrg.wchar_size")
        .and_then(|s| parse_u32_opt(s))
        .unwrap_or(default_wchar)
        .clamp(1, 4);
    DataModel {
        pointer_bytes,
        long_bytes,
        wchar_bytes,
    }
}

fn parse_u32_opt(s: &str) -> Option<u32> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut acc = 0u32;
    for b in trimmed.bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(u32::from(b - b'0'))?;
    }
    Some(acc)
}

fn map_builtin_typedef(row: &BuiltinRow, model: DataModel) -> Option<TypeDef> {
    let short = row
        .class_name
        .rsplit('.')
        .next()
        .unwrap_or(row.class_name.as_str());
    match short {
        "VoidDataType" => Some(TypeDef::Void),
        "BooleanDataType" => Some(TypeDef::Bool),
        "CharDataType" | "AsciiDataType" | "SignedByteDataType" | "SignedCharDataType" => {
            Some(TypeDef::Int {
                bits: 8,
                signed: true,
            })
        }
        "ByteDataType" | "UnsignedCharDataType" | "Undefined1DataType" | "DefaultDataType" => {
            Some(TypeDef::Int {
                bits: 8,
                signed: false,
            })
        }
        "ShortDataType" | "SignedWordDataType" => Some(TypeDef::Int {
            bits: 16,
            signed: true,
        }),
        "UnsignedShortDataType" | "WordDataType" | "Undefined2DataType" | "Char16DataType" => {
            Some(TypeDef::Int {
                bits: 16,
                signed: false,
            })
        }
        "IntegerDataType" | "SignedDWordDataType" | "Integer3DataType" => Some(TypeDef::Int {
            bits: if short == "Integer3DataType" { 24 } else { 32 },
            signed: true,
        }),
        "UnsignedIntegerDataType" | "DWordDataType" | "Undefined4DataType" | "Char32DataType" => {
            Some(TypeDef::Int {
                bits: 32,
                signed: false,
            })
        }
        "LongDataType" => Some(TypeDef::Int {
            bits: model.long_bytes * 8,
            signed: true,
        }),
        "UnsignedLongDataType" => Some(TypeDef::Int {
            bits: model.long_bytes * 8,
            signed: false,
        }),
        "LongLongDataType" | "SignedQWordDataType" => Some(TypeDef::Int {
            bits: 64,
            signed: true,
        }),
        "UnsignedLongLongDataType" | "QWordDataType" | "Undefined8DataType" => Some(TypeDef::Int {
            bits: 64,
            signed: false,
        }),
        "WideCharDataType" => Some(TypeDef::Int {
            bits: model.wchar_bytes * 8,
            signed: false,
        }),
        "FloatDataType" => Some(TypeDef::Float { bits: 32 }),
        "DoubleDataType" => Some(TypeDef::Float { bits: 64 }),
        "LongDoubleDataType" => Some(TypeDef::Float { bits: 64 }),
        "TerminatedStringDataType" => Some(TypeDef::Int {
            bits: 8,
            signed: true,
        }),
        _ => {
            if let Some(rest) = short
                .strip_prefix("Undefined")
                .and_then(|s| s.strip_suffix("DataType"))
                && let Some(n) = parse_u32_opt(rest)
                && (1..=64).contains(&n)
            {
                return Some(TypeDef::Int {
                    bits: n * 8,
                    signed: false,
                });
            }
            if row.name == "void" {
                return Some(TypeDef::Void);
            }
            None
        }
    }
}

struct GdtResolver<'a> {
    tables: &'a ParsedGdtTables,
    model: DataModel,
    max_types: usize,
    max_diags: usize,
    resolved: BTreeMap<i64, TypeId>,
    visiting: BTreeSet<i64>,
    names: ExistingNameCache,
    named_types: BTreeMap<String, TypeId>,
    prototypes: BTreeMap<String, ImportedPrototype>,
    stats: ArchiveImportStats,
    void_id: TypeId,
}

impl<'a> GdtResolver<'a> {
    fn resolve(
        &mut self,
        tx: &mut ProgramTx<'_>,
        dt_id: i64,
        depth: usize,
    ) -> Result<TypeId, LoaderError> {
        if let Some(&tid) = self.resolved.get(&dt_id) {
            return Ok(tid);
        }
        if dt_id == 0 || dt_id == -1 {
            return Ok(self.void_id);
        }
        let top = ((dt_id as u64) >> 56) as u8;
        if top == 0x09 {
            // Ghidra synthetic packed bitfield ID: low byte encodes bit width.
            let bits = ((dt_id as u64) & 0xff) as u32;
            let eff_bits = bits.clamp(1, 64);
            let tid = self
                .names
                .intern_tracked(
                    tx,
                    TypeDef::Int {
                        bits: eff_bits,
                        signed: false,
                    },
                    &mut self.stats,
                    self.max_types,
                )?
                .unwrap_or(self.void_id);
            let _prev = self.resolved.insert(dt_id, tid);
            return Ok(tid);
        }
        if depth >= MAX_RESOLVE_DEPTH || !self.visiting.insert(dt_id) {
            self.stats.skipped_items += 1;
            return Ok(self.void_id);
        }

        let outcome = self.resolve_uncached(tx, dt_id, depth);
        let _rem = self.visiting.remove(&dt_id);
        let tid = outcome?;
        let _prev = self.resolved.insert(dt_id, tid);
        Ok(tid)
    }

    fn resolve_uncached(
        &mut self,
        tx: &mut ProgramTx<'_>,
        dt_id: i64,
        depth: usize,
    ) -> Result<TypeId, LoaderError> {
        if let Some(ptr) = self.tables.pointers.get(&dt_id) {
            let pointee = self.resolve(tx, ptr.pointee_id, depth + 1)?;
            let sz = if ptr.length > 0 {
                (ptr.length as u32).clamp(1, 64)
            } else {
                self.model.pointer_bytes
            };
            return Ok(self
                .names
                .intern_tracked(
                    tx,
                    TypeDef::Pointer { pointee, size: sz },
                    &mut self.stats,
                    self.max_types,
                )?
                .unwrap_or(self.void_id));
        }
        if let Some(arr) = self.tables.arrays.get(&dt_id) {
            let elem = self.resolve(tx, arr.elem_id, depth + 1)?;
            let len = if arr.dimension < 0 {
                0
            } else {
                arr.dimension as u64
            };
            return Ok(self
                .names
                .intern_tracked(
                    tx,
                    TypeDef::Array { elem, len },
                    &mut self.stats,
                    self.max_types,
                )?
                .unwrap_or(self.void_id));
        }
        if let Some(td) = self.tables.typedefs.get(&dt_id) {
            let target = self.resolve(tx, td.target_id, depth + 1)?;
            if td.name.is_empty() {
                return Ok(target);
            }
            if let Some(existing) = self.names.concrete.get(&td.name).copied() {
                self.stats.types_reused += 1;
                let _prev = self.named_types.entry(td.name.clone()).or_insert(existing);
                return Ok(existing);
            }
            let Some(tid) = self.names.intern_tracked(
                tx,
                TypeDef::Typedef {
                    name: td.name.clone(),
                    target,
                },
                &mut self.stats,
                self.max_types,
            )?
            else {
                return Ok(target);
            };
            self.stats.typedefs_defined += 1;
            let _prev = self.named_types.entry(td.name.clone()).or_insert(tid);
            return Ok(tid);
        }
        if let Some(fdef) = self.tables.funcs.get(&dt_id) {
            return self.resolve_func(tx, dt_id, fdef, depth);
        }
        self.stats.skipped_items += 1;
        Ok(self.void_id)
    }

    fn resolve_func(
        &mut self,
        tx: &mut ProgramTx<'_>,
        dt_id: i64,
        fdef: &FuncRow,
        depth: usize,
    ) -> Result<TypeId, LoaderError> {
        let ret = self.resolve(tx, fdef.ret_id, depth + 1)?;
        let mut param_defs = Vec::new();
        if let Some(plist) = self.tables.params.get(&dt_id) {
            param_defs.reserve(plist.len());
            for p in plist {
                let pty = self.resolve(tx, p.dt_id, depth + 1)?;
                param_defs.push(ParamDef {
                    name: p.name.clone(),
                    ty: pty,
                });
            }
        }
        let variadic = (fdef.flags & 0x01) != 0;
        let noreturn = (fdef.flags & 0x02) != 0;
        let calling_conv = self.tables.calling_convs.get(&fdef.cc_id).cloned();
        let Some(tid) = self.names.intern_tracked(
            tx,
            TypeDef::FuncProto {
                ret,
                params: param_defs,
                variadic,
                calling_conv: calling_conv.clone(),
            },
            &mut self.stats,
            self.max_types,
        )?
        else {
            return Ok(self.void_id);
        };
        if !fdef.name.is_empty() && !self.prototypes.contains_key(&fdef.name) {
            self.stats.prototypes_parsed += 1;
            let _prev = self.prototypes.insert(
                fdef.name.clone(),
                ImportedPrototype {
                    name: fdef.name.clone(),
                    type_id: tid,
                    variadic,
                    calling_conv,
                    noreturn,
                },
            );
        }
        Ok(tid)
    }
}

pub(crate) fn parse_and_import_gdt(
    tx: &mut ProgramTx<'_>,
    bytes: &[u8],
    options: &TypeArchiveOptions,
) -> Result<TypeArchiveIndex, LoaderError> {
    let tables = extract_tables(bytes, options.max_uncompressed_bytes)?;
    let fallback_ptr = default_ptr_for_tx(tx);
    let model = options
        .data_model
        .unwrap_or_else(|| infer_data_model(&tables.dtm, fallback_ptr));
    let mut stats = ArchiveImportStats::new(TypeArchiveFormat::GhidraGdt, model);
    if !tables.item_name.is_empty() {
        stats.archive_name = Some(tables.item_name.clone());
    }
    stats.language_id = tables.dtm.get("Language ID").cloned();
    stats.compiler_spec_id = tables.dtm.get("Compiler Spec ID").cloned();

    let mut names = ExistingNameCache::from_tx(tx);
    let void_id = names
        .intern_tracked(tx, TypeDef::Void, &mut stats, options.max_types)?
        .ok_or_else(|| gdt_err("max_types budget too small to intern void"))?;

    let mut res = GdtResolver {
        tables: &tables,
        model,
        max_types: options.max_types,
        max_diags: options.max_diagnostics,
        resolved: BTreeMap::new(),
        visiting: BTreeSet::new(),
        names,
        named_types: BTreeMap::new(),
        prototypes: BTreeMap::new(),
        stats,
        void_id,
    };

    // Phase 1: Built-in primitives.
    for (&dt_id, brow) in &tables.builtins {
        if let Some(def) = map_builtin_typedef(brow, model) {
            let tid = if brow.class_name.ends_with(".TerminatedStringDataType") {
                let ch = res
                    .names
                    .intern_tracked(tx, def, &mut res.stats, res.max_types)?
                    .unwrap_or(void_id);
                res.names
                    .intern_tracked(
                        tx,
                        TypeDef::Pointer {
                            pointee: ch,
                            size: model.pointer_bytes,
                        },
                        &mut res.stats,
                        res.max_types,
                    )?
                    .unwrap_or(void_id)
            } else {
                res.names
                    .intern_tracked(tx, def, &mut res.stats, res.max_types)?
                    .unwrap_or(void_id)
            };
            let _prev = res.resolved.insert(dt_id, tid);
        } else {
            res.stats.skipped_items += 1;
            res.stats.push_warn(
                res.max_diags,
                format!(
                    "unsupported GDT builtin `{}` ({})",
                    brow.name, brow.class_name
                ),
            );
            let _prev = res.resolved.insert(dt_id, void_id);
        }
    }

    // Phase 2: Enumerations.
    for (&dt_id, erow) in &tables.enums {
        if !erow.name.is_empty()
            && let Some(&existing) = res.names.concrete.get(&erow.name)
        {
            res.stats.types_reused += 1;
            let _prev = res.resolved.insert(dt_id, existing);
            let _n = res.named_types.entry(erow.name.clone()).or_insert(existing);
            continue;
        }
        let variants: Vec<(String, i128)> = tables
            .enum_vals
            .get(&dt_id)
            .map(|list| {
                list.iter()
                    .map(|v| (v.name.clone(), i128::from(v.value)))
                    .collect()
            })
            .unwrap_or_default();
        let signed = variants.iter().any(|(_, v)| *v < 0);
        let size_bytes = if erow.size_bytes <= 0 {
            4u32
        } else {
            u32::from(erow.size_bytes as u8)
        };
        let repr_bits = (size_bytes.saturating_mul(8)).clamp(8, 128);
        let def = TypeDef::Enum {
            name: erow.name.clone(),
            repr_bits,
            signed,
            variants,
        };
        let before_enum = res.stats.types_interned;
        if let Some(tid) = res
            .names
            .intern_tracked(tx, def, &mut res.stats, res.max_types)?
        {
            if res.stats.types_interned > before_enum {
                res.stats.enums_defined += 1;
            }
            let _prev = res.resolved.insert(dt_id, tid);
            if !erow.name.is_empty() {
                let _n = res.named_types.entry(erow.name.clone()).or_insert(tid);
            }
        }
    }

    // Phase 3: Forward-declare all composites so pointer cycles resolve safely.
    // Deduplicate pending slots by `TypeId`, preferring the definition with the most components
    // (then largest byte length) so an empty forward declaration cannot shadow a full body.
    let mut pending_by_slot: BTreeMap<TypeId, i64> = BTreeMap::new();
    for (&dt_id, crow) in &tables.composites {
        if let Some(slot) = res.names.declare_aggregate_slot(
            tx,
            &crow.name,
            crow.is_union,
            &mut res.stats,
            res.max_types,
        ) {
            let _prev = res.resolved.insert(dt_id, slot.id);
            if !crow.name.is_empty() {
                let _n = res.named_types.entry(crow.name.clone()).or_insert(slot.id);
            }
            if !slot.already_concrete {
                let new_comps = tables.components.get(&dt_id).map_or(0, Vec::len);
                let replace = match pending_by_slot.get(&slot.id) {
                    None => true,
                    Some(&prev_id) => {
                        let prev_comps = tables.components.get(&prev_id).map_or(0, Vec::len);
                        let prev_len = tables.composites.get(&prev_id).map_or(0, |c| c.length);
                        (new_comps, crow.length) > (prev_comps, prev_len)
                    }
                };
                if replace {
                    let _p = pending_by_slot.insert(slot.id, dt_id);
                }
            }
        }
    }
    let pending_composites: Vec<i64> = pending_by_slot.into_values().collect();

    // Phase 4: Resolve pointers, arrays, and typedefs in ascending key order.
    let td_keys: Vec<i64> = tables.typedefs.keys().copied().collect();
    for dt_id in td_keys {
        let _tid = res.resolve(tx, dt_id, 0)?;
    }

    // Phase 5: Finalize pending composites.
    for dt_id in pending_composites {
        let Some(crow) = tables.composites.get(&dt_id) else {
            continue;
        };
        let Some(&slot_id) = res.resolved.get(&dt_id) else {
            continue;
        };
        let mut fields = Vec::new();
        let mut max_end = 0u64;
        let mut max_align = 1u32;
        if let Some(comps) = tables.components.get(&dt_id) {
            fields.reserve(comps.len());
            for comp in comps {
                let fty = res.resolve(tx, comp.dt_id, 0)?;
                let offset = if comp.offset < 0 {
                    0u64
                } else {
                    comp.offset as u64
                };
                let csize = if comp.comp_size > 0 {
                    comp.comp_size as u64
                } else {
                    match tx.snapshot().types.size_of(fty) {
                        Ok(Some(s)) => s,
                        Ok(None) => 0,
                        Err(_err) => 0,
                    }
                };
                let falign = match tx.snapshot().types.align_of(fty) {
                    Ok(Some(a)) => a,
                    Ok(None) => 1,
                    Err(_err) => 1,
                };
                max_end = max_end.max(offset.saturating_add(csize));
                max_align = max_align.max(falign);
                fields.push(FieldDef {
                    name: comp.field_name.clone(),
                    offset,
                    ty: fty,
                });
            }
        }
        let is_packed = crow.pack == 1;
        let fallback_align = if is_packed { 1 } else { max_align };
        let eff_align = sanitize_align(crow.alignment, fallback_align);
        let eff_size = if crow.length > 0 {
            crow.length as u64
        } else {
            align_up_u64(max_end, u64::from(eff_align))
        };
        let outcome = if crow.is_union {
            tx.define_union(slot_id, fields, eff_size, eff_align)
        } else {
            tx.define_struct(slot_id, fields, eff_size, eff_align, is_packed)
        };
        match outcome {
            Ok(()) => {
                res.names.mark_concrete(tx, &crow.name, slot_id);
                if crow.is_union {
                    res.stats.unions_defined += 1;
                } else {
                    res.stats.structs_defined += 1;
                }
            }
            Err(err) => {
                res.stats.skipped_items += 1;
                res.stats.push_warn(
                    res.max_diags,
                    format!("skipped composite `{}`: {err}", crow.name),
                );
            }
        }
    }

    // Phase 6: Resolve all function definitions (prototypes).
    let fn_keys: Vec<i64> = tables.funcs.keys().copied().collect();
    for dt_id in fn_keys {
        let _tid = res.resolve(tx, dt_id, 0)?;
    }

    Ok(TypeArchiveIndex {
        stats: res.stats,
        named_types: res.named_types,
        prototypes: res.prototypes,
    })
}
