//! Compact type specification parsing, transactional interning, and `void *` inspection.

use gndli_core::{FieldDef, ProgramTx, TypeDef, TypeId, TypeStore};
use serde::{Deserialize, Serialize};

use crate::error::AgentError;

/// Maximum nesting depth when resolving/parsing or formatting [`TypeSpec`]s.
const MAX_TYPE_DEPTH: usize = 32;

/// Single field in a structured `struct` or `union` [`TypeSpec`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldSpec {
    /// Field name.
    pub name: String,
    /// Byte offset from the start of the enclosing aggregate.
    pub offset: u64,
    /// Field type specification.
    #[serde(rename = "type")]
    pub ty: TypeSpec,
}

/// Compact parameter specification for `set_prototype`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamSpec {
    /// Optional parameter name.
    #[serde(default)]
    pub name: Option<String>,
    /// Parameter type specification.
    #[serde(rename = "type")]
    pub ty: TypeSpec,
}

/// Declarative type specification accepted as either a concise C-like string
/// (e.g. `"int"`, `"uint32_t"`, `"void *"`, `"struct Node *"`) or a structured JSON object.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TypeSpec {
    /// Concise C-style scalar, pointer, or array text.
    Text(String),
    /// Structured JSON type descriptor.
    Object(StructuredTypeSpec),
}

/// Structured JSON variant of [`TypeSpec`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StructuredTypeSpec {
    /// `void` type.
    Void,
    /// `bool` type.
    Bool,
    /// Integer scalar with explicit bit width and signedness.
    Int {
        /// Bit width (e.g. 8, 16, 32, 64).
        bits: u32,
        /// `true` for signed, `false` for unsigned.
        #[serde(default)]
        signed: bool,
    },
    /// Floating-point scalar (32, 64, ...).
    Float {
        /// Bit width.
        bits: u32,
    },
    /// Pointer to `pointee`.
    Ptr {
        /// Pointee type.
        pointee: Box<TypeSpec>,
        /// Optional pointer width in bytes (defaults to architecture pointer width).
        #[serde(default)]
        size: Option<u32>,
    },
    /// Fixed-length array.
    Array {
        /// Element type.
        elem: Box<TypeSpec>,
        /// Element count.
        len: u64,
    },
    /// Struct aggregate (supports self-references via `"struct <name> *"`).
    Struct {
        /// Struct tag name.
        name: String,
        /// Ordered field definitions.
        #[serde(default)]
        fields: Vec<FieldSpec>,
        /// Total struct byte size (optional; defaults to auto-computed layout size).
        #[serde(default)]
        size: Option<u64>,
        /// Required alignment in bytes (optional; defaults to auto-computed or `1`).
        #[serde(default)]
        align: Option<u32>,
        /// Packed attribute.
        #[serde(default, alias = "is_packed")]
        packed: bool,
    },
    /// Union aggregate.
    Union {
        /// Union tag name.
        name: String,
        /// Member field definitions.
        #[serde(default)]
        fields: Vec<FieldSpec>,
        /// Total union byte size.
        #[serde(default)]
        size: Option<u64>,
        /// Required alignment in bytes.
        #[serde(default)]
        align: Option<u32>,
    },
    /// Named typedef alias.
    Typedef {
        /// Alias name.
        name: String,
        /// Target type.
        target: Box<TypeSpec>,
    },
    /// Enumeration type.
    Enum {
        /// Enum tag name.
        name: String,
        /// Backing integer bit width (default 32).
        #[serde(default = "default_enum_bits")]
        bits: u32,
        /// Whether backing integer is signed (default `true`).
        #[serde(default = "default_true")]
        signed: bool,
        /// Ordered `(name, value)` enumerators.
        #[serde(default)]
        variants: Vec<(String, i128)>,
    },
    /// Incomplete forward-declared opaque tag.
    Opaque {
        /// Tag name.
        name: String,
    },
    /// Reference to an existing named type in the `TypeStore`.
    Named {
        /// Existing struct/union/enum/typedef/opaque name.
        name: String,
    },
    /// Direct reference to an existing [`TypeId`].
    TypeId {
        /// Numeric `TypeId` raw value.
        id: u64,
    },
}

const fn default_enum_bits() -> u32 {
    32
}

const fn default_true() -> bool {
    true
}

/// Intern `spec` into `tx`, returning its canonical [`TypeId`].
pub fn intern_type_spec(
    tx: &mut ProgramTx<'_>,
    spec: &TypeSpec,
    ptr_bytes: u32,
) -> Result<TypeId, AgentError> {
    intern_inner(tx, spec, ptr_bytes.max(1), 0)
}

fn intern_inner(
    tx: &mut ProgramTx<'_>,
    spec: &TypeSpec,
    ptr_bytes: u32,
    depth: usize,
) -> Result<TypeId, AgentError> {
    if depth > MAX_TYPE_DEPTH {
        return Err(AgentError::InvalidTypeSpec(
            "type nesting depth exceeds maximum".to_string(),
        ));
    }
    match spec {
        TypeSpec::Text(raw) => intern_text_type(tx, raw, ptr_bytes, depth),
        TypeSpec::Object(obj) => match obj {
            StructuredTypeSpec::Void => Ok(tx.intern_type(TypeDef::Void)?),
            StructuredTypeSpec::Bool => Ok(tx.intern_type(TypeDef::Bool)?),
            StructuredTypeSpec::Int { bits, signed } => Ok(tx.intern_type(TypeDef::Int {
                bits: *bits,
                signed: *signed,
            })?),
            StructuredTypeSpec::Float { bits } => {
                Ok(tx.intern_type(TypeDef::Float { bits: *bits })?)
            }
            StructuredTypeSpec::Ptr { pointee, size } => {
                let p_id = intern_inner(tx, pointee, ptr_bytes, depth + 1)?;
                let sz = size.unwrap_or(ptr_bytes);
                Ok(tx.intern_type(TypeDef::Pointer {
                    pointee: p_id,
                    size: sz,
                })?)
            }
            StructuredTypeSpec::Array { elem, len } => {
                let e_id = intern_inner(tx, elem, ptr_bytes, depth + 1)?;
                Ok(tx.intern_type(TypeDef::Array {
                    elem: e_id,
                    len: *len,
                })?)
            }
            StructuredTypeSpec::Struct {
                name,
                fields,
                size,
                align,
                packed,
            } => {
                let sid = tx.declare_struct(name.clone());
                let mut fdefs = Vec::with_capacity(fields.len());
                let mut max_end = 0u64;
                let mut max_align = 1u32;
                for f in fields {
                    let fty = intern_inner(tx, &f.ty, ptr_bytes, depth + 1)?;
                    let fsz = tx.snapshot().types.size_of(fty)?.unwrap_or(0);
                    let fal = tx.snapshot().types.align_of(fty)?.unwrap_or(1);
                    max_end = max_end.max(f.offset.saturating_add(fsz));
                    max_align = max_align.max(fal);
                    fdefs.push(FieldDef {
                        name: f.name.clone(),
                        offset: f.offset,
                        ty: fty,
                    });
                }
                let eff_align = align.unwrap_or(if *packed { 1 } else { max_align }).max(1);
                let eff_size = size.unwrap_or_else(|| align_up_u64(max_end, u64::from(eff_align)));
                tx.define_struct(sid, fdefs, eff_size, eff_align, *packed)?;
                Ok(sid)
            }
            StructuredTypeSpec::Union {
                name,
                fields,
                size,
                align,
            } => {
                let uid = tx.declare_union(name.clone());
                let mut fdefs = Vec::with_capacity(fields.len());
                let mut max_sz = 0u64;
                let mut max_align = 1u32;
                for f in fields {
                    let fty = intern_inner(tx, &f.ty, ptr_bytes, depth + 1)?;
                    let fsz = tx.snapshot().types.size_of(fty)?.unwrap_or(0);
                    let fal = tx.snapshot().types.align_of(fty)?.unwrap_or(1);
                    max_sz = max_sz.max(fsz);
                    max_align = max_align.max(fal);
                    fdefs.push(FieldDef {
                        name: f.name.clone(),
                        offset: f.offset,
                        ty: fty,
                    });
                }
                let eff_align = align.unwrap_or(max_align).max(1);
                let eff_size = size.unwrap_or_else(|| align_up_u64(max_sz, u64::from(eff_align)));
                tx.define_union(uid, fdefs, eff_size, eff_align)?;
                Ok(uid)
            }
            StructuredTypeSpec::Typedef { name, target } => {
                if name.trim().is_empty() {
                    return Err(AgentError::InvalidTypeSpec(
                        "typedef name must not be empty".to_string(),
                    ));
                }
                let tid = intern_inner(tx, target, ptr_bytes, depth + 1)?;
                Ok(tx.intern_type(TypeDef::Typedef {
                    name: name.clone(),
                    target: tid,
                })?)
            }
            StructuredTypeSpec::Enum {
                name,
                bits,
                signed,
                variants,
            } => Ok(tx.intern_type(TypeDef::Enum {
                name: name.clone(),
                repr_bits: *bits,
                signed: *signed,
                variants: variants.clone(),
            })?),
            StructuredTypeSpec::Opaque { name } => Ok(tx.declare_struct(name.clone())),
            StructuredTypeSpec::Named { name } => lookup_named_type(&tx.snapshot().types, name)
                .ok_or_else(|| AgentError::InvalidTypeSpec(format!("unknown type `{name}`"))),
            StructuredTypeSpec::TypeId { id } => {
                let tid = TypeId(*id);
                if tx.snapshot().types.contains(tid) {
                    Ok(tid)
                } else {
                    Err(AgentError::InvalidTypeSpec(format!("unknown TypeId({id})")))
                }
            }
        },
    }
}

fn align_up_u64(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val.saturating_add(align - rem)
    }
}

fn intern_text_type(
    tx: &mut ProgramTx<'_>,
    raw: &str,
    ptr_bytes: u32,
    depth: usize,
) -> Result<TypeId, AgentError> {
    if depth > MAX_TYPE_DEPTH {
        return Err(AgentError::InvalidTypeSpec(
            "type nesting depth exceeds maximum".to_string(),
        ));
    }
    let mut s = raw.trim();
    // Strip leading C qualifiers (`const`, `volatile`, `restrict`).
    while let Some(rest) = strip_kw(s, "const")
        .or_else(|| strip_kw(s, "volatile"))
        .or_else(|| strip_kw(s, "restrict"))
    {
        s = rest.trim();
    }
    // Strip trailing `const`/`volatile`/`restrict`.
    while let Some(rest) = strip_suffix_kw(s, "const")
        .or_else(|| strip_suffix_kw(s, "volatile"))
        .or_else(|| strip_suffix_kw(s, "restrict"))
    {
        s = rest.trim();
    }
    if s.is_empty() {
        return Err(AgentError::InvalidTypeSpec("empty type string".to_string()));
    }
    if let Some(base) = s.strip_suffix('*') {
        let pointee = intern_text_type(tx, base, ptr_bytes, depth + 1)?;
        return Ok(tx.intern_type(TypeDef::Pointer {
            pointee,
            size: ptr_bytes,
        })?);
    }
    if let Some(open) = s.rfind('[')
        && s.ends_with(']')
    {
        let elem_str = s[..open].trim();
        let len_str = s[open + 1..s.len() - 1].trim();
        let len = len_str.parse::<u64>().map_err(|_err| {
            AgentError::InvalidTypeSpec(format!("invalid array length `{len_str}` in `{raw}`"))
        })?;
        let elem = intern_text_type(tx, elem_str, ptr_bytes, depth + 1)?;
        return Ok(tx.intern_type(TypeDef::Array { elem, len })?);
    }

    let ptr_bits = ptr_bytes.saturating_mul(8);
    let normalized = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let builtin = match normalized.as_str() {
        "void" => Some(TypeDef::Void),
        "bool" | "_Bool" => Some(TypeDef::Bool),
        "char" | "int8_t" | "i8" | "signed char" | "s8" => Some(TypeDef::Int {
            bits: 8,
            signed: true,
        }),
        "unsigned char" | "uint8_t" | "u8" | "byte" => Some(TypeDef::Int {
            bits: 8,
            signed: false,
        }),
        "short" | "short int" | "signed short" | "int16_t" | "i16" | "s16" => Some(TypeDef::Int {
            bits: 16,
            signed: true,
        }),
        "unsigned short" | "unsigned short int" | "uint16_t" | "u16" => Some(TypeDef::Int {
            bits: 16,
            signed: false,
        }),
        "int" | "signed" | "signed int" | "int32_t" | "i32" | "s32" => Some(TypeDef::Int {
            bits: 32,
            signed: true,
        }),
        "unsigned" | "unsigned int" | "uint32_t" | "u32" => Some(TypeDef::Int {
            bits: 32,
            signed: false,
        }),
        "long" | "long int" | "signed long" | "ssize_t" | "intptr_t" | "ptrdiff_t" | "isize" => {
            Some(TypeDef::Int {
                bits: ptr_bits,
                signed: true,
            })
        }
        "unsigned long" | "unsigned long int" | "size_t" | "uintptr_t" | "usize" => {
            Some(TypeDef::Int {
                bits: ptr_bits,
                signed: false,
            })
        }
        "long long" | "long long int" | "signed long long" | "int64_t" | "i64" | "s64" => {
            Some(TypeDef::Int {
                bits: 64,
                signed: true,
            })
        }
        "unsigned long long" | "unsigned long long int" | "uint64_t" | "u64" => {
            Some(TypeDef::Int {
                bits: 64,
                signed: false,
            })
        }
        "int128_t" | "__int128" | "i128" => Some(TypeDef::Int {
            bits: 128,
            signed: true,
        }),
        "uint128_t" | "unsigned __int128" | "u128" => Some(TypeDef::Int {
            bits: 128,
            signed: false,
        }),
        "float" | "f32" => Some(TypeDef::Float { bits: 32 }),
        "double" | "f64" => Some(TypeDef::Float { bits: 64 }),
        _ => None,
    };
    if let Some(def) = builtin {
        return Ok(tx.intern_type(def)?);
    }

    let lookup_name = normalized
        .strip_prefix("struct ")
        .or_else(|| normalized.strip_prefix("union "))
        .or_else(|| normalized.strip_prefix("enum "))
        .unwrap_or(&normalized);
    if let Some(existing) = lookup_named_type(&tx.snapshot().types, lookup_name) {
        return Ok(existing);
    }
    Err(AgentError::InvalidTypeSpec(format!(
        "unrecognized type `{raw}`"
    )))
}

fn strip_kw<'a>(s: &'a str, kw: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(kw)?;
    if rest.starts_with(|c: char| c.is_ascii_whitespace() || c == '*') {
        Some(rest)
    } else {
        None
    }
}

fn strip_suffix_kw<'a>(s: &'a str, kw: &str) -> Option<&'a str> {
    let rest = s.strip_suffix(kw)?;
    if rest.ends_with(|c: char| c.is_ascii_whitespace() || c == '*') {
        Some(rest)
    } else {
        None
    }
}

/// Look up an existing named type in `store` (preferring concrete definitions over `Opaque`).
#[must_use]
pub fn lookup_named_type(store: &TypeStore, name: &str) -> Option<TypeId> {
    let mut opaque_hit = None;
    for (id, def) in store.iter() {
        match def {
            TypeDef::Struct { name: n, .. }
            | TypeDef::Union { name: n, .. }
            | TypeDef::Enum { name: n, .. }
            | TypeDef::Typedef { name: n, .. }
                if n == name =>
            {
                return Some(id);
            }
            TypeDef::Opaque { name: n } if n == name && opaque_hit.is_none() => {
                opaque_hit = Some(id);
            }
            _ => {}
        }
    }
    opaque_hit
}

/// Return `true` if `id` resolves (through any typedef chain) to a `void *` pointer.
#[must_use]
pub fn is_void_pointer(types: &TypeStore, id: TypeId) -> bool {
    let resolved = match types.resolve_typedefs(id) {
        Ok(r) => r,
        Err(_err) => id,
    };
    if let Some(TypeDef::Pointer { pointee, .. }) = types.get(resolved) {
        let pr = match types.resolve_typedefs(*pointee) {
            Ok(r) => r,
            Err(_err) => *pointee,
        };
        matches!(types.get(pr), Some(TypeDef::Void))
    } else {
        false
    }
}

/// Format a concise C-like label for a [`TypeId`] (bounded recursion depth).
#[must_use]
pub fn format_type_brief(types: &TypeStore, id: TypeId, depth: usize) -> String {
    if depth > 8 {
        return format!("type#{}", id.0);
    }
    match types.get(id) {
        None => format!("type#{}", id.0),
        Some(TypeDef::Void) => "void".to_string(),
        Some(TypeDef::Bool) => "bool".to_string(),
        Some(TypeDef::Int { bits, signed: true }) => format!("int{bits}_t"),
        Some(TypeDef::Int {
            bits,
            signed: false,
        }) => format!("uint{bits}_t"),
        Some(TypeDef::Float { bits: 32 }) => "float".to_string(),
        Some(TypeDef::Float { bits: 64 }) => "double".to_string(),
        Some(TypeDef::Float { bits }) => format!("float{bits}"),
        Some(TypeDef::Pointer { pointee, .. }) => {
            format!("{} *", format_type_brief(types, *pointee, depth + 1))
        }
        Some(TypeDef::Array { elem, len }) => {
            format!("{}[{len}]", format_type_brief(types, *elem, depth + 1))
        }
        Some(TypeDef::Struct { name, .. }) => {
            if name.is_empty() {
                format!("struct anon_{}", id.0)
            } else {
                format!("struct {name}")
            }
        }
        Some(TypeDef::Union { name, .. }) => format!("union {name}"),
        Some(TypeDef::Enum { name, .. }) => format!("enum {name}"),
        Some(TypeDef::Typedef { name, .. }) | Some(TypeDef::Opaque { name }) => name.clone(),
        Some(TypeDef::FuncProto {
            ret,
            params,
            variadic,
            ..
        }) => {
            let ret_s = format_type_brief(types, *ret, depth + 1);
            let mut ps: Vec<String> = params
                .iter()
                .map(|p| {
                    let ts = format_type_brief(types, p.ty, depth + 1);
                    match &p.name {
                        Some(n) if !n.is_empty() => format!("{ts} {n}"),
                        _ => ts,
                    }
                })
                .collect();
            if *variadic {
                ps.push("...".to_string());
            }
            if ps.is_empty() {
                format!("{ret_s} (*)(void)")
            } else {
                format!("{ret_s} (*)({})", ps.join(", "))
            }
        }
    }
}
