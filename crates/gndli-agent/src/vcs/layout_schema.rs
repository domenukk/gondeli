//! Serializable TOML shard record schemas and bidirectional `TypeDef` <-> `ShardTypeDef`
//! conversion helpers for [`crate::vcs::layout`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_core::{
    AddressSpaceKind, ArchId, Confidence, Endianness, ParamDef, Provenance, ProvenanceKind,
    SymbolKind, TypeDef, TypeId, TypeStore,
};
use serde::{Deserialize, Serialize};

use crate::error::AgentError;
use crate::vcs::type_uid::{
    assign_all_uids, assign_single_uid, compute_content_uid, id_fallback_uid,
};
use crate::vcs::vcs_err;

/// In-memory snapshot of tracked project files (`rel_slash_path -> UTF-8 TOML bytes`).
pub type ShardTree = BTreeMap<String, Vec<u8>>;

/// Per-target metadata stored at `targets/<target_id>/manifest.toml`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetManifest {
    /// Validated target identifier.
    pub target_id: String,
    /// Schema format version (`1`).
    pub schema_version: u32,
    /// Target architecture (`"x86_64"`, `"aarch64"`, etc., via serde).
    pub arch: ArchId,
    /// Default byte ordering.
    pub endian: Endianness,
    /// Last exported `ProgramDb` revision sequence number.
    pub revision_seq: u64,
    /// Hex-encoded BLAKE3 digest of the exported `ProgramSnapshot`.
    pub revision_digest: String,
    /// Optional hex-encoded BLAKE3 digest of the raw binary stored in `blobs/`.
    #[serde(default)]
    pub blob_digest: Option<String>,
    /// Optional raw binary length in bytes.
    #[serde(default)]
    pub blob_len: Option<u64>,
    /// Optional Unix timestamp (ms) of the last export.
    #[serde(default)]
    pub updated_ms: u64,
}

impl TargetManifest {
    /// Return `true` when every field except `updated_ms` matches `other`.
    pub(crate) fn same_content(&self, other: &Self) -> bool {
        self.target_id == other.target_id
            && self.schema_version == other.schema_version
            && self.arch == other.arch
            && self.endian == other.endian
            && self.revision_seq == other.revision_seq
            && self.revision_digest == other.revision_digest
            && self.blob_digest == other.blob_digest
            && self.blob_len == other.blob_len
    }
}

/// Stable bidirectional mapping between local [`TypeId`]s and globally unique deterministic
/// RFC 9562 UUIDv8 strings (retaining any legacy UUIDv7 entries already recorded on disk),
/// persisted at `targets/<target_id>/type_uids.toml`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypeUidMap {
    /// Sorted map from decimal `TypeId.0` string to lowercase hyphenated UUID string.
    #[serde(default)]
    pub id_to_uid: BTreeMap<String, String>,
}

impl TypeUidMap {
    /// Return the existing UUID for `id`, or record a deterministic RFC 9562 UUIDv8 derived from
    /// `id` when no [`TypeStore`] is supplied.
    ///
    /// Prefer [`Self::get_or_assign_for_type`] or [`Self::assign_all_for_store`] whenever the
    /// enclosing [`TypeStore`] is available so structurally identical types imported independently
    /// by different analysts receive the exact same UUID regardless of local `TypeId` numbering.
    pub fn get_or_assign(&mut self, id: TypeId) -> String {
        let key = id.0.to_string();
        if let Some(existing) = self.id_to_uid.get(&key) {
            return existing.clone();
        }
        let uid = id_fallback_uid(id);
        let _prev = self.id_to_uid.insert(key, uid.clone());
        uid
    }

    /// Return the existing UUID for `id`, or derive and record a deterministic RFC 9562 UUIDv8
    /// from `id`'s canonical structural representation in `types` (cycle-safe, independent of
    /// numeric `TypeId`s, and disambiguated against any existing collision in this map).
    pub fn get_or_assign_for_type(&mut self, id: TypeId, types: &TypeStore) -> String {
        assign_single_uid(&mut self.id_to_uid, id, types)
    }

    /// Prune mappings for [`TypeId`]s absent from `types` and assign deterministic RFC 9562
    /// UUIDv8s for every unmapped type in `types` in a single shared acyclic pass.
    pub fn assign_all_for_store(&mut self, types: &TypeStore) {
        assign_all_uids(&mut self.id_to_uid, types);
    }

    /// Compute the deterministic RFC 9562 UUIDv8 for `id` inside `types` without mutating any map.
    #[must_use]
    pub fn content_uid_for_type(id: TypeId, types: &TypeStore) -> String {
        compute_content_uid(id, types)
    }

    /// Look up the UUID string for `id`.
    #[must_use]
    pub fn get(&self, id: TypeId) -> Option<&str> {
        self.id_to_uid.get(&id.0.to_string()).map(String::as_str)
    }

    /// Return the reverse map `uid -> TypeId`.
    #[must_use]
    pub fn reverse(&self) -> BTreeMap<String, TypeId> {
        let mut out = BTreeMap::new();
        for (k, uid) in &self.id_to_uid {
            if let Ok(raw) = k.parse::<u64>() {
                let _p = out.insert(uid.clone(), TypeId(raw));
            }
        }
        out
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ShardProvenance {
    pub(crate) kind: ProvenanceKind,
    pub(crate) confidence_bps: u16,
    pub(crate) revision: u64,
    pub(crate) source_note: String,
    #[serde(default)]
    pub(crate) timestamp_ms: u64,
}

impl ShardProvenance {
    pub(crate) fn from_core(p: &Provenance, timestamp_ms: u64) -> Self {
        Self {
            kind: p.kind,
            confidence_bps: p.confidence.bps(),
            revision: p.revision,
            source_note: p.source_note.clone(),
            timestamp_ms,
        }
    }

    pub(crate) fn to_core(&self) -> Result<Provenance, AgentError> {
        Ok(Provenance::new(
            self.kind,
            Confidence::new(self.confidence_bps)?,
            self.revision,
            self.source_note.clone(),
        )?)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ShardFunction {
    pub(crate) id: u64,
    pub(crate) space: u16,
    pub(crate) entry: String,
    pub(crate) name: String,
    #[serde(default)]
    pub(crate) size: Option<u64>,
    #[serde(default)]
    pub(crate) signature_uid: Option<String>,
    #[serde(default)]
    pub(crate) is_noreturn: bool,
    #[serde(default)]
    pub(crate) is_thunk: bool,
    #[serde(default)]
    pub(crate) calling_conv: Option<String>,
    pub(crate) provenance: ShardProvenance,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ShardSymbol {
    pub(crate) id: u64,
    pub(crate) space: u16,
    pub(crate) addr: String,
    pub(crate) name: String,
    pub(crate) size: u64,
    pub(crate) kind: SymbolKind,
    #[serde(default)]
    pub(crate) type_uid: Option<String>,
    pub(crate) provenance: ShardProvenance,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ShardAnnotation {
    pub(crate) space: u16,
    pub(crate) addr: String,
    pub(crate) key: String,
    pub(crate) text: String,
    pub(crate) provenance: ShardProvenance,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ShardSegment {
    pub(crate) name: String,
    pub(crate) space: u16,
    pub(crate) start: String,
    pub(crate) end: String,
    pub(crate) perms: u8,
    #[serde(default)]
    pub(crate) file_offset: Option<u64>,
    pub(crate) zero_fill: bool,
    #[serde(default)]
    pub(crate) bytes_hex: Option<String>,
    /// Optional CAS BLAKE3 digest for segments `> 256 KiB` not backed by `manifest.blob_digest`.
    #[serde(default)]
    pub(crate) bytes_digest: Option<String>,
    #[serde(default)]
    pub(crate) bytes_len: u64,
    pub(crate) provenance: ShardProvenance,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ShardField {
    pub(crate) name: String,
    pub(crate) offset: u64,
    pub(crate) type_uid: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ShardParam {
    #[serde(default)]
    pub(crate) name: Option<String>,
    pub(crate) type_uid: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum ShardTypeDef {
    Void,
    Bool,
    Int {
        bits: u32,
        signed: bool,
    },
    Float {
        bits: u32,
    },
    Pointer {
        pointee_uid: String,
        size: u32,
    },
    Array {
        elem_uid: String,
        len: u64,
    },
    Struct {
        name: String,
        fields: Vec<ShardField>,
        size: u64,
        align: u32,
        is_packed: bool,
    },
    Union {
        name: String,
        fields: Vec<ShardField>,
        size: u64,
        align: u32,
    },
    Enum {
        name: String,
        repr_bits: u32,
        signed: bool,
        variants: Vec<(String, String)>,
    },
    FuncProto {
        ret_uid: String,
        params: Vec<ShardParam>,
        variadic: bool,
        #[serde(default)]
        calling_conv: Option<String>,
    },
    Typedef {
        name: String,
        target_uid: String,
    },
    Opaque {
        name: String,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ShardType {
    pub(crate) uid: String,
    #[serde(default)]
    pub(crate) name: String,
    pub(crate) def: ShardTypeDef,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ShardXref {
    pub(crate) from_space: u16,
    pub(crate) from: String,
    pub(crate) to_space: u16,
    pub(crate) to: String,
    pub(crate) provenance: ShardProvenance,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ShardSpace {
    pub(crate) id: u16,
    pub(crate) name: String,
    pub(crate) kind: AddressSpaceKind,
    pub(crate) addr_bytes: u8,
    pub(crate) wordsize: u32,
    pub(crate) big_endian: bool,
    pub(crate) is_default: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ShardRelocation {
    pub(crate) space: u16,
    pub(crate) addr: String,
    pub(crate) size: u8,
    pub(crate) kind: String,
    #[serde(default)]
    pub(crate) target_symbol_id: Option<u64>,
    #[serde(default)]
    pub(crate) target_symbol_key: Option<String>,
    #[serde(default)]
    pub(crate) target_space: Option<u16>,
    #[serde(default)]
    pub(crate) target_addr: Option<String>,
    #[serde(default)]
    pub(crate) addend: i64,
    pub(crate) provenance: ShardProvenance,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ShardContextPaint {
    pub(crate) space: u16,
    pub(crate) start: String,
    pub(crate) end: String,
    pub(crate) mask: [u32; 4],
    pub(crate) value: [u32; 4],
    pub(crate) provenance: ShardProvenance,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ShardCallFixup {
    pub(crate) space: u16,
    pub(crate) target: String,
    pub(crate) fixup_name: String,
    pub(crate) provenance: ShardProvenance,
}

pub(crate) fn encode_type_def(
    def: &TypeDef,
    uids: &mut TypeUidMap,
) -> Result<(String, ShardTypeDef), AgentError> {
    let mut u = |id: TypeId| uids.get_or_assign(id);
    Ok(match def {
        TypeDef::Void => (String::new(), ShardTypeDef::Void),
        TypeDef::Bool => (String::new(), ShardTypeDef::Bool),
        TypeDef::Int { bits, signed } => (
            String::new(),
            ShardTypeDef::Int {
                bits: *bits,
                signed: *signed,
            },
        ),
        TypeDef::Float { bits } => (String::new(), ShardTypeDef::Float { bits: *bits }),
        TypeDef::Pointer { pointee, size } => (
            String::new(),
            ShardTypeDef::Pointer {
                pointee_uid: u(*pointee),
                size: *size,
            },
        ),
        TypeDef::Array { elem, len } => (
            String::new(),
            ShardTypeDef::Array {
                elem_uid: u(*elem),
                len: *len,
            },
        ),
        TypeDef::Struct {
            name,
            fields,
            size,
            align,
            is_packed,
        } => (
            name.clone(),
            ShardTypeDef::Struct {
                name: name.clone(),
                fields: fields
                    .iter()
                    .map(|f| ShardField {
                        name: f.name.clone(),
                        offset: f.offset,
                        type_uid: u(f.ty),
                    })
                    .collect(),
                size: *size,
                align: *align,
                is_packed: *is_packed,
            },
        ),
        TypeDef::Union {
            name,
            fields,
            size,
            align,
        } => (
            name.clone(),
            ShardTypeDef::Union {
                name: name.clone(),
                fields: fields
                    .iter()
                    .map(|f| ShardField {
                        name: f.name.clone(),
                        offset: f.offset,
                        type_uid: u(f.ty),
                    })
                    .collect(),
                size: *size,
                align: *align,
            },
        ),
        TypeDef::Enum {
            name,
            repr_bits,
            signed,
            variants,
        } => (
            name.clone(),
            ShardTypeDef::Enum {
                name: name.clone(),
                repr_bits: *repr_bits,
                signed: *signed,
                variants: variants
                    .iter()
                    .map(|(n, v)| (n.clone(), v.to_string()))
                    .collect(),
            },
        ),
        TypeDef::FuncProto {
            ret,
            params,
            variadic,
            calling_conv,
        } => (
            String::new(),
            ShardTypeDef::FuncProto {
                ret_uid: u(*ret),
                params: params
                    .iter()
                    .map(|p| ShardParam {
                        name: p.name.clone(),
                        type_uid: u(p.ty),
                    })
                    .collect(),
                variadic: *variadic,
                calling_conv: calling_conv.clone(),
            },
        ),
        TypeDef::Typedef { name, target } => (
            name.clone(),
            ShardTypeDef::Typedef {
                name: name.clone(),
                target_uid: u(*target),
            },
        ),
        TypeDef::Opaque { name } => (name.clone(), ShardTypeDef::Opaque { name: name.clone() }),
    })
}

pub(crate) fn try_decode_non_agg(
    def: &ShardTypeDef,
    uid_to_id: &BTreeMap<String, TypeId>,
) -> Result<Option<TypeDef>, AgentError> {
    Ok(match def {
        ShardTypeDef::Void => Some(TypeDef::Void),
        ShardTypeDef::Bool => Some(TypeDef::Bool),
        ShardTypeDef::Int { bits, signed } => Some(TypeDef::Int {
            bits: *bits,
            signed: *signed,
        }),
        ShardTypeDef::Float { bits } => Some(TypeDef::Float { bits: *bits }),
        ShardTypeDef::Pointer { pointee_uid, size } => {
            uid_to_id.get(pointee_uid).map(|&pointee| TypeDef::Pointer {
                pointee,
                size: *size,
            })
        }
        ShardTypeDef::Array { elem_uid, len } => uid_to_id
            .get(elem_uid)
            .map(|&elem| TypeDef::Array { elem, len: *len }),
        ShardTypeDef::Enum {
            name,
            repr_bits,
            signed,
            variants,
        } => {
            let mut parsed = Vec::with_capacity(variants.len());
            for (vn, vs) in variants {
                let v = vs
                    .parse::<i128>()
                    .map_err(|err| vcs_err(format!("invalid enum discriminant `{vs}`: {err}")))?;
                parsed.push((vn.clone(), v));
            }
            Some(TypeDef::Enum {
                name: name.clone(),
                repr_bits: *repr_bits,
                signed: *signed,
                variants: parsed,
            })
        }
        ShardTypeDef::FuncProto {
            ret_uid,
            params,
            variadic,
            calling_conv,
        } => {
            let Some(&ret) = uid_to_id.get(ret_uid) else {
                return Ok(None);
            };
            let mut pdefs = Vec::with_capacity(params.len());
            for p in params {
                let Some(&pty) = uid_to_id.get(&p.type_uid) else {
                    return Ok(None);
                };
                pdefs.push(ParamDef {
                    name: p.name.clone(),
                    ty: pty,
                });
            }
            Some(TypeDef::FuncProto {
                ret,
                params: pdefs,
                variadic: *variadic,
                calling_conv: calling_conv.clone(),
            })
        }
        ShardTypeDef::Typedef { name, target_uid } => {
            uid_to_id.get(target_uid).map(|&target| TypeDef::Typedef {
                name: name.clone(),
                target,
            })
        }
        ShardTypeDef::Struct { .. } | ShardTypeDef::Union { .. } | ShardTypeDef::Opaque { .. } => {
            None
        }
    })
}
