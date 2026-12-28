// SPDX-License-Identifier: MIT OR Apache-2.0
//! Shared strongly-typed MCP argument primitives, schema helpers, and error DTOs.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt;
use std::path::Path;

use llm_tool::{ToolDefinition, ToolEffect, ToolProvenance};
use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::de::{self, Deserializer, Visitor};
use serde::{Deserialize, Serialize};

use crate::codec::{decode_base64, decode_hex, parse_address};
use crate::error::AgentError;
use crate::mcp_v2::McpProfile;
use crate::sandbox::SandboxMode;
use crate::session::{MAX_LOAD_BYTES, read_regular_file_bounded_checked};

/// Maximum number of `path_remap` entries accepted on a single MCP source operation.
pub(crate) const MAX_MCP_PATH_REMAPS: usize = 256;

/// Strongly-typed address input accepting either a hex/qualified address string (`"0x1000"`,
/// `"s1:0x1000"`) or an unsigned integer (`4096`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct HexAddr(pub String);

impl HexAddr {
    /// Borrow the raw address string representation.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Parse this address as an unsigned 64-bit integer (hex or decimal).
    pub fn parse_u64(&self) -> Result<u64, AgentError> {
        parse_address(&self.0)
    }

    /// Parse this address as a non-empty trimmed string.
    #[must_use]
    pub fn non_empty(&self) -> Option<&str> {
        let trimmed = self.0.trim();
        (!trimmed.is_empty()).then_some(trimmed)
    }
}

impl fmt::Display for HexAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for HexAddr {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<u64> for HexAddr {
    fn from(value: u64) -> Self {
        Self(value.to_string())
    }
}

impl<'de> Deserialize<'de> for HexAddr {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct HexAddrVisitor;
        impl Visitor<'_> for HexAddrVisitor {
            type Value = HexAddr;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a hex address string or unsigned integer")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(HexAddr(v.to_string()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(HexAddr(v))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(HexAddr(v.to_string()))
            }
        }
        deserializer.deserialize_any(HexAddrVisitor)
    }
}

impl JsonSchema for HexAddr {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("HexAddr")
    }

    fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
        json_schema!({ "type": "string" })
    }
}

/// Strongly-typed function selector accepting either a function name/address string or integer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct FuncSelector(pub String);

impl FuncSelector {
    /// Borrow the raw selector string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Return the trimmed selector if non-empty.
    #[must_use]
    pub fn non_empty(&self) -> Option<&str> {
        let trimmed = self.0.trim();
        (!trimmed.is_empty()).then_some(trimmed)
    }
}

impl<'de> Deserialize<'de> for FuncSelector {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        HexAddr::deserialize(deserializer).map(|h| Self(h.0))
    }
}

impl JsonSchema for FuncSelector {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("FuncSelector")
    }

    fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
        json_schema!({ "type": ["string", "integer"] })
    }
}

/// Strongly-typed chip selector accepting either a `u16` chip ID or a non-empty chip name string.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum ChipSelector {
    /// Numeric chip identifier (`0..=65535`).
    Id(u16),
    /// Named chip identifier.
    Name(String),
}

impl ChipSelector {
    /// Convert this selector into the canonical string passed to `ProjectSession::world_*`.
    pub fn to_selector_string(&self, action: &str) -> Result<String, AgentError> {
        match self {
            Self::Id(id) => Ok(id.to_string()),
            Self::Name(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return Err(AgentError::InvalidArgument(format!(
                        "world.{action} `chip` must be an integer or non-empty string"
                    )));
                }
                Ok(trimmed.to_string())
            }
        }
    }
}

impl<'de> Deserialize<'de> for ChipSelector {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ChipVisitor;
        impl Visitor<'_> for ChipVisitor {
            type Value = ChipSelector;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a u16 chip id or non-empty chip name string")
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                u16::try_from(v)
                    .map(ChipSelector::Id)
                    .map_err(|_| E::custom(format!("`chip` {v} exceeds 65535")))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(ChipSelector::Name(v.to_string()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(ChipSelector::Name(v))
            }
        }
        deserializer.deserialize_any(ChipVisitor)
    }
}

impl JsonSchema for ChipSelector {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("ChipSelector")
    }

    fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
        json_schema!({
            "oneOf": [
                { "type": "integer", "minimum": 0, "maximum": 65535 },
                { "type": "string" }
            ]
        })
    }
}

/// Strongly-typed compile-path remap entry accepting `[from, to]` or `{"from": ..., "to": ...}`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PathRemapEntry {
    /// Two-element `[from, to]` array.
    Pair([String; 2]),
    /// Explicit `{ "from": ..., "to": ... }` object (unknown keys rejected).
    Object(PathRemapObject),
}

/// Explicit `{ "from": ..., "to": ... }` compile-path remap object.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PathRemapObject {
    /// Original compile-time path prefix.
    pub from: String,
    /// Target remapped path prefix.
    pub to: String,
}

impl JsonSchema for PathRemapEntry {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("PathRemapEntry")
    }

    fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
        json_schema!({
            "oneOf": [
                { "type": "array", "items": { "type": "string" }, "minItems": 2, "maxItems": 2 },
                {
                    "type": "object",
                    "required": ["from", "to"],
                    "additionalProperties": false,
                    "properties": {
                        "from": { "type": "string" },
                        "to": { "type": "string" }
                    }
                }
            ]
        })
    }
}

impl PathRemapEntry {
    /// Validate and normalize a slice of [`PathRemapEntry`] into deduplicated `(from, to)` pairs.
    pub fn validate_list(entries: &[Self]) -> Result<Vec<(String, String)>, AgentError> {
        if entries.len() > MAX_MCP_PATH_REMAPS {
            return Err(AgentError::InvalidArgument(format!(
                "`path_remap` exceeds maximum of {MAX_MCP_PATH_REMAPS} entries"
            )));
        }
        let mut seen_from = BTreeSet::new();
        let mut out = Vec::with_capacity(entries.len());
        for entry in entries {
            let (from, to) = match entry {
                Self::Pair([f, t]) => (f.as_str(), t.as_str()),
                Self::Object(obj) => (obj.from.as_str(), obj.to.as_str()),
            };
            if from.trim().is_empty() {
                return Err(AgentError::InvalidArgument(
                    "path_remap `from` prefix must not be empty".to_string(),
                ));
            }
            if from.contains('\0') || to.contains('\0') {
                return Err(AgentError::InvalidArgument(
                    "path_remap entries must not contain NUL bytes".to_string(),
                ));
            }
            if !seen_from.insert(from.to_string()) {
                return Err(AgentError::InvalidArgument(format!(
                    "duplicate `path_remap` source prefix `{from}`"
                )));
            }
            out.push((from.to_string(), to.to_string()));
        }
        Ok(out)
    }
}

/// Shared per-call budget and compaction options embedded into every MCP tool args struct.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[schemars(inline)]
pub struct BudgetArgs {
    /// Toggle lossless `Deflate-D` compaction (`true` by default).
    #[serde(default)]
    pub compact: Option<bool>,
    /// Optional per-call response byte ceiling (clamped to server `hard_max_bytes`).
    #[serde(default)]
    #[schemars(range(min = 1))]
    pub max_bytes: Option<usize>,
}

/// Shared binary payload selector accepting exactly one of `path`, `hex`, or `base64`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[schemars(inline)]
pub struct BinaryInputArgs {
    /// Host path to a regular binary file (symlink-checked under `--secure`).
    #[serde(default)]
    pub path: Option<String>,
    /// Raw hexadecimal bytes.
    #[serde(default)]
    pub hex: Option<String>,
    /// Raw base64-encoded bytes.
    #[serde(default)]
    pub base64: Option<String>,
}

impl BinaryInputArgs {
    /// Return `true` when at least one input source (`path`, `hex`, or `base64`) is present.
    #[must_use]
    pub fn has_any(&self) -> bool {
        self.path.as_deref().is_some_and(|s| !s.is_empty())
            || self.hex.as_deref().is_some_and(|s| !s.is_empty())
            || self.base64.as_deref().is_some_and(|s| !s.is_empty())
    }

    /// Read and validate bounded input bytes from `path`, `hex`, or `base64`.
    pub fn read_bytes_checked(&self, sandbox: SandboxMode) -> Result<Vec<u8>, AgentError> {
        let path = self.path.as_deref().filter(|s| !s.is_empty());
        let hex = self.hex.as_deref().filter(|s| !s.is_empty());
        let b64 = self.base64.as_deref().filter(|s| !s.is_empty());
        let count =
            usize::from(path.is_some()) + usize::from(hex.is_some()) + usize::from(b64.is_some());
        if count != 1 {
            return Err(AgentError::InvalidArgument(
                "specify exactly one of `path`, `hex`, or `base64`".to_string(),
            ));
        }
        if let Some(p) = path {
            return read_regular_file_bounded_checked(Path::new(p), MAX_LOAD_BYTES, sandbox);
        }
        let bytes = if let Some(h) = hex {
            decode_hex(h)?
        } else if let Some(b) = b64 {
            decode_base64(b)?
        } else {
            Vec::new()
        };
        if bytes.len() > MAX_LOAD_BYTES {
            return Err(AgentError::InvalidArgument(format!(
                "payload exceeds maximum size of {MAX_LOAD_BYTES} bytes"
            )));
        }
        Ok(bytes)
    }
}

/// Zero-sized JSON Schema marker emitting `{"type": "object"}` for external crate structs.
#[derive(Clone, Copy, Debug, Default)]
pub struct SchemaObject;

impl JsonSchema for SchemaObject {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("SchemaObject")
    }

    fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
        json_schema!({ "type": "object" })
    }
}

/// Zero-sized JSON Schema marker emitting `{}` (unconstrained JSON value, e.g. `TypeSpec`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SchemaAny;

impl JsonSchema for SchemaAny {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("SchemaAny")
    }

    fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
        json_schema!({})
    }
}

/// Zero-sized JSON Schema marker emitting `{"type": "array"}`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SchemaArray;

impl JsonSchema for SchemaArray {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("SchemaArray")
    }

    fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
        json_schema!({ "type": "array" })
    }
}

/// Strongly-typed MCP tool error body returned inside `ToolCallResult { is_error: true }`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpToolErrorDto {
    /// Human-readable error message.
    pub error: String,
    /// Stable machine-readable error code.
    pub code: &'static str,
    /// Always `true` for tool errors.
    #[serde(rename = "isError")]
    pub is_error: bool,
    /// Optional profile-aware recovery hint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

impl McpToolErrorDto {
    /// Construct a structured tool error DTO from an [`AgentError`] and active [`McpProfile`].
    #[must_use]
    pub fn from_agent_error(err: &AgentError, profile: McpProfile) -> Self {
        Self {
            error: err.to_string(),
            code: err.code(),
            is_error: true,
            hint: err.hint_for_profile(profile),
        }
    }
}

/// Strongly-typed MCP tool definition emitted by `tools/list` and compat `*_tool_definitions()`.
#[derive(Clone, Debug, Serialize)]
pub struct McpToolDefDto {
    /// Tool name.
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// JSON Schema for the tool's input parameters.
    #[serde(rename = "inputSchema")]
    // HYGIENE: `llm_tool::ToolDefinition::parameter_schema` is `serde_json::Value`.
    pub input_schema: serde_json::Value,
}

impl McpToolDefDto {
    /// Project into the untyped `tools/list` entry consumed by compat `*_tool_definitions()`
    /// callers (infallible: string keys and an already-materialized schema value).
    #[must_use]
    // HYGIENE: compat projection over `llm_tool::ToolDefinition::parameter_schema`.
    pub fn into_value(self) -> serde_json::Value {
        // HYGIENE: compat projection over `llm_tool::ToolDefinition::parameter_schema`.
        let mut obj = serde_json::Map::new();
        let _prev_name = obj.insert("name".to_string(), self.name.into());
        let _prev_desc = obj.insert("description".to_string(), self.description.into());
        let _prev_schema = obj.insert("inputSchema".to_string(), self.input_schema);
        obj.into()
    }
}

impl From<&ToolDefinition> for McpToolDefDto {
    fn from(def: &ToolDefinition) -> Self {
        Self {
            name: def.name.clone(),
            description: def.description.clone(),
            input_schema: def.parameter_schema.clone(),
        }
    }
}

/// Build an inlined [`ToolDefinition`] directly from a strongly-typed `T: JsonSchema`.
#[must_use]
pub fn tool_def_from_schema<T: JsonSchema>(
    name: &str,
    description: &str,
    effect: ToolEffect,
    provenance: ToolProvenance,
) -> ToolDefinition {
    let settings = schemars::generate::SchemaSettings::default()
        .with(|s| {
            s.inline_subschemas = true;
        })
        .with_transform(flatten_string_const_one_of);
    let generator = settings.into_generator();
    let root = generator.into_root_schema_for::<T>();
    // HYGIENE: `llm_tool::ToolDefinition::with_effect` requires `serde_json::Value`.
    let schema_val = root.to_value();
    ToolDefinition::with_effect(name, description, schema_val, effect).with_provenance(provenance)
}

/// Collapse schemars' documented unit-enum projection (`oneOf: [{type: "string", const: ..}]`)
/// into a flat `{"type": "string", "enum": [..]}` so MCP clients can read
/// `properties.<field>.enum` directly, including policy-narrowed single-action enums.
fn flatten_string_const_one_of(schema: &mut Schema) {
    schemars::transform::transform_subschemas(&mut flatten_string_const_one_of, schema);
    let Some(variants) = schema.get("oneOf").and_then(|v| v.as_array()) else {
        return;
    };
    let mut consts: Vec<String> = Vec::with_capacity(variants.len());
    for variant in variants {
        let Some(obj) = variant.as_object() else {
            return;
        };
        let is_plain_string = obj.get("type").and_then(|t| t.as_str()) == Some("string")
            && obj
                .keys()
                .all(|k| matches!(k.as_str(), "type" | "const" | "description"));
        match obj.get("const").and_then(|c| c.as_str()) {
            Some(c) if is_plain_string => consts.push(c.to_string()),
            _ => return,
        }
    }
    if consts.is_empty() {
        return;
    }
    let _one_of = schema.remove("oneOf");
    let _prev_type = schema.insert("type".to_string(), "string".into());
    let _prev_enum = schema.insert("enum".to_string(), consts.into());
}

/// Optional `Option<T>` serializer/deserializer wrapper that keeps JSON Schema as `T` (instead
/// of `anyOf: [T, null]`) so `properties.<field>.enum` remains directly accessible.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct InlineOpt<T>(pub Option<T>);

impl<T> Default for InlineOpt<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T: JsonSchema> JsonSchema for InlineOpt<T> {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        T::schema_name()
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        T::json_schema(generator)
    }
}
