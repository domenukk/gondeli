//! Strongly-typed JSON RPC wire envelopes, shared inputs, and core/analysis/emu/JIT DTOs.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;

use gndli_core::{Address, AddressSpaceId};
use gndli_decomp::DecompMetrics;
use gndli_sleigh::SystemOverlaySpec;
use serde::de::{
    self, DeserializeOwned, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess,
    Visitor,
};
use serde::{Deserialize, Serialize};

use crate::error::WebError;
use crate::format::{MidBlockSummary, parse_address_str, parse_qualified_address_str};

/// Fallback serialized response returned only if JSON serialization itself fails.
pub(crate) const FALLBACK_ERR_JSON: &str =
    r#"{"ok":false,"error":"failed to serialize JSON response"}"#;

/// Standard successful JSON RPC envelope (`{ "ok": true, "data": ... }`).
#[derive(Debug, Serialize)]
struct OkEnvelope<'a, T: Serialize> {
    ok: bool,
    data: &'a T,
}

/// Standard failed JSON RPC envelope (`{ "ok": false, "error": "..." }`).
#[derive(Debug, Serialize)]
struct ErrEnvelope<'a> {
    ok: bool,
    error: &'a str,
}

/// Serialize a typed payload inside the canonical `{ "ok": true, "data": ... }` envelope.
#[must_use]
pub(crate) fn serialize_ok_envelope<T: Serialize>(data: &T) -> String {
    match serde_json::to_string(&OkEnvelope { ok: true, data }) {
        Ok(s) => s,
        Err(_err) => FALLBACK_ERR_JSON.to_string(),
    }
}

/// Serialize an error message inside the canonical `{ "ok": false, "error": "..." }` envelope.
#[must_use]
pub(crate) fn serialize_err_envelope(error: &str) -> String {
    match serde_json::to_string(&ErrEnvelope { ok: false, error }) {
        Ok(s) => s,
        Err(_err) => FALLBACK_ERR_JSON.to_string(),
    }
}

/// Maximum JSON nesting depth accepted inside RPC `params` (the `params` object is level 1).
pub(crate) const MAX_PARAMS_DEPTH: usize = 128;

/// Depth-bounded value skipper used instead of [`IgnoredAny`] for `params` values, because
/// `serde_json` skips `IgnoredAny` without applying its recursion limit. `remaining` is the number
/// of further container levels (`[`/`{`) this value may open.
#[derive(Clone, Copy)]
struct BoundedSkip {
    remaining: usize,
}

impl BoundedSkip {
    fn child<E: de::Error>(&self) -> Result<Self, E> {
        match self.remaining.checked_sub(1) {
            Some(remaining) => Ok(Self { remaining }),
            None => Err(E::custom(format_args!(
                "`params` nesting exceeds {MAX_PARAMS_DEPTH} levels"
            ))),
        }
    }
}

impl<'de> DeserializeSeed<'de> for BoundedSkip {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for BoundedSkip {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_bool<E: de::Error>(self, _v: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E: de::Error>(self, _v: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E: de::Error>(self, _v: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E: de::Error>(self, _v: &str) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_none<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let child = self.child::<A::Error>()?;
        while seq.next_element_seed(child)?.is_some() {}
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let child = self.child::<A::Error>()?;
        while map.next_key::<IgnoredAny>()?.is_some() {
            map.next_value_seed(child)?;
        }
        Ok(())
    }
}

/// Zero-allocation marker verifying that a JSON field is strictly an object (`{ ... }`) nested at
/// most [`MAX_PARAMS_DEPTH`] levels deep.
#[derive(Debug, Default)]
struct JsonObjectOnly;

impl<'de> Deserialize<'de> for JsonObjectOnly {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor;

        impl<'de> Visitor<'de> for ObjectVisitor {
            type Value = JsonObjectOnly;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object or null")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_key::<IgnoredAny>()?.is_some() {
                    map.next_value_seed(BoundedSkip {
                        remaining: MAX_PARAMS_DEPTH - 1,
                    })?;
                }
                Ok(JsonObjectOnly)
            }
        }

        deserializer.deserialize_map(ObjectVisitor)
    }
}

/// First-pass RPC envelope peek extracting `op` while validating that `params` is an object,
/// `null`, or omitted without building a `serde_json::Value` DOM.
#[derive(Debug, Deserialize)]
pub(crate) struct RpcOpPeek {
    pub(crate) op: String,
    #[serde(default)]
    params: Option<JsonObjectOnly>,
}

impl RpcOpPeek {
    /// Parse the RPC envelope header and verify that `params` is an object or null.
    pub(crate) fn parse(req_json: &str) -> Result<Self, WebError> {
        let peek: Self = serde_json::from_str(req_json)?;
        let _validated = &peek.params;
        Ok(peek)
    }
}

#[derive(Debug, Deserialize)]
struct TypedRpcEnvelope<P> {
    #[serde(default)]
    params: Option<P>,
}

/// Deserialize the `params` object of a JSON RPC request directly into typed struct `P`.
pub(crate) fn parse_rpc_params<P: Default + DeserializeOwned>(
    req_json: &str,
) -> Result<P, WebError> {
    let env: TypedRpcEnvelope<P> = serde_json::from_str(req_json)?;
    Ok(env.params.unwrap_or_default())
}

/// Deserialize a strictly typed boolean when a key is present (rejecting `null` or non-booleans).
pub(crate) fn deserialize_present_bool<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<bool>, D::Error> {
    bool::deserialize(deserializer).map(Some)
}

/// Deserialize a JSON address field accepting either an unsigned integer or a string.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum AddrInput {
    /// Unsigned 64-bit integer address offset.
    Num(u64),
    /// Decimal, `0x...`, or `sN:0x...` address string.
    Str(String),
}

impl AddrInput {
    /// Parse this input as an unsigned 64-bit address offset in the default RAM space.
    pub fn into_u64(&self, name: &'static str) -> Result<u64, WebError> {
        match self {
            Self::Num(v) => Ok(*v),
            Self::Str(s) => parse_address_str(s).map_err(|err| match err {
                WebError::InvalidParam { reason, .. } => WebError::invalid_param(name, reason),
                other => other,
            }),
        }
    }

    /// Parse this input as a qualified [`Address`] defaulting to `default_space`.
    pub fn into_qualified(
        &self,
        default_space: AddressSpaceId,
        name: &'static str,
    ) -> Result<Address, WebError> {
        match self {
            Self::Num(offset) => Ok(Address::new(default_space, *offset)),
            Self::Str(s) => {
                parse_qualified_address_str(s, default_space).map_err(|err| match err {
                    WebError::InvalidParam { reason, .. } => WebError::invalid_param(name, reason),
                    other => other,
                })
            }
        }
    }
}

/// Parse an optional [`AddrInput`] into `Option<u64>`, treating blank strings as `None`.
pub(crate) fn opt_addr_u64(
    input: Option<&AddrInput>,
    name: &'static str,
) -> Result<Option<u64>, WebError> {
    match input {
        None => Ok(None),
        Some(AddrInput::Str(s)) if s.trim().is_empty() => Ok(None),
        Some(other) => other.into_u64(name).map(Some),
    }
}

/// Pagination cursor accepting either an unsigned integer or a decimal string.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum CursorInput {
    Num(u64),
    Str(String),
}

impl CursorInput {
    pub(crate) fn parse_offset(&self) -> Result<usize, WebError> {
        match self {
            Self::Num(raw) => Ok(usize::try_from(*raw).unwrap_or(usize::MAX)),
            Self::Str(s) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    Ok(0)
                } else {
                    trimmed.parse::<usize>().map_err(|err| {
                        WebError::invalid_param("offset", format!("invalid integer cursor: {err}"))
                    })
                }
            }
        }
    }
}

/// Function/address target selector accepting a symbol/address string or integer offset.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum TargetInput {
    Num(u64),
    Str(String),
}

/// Typed representation of a `GNDQL` [`gndli_query::Atom`] for JSON serialization.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum QueryAtomDto {
    /// Signed 64-bit integer value.
    Int(i64),
    /// Unsigned 64-bit integer value.
    Uint(u64),
    /// Text string or formatted address/overflow integer.
    Str(String),
    /// Boolean value.
    Bool(bool),
}

/// Unsigned 128-bit integer input accepting JSON integers or decimal/`0x` strings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct U128Input(pub(crate) u128);

impl<'de> Deserialize<'de> for U128Input {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct U128Visitor;

        impl Visitor<'_> for U128Visitor {
            type Value = U128Input;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a non-negative integer or hex/decimal string")
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(U128Input(u128::from(v)))
            }

            fn visit_u128<E: de::Error>(self, v: u128) -> Result<Self::Value, E> {
                Ok(U128Input(v))
            }

            fn visit_str<E: de::Error>(self, s: &str) -> Result<Self::Value, E> {
                let trimmed = s.trim();
                if let Some(hex) = trimmed
                    .strip_prefix("0x")
                    .or_else(|| trimmed.strip_prefix("0X"))
                {
                    u128::from_str_radix(hex, 16)
                        .map(U128Input)
                        .map_err(|err| E::custom(format!("invalid hex u128: {err}")))
                } else {
                    trimmed
                        .parse::<u128>()
                        .map(U128Input)
                        .map_err(|err| E::custom(format!("invalid u128: {err}")))
                }
            }
        }

        deserializer.deserialize_any(U128Visitor)
    }
}

// ---------------------------------------------------------------------------
// Core / Engine Request & Response DTOs
// ---------------------------------------------------------------------------

/// Active analysis policy descriptor returned by `info` and `set_policy`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PolicyDto {
    /// Decompilation policy (`"allowed"` or `"forbidden"`).
    pub decompile: &'static str,
    /// Whether Mid-IR and fact-store output is allowed.
    pub allow_ir_output: bool,
    /// Whether disassembly output is allowed.
    pub allow_disasm: bool,
}

/// Strictly-validated request payload for `set_policy` (unknown keys are rejected).
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SetPolicyParams {
    #[serde(default, deserialize_with = "deserialize_present_bool")]
    pub(crate) no_decompile: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_present_bool")]
    pub(crate) allow_ir_output: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_present_bool")]
    pub(crate) allow_disasm: Option<bool>,
}

/// Parse `set_policy` parameters with strict unknown-key rejection and clear diagnostics.
pub(crate) fn parse_set_policy_params(req_json: &str) -> Result<SetPolicyParams, WebError> {
    let env: TypedRpcEnvelope<SetPolicyParams> =
        serde_json::from_str(req_json).map_err(|err| {
            let msg = err.to_string();
            if msg.contains("unknown field") {
                WebError::invalid_param(
                    "params",
                    format!(
                        "unknown policy field ({msg}; expected `no_decompile`, `allow_ir_output`, or `allow_disasm`)"
                    ),
                )
            } else {
                WebError::Json(err)
            }
        })?;
    Ok(env.params.unwrap_or_default())
}

/// Request parameters for `probe_binary`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct ProbeBinaryParams {
    #[serde(default)]
    pub(crate) bytes_hex: Option<String>,
    #[serde(default)]
    pub(crate) hex: Option<String>,
}

/// Raw firmware architecture detection hint returned by [`ProbeResponse`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ProbeHintDto {
    /// Detected architecture name.
    pub arch: String,
    /// Endianness (`"little"` or `"big"`).
    pub endian: &'static str,
    /// Pointer width in bits.
    pub bits: u8,
    /// Suggested SLEIGH language identifier, if known.
    pub language_id: Option<String>,
    /// Suggested base load address, formatted as hex.
    pub base_addr: Option<String>,
    /// Suggested entry point address, formatted as hex.
    pub entry: Option<String>,
    /// Detection confidence in basis points (`0..=10_000`).
    pub confidence_bps: u16,
    /// Human-readable heuristic rationale.
    pub reason: String,
}

/// Pre-ISA binary format and architecture probe summary returned by [`crate::Workbench::probe_binary`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ProbeResponse {
    /// Detected container format (`"elf"`, `"pe"`, `"macho"`, `"wasm"`, `"linux_arm64"`, etc.).
    pub format: &'static str,
    /// Detected architecture identifier.
    pub arch: String,
    /// Byte order (`"little"` or `"big"`).
    pub endian: &'static str,
    /// Address width in bits (`0` if unknown).
    pub bits: u8,
    /// Suggested SLEIGH language identifier, if available.
    pub language_id: Option<String>,
    /// Suggested compiler specification identifier, if available.
    pub compiler_id: Option<&'static str>,
    /// Formatted entry point address, if present.
    pub entry: Option<String>,
    /// Numeric entry point offset, if present.
    pub entry_offset: Option<u64>,
    /// Input byte length.
    pub size: usize,
    /// Ranked raw-firmware architecture hints (populated for `"raw"` images).
    pub hints: Vec<ProbeHintDto>,
    /// Suggested full-system board preset, when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recommended_board: Option<&'static str>,
    /// WebAssembly binary format version (present only when `format == "wasm"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wasm_version: Option<u32>,
}

/// Optional load options JSON passed to `load_binary` or [`crate::Workbench::load_binary_bytes`].
#[derive(Debug, Default, Deserialize)]
pub(crate) struct LoadBinaryParams {
    #[serde(default)]
    pub(crate) bytes_hex: Option<String>,
    #[serde(default)]
    pub(crate) hex: Option<String>,
    #[serde(default)]
    pub(crate) base: Option<AddrInput>,
    #[serde(default)]
    pub(crate) base_addr: Option<AddrInput>,
    #[serde(default)]
    pub(crate) arch: Option<String>,
    #[serde(default)]
    pub(crate) endian: Option<String>,
    #[serde(default)]
    pub(crate) format: Option<String>,
    #[serde(default)]
    pub(crate) load_dwarf: Option<bool>,
    #[serde(default)]
    pub(crate) entry_points: Option<Vec<AddrInput>>,
}

/// Single loader diagnostic item embedded in [`LoadBinaryResponse`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LoadDiagnosticDto {
    /// Lowercase severity label.
    pub severity: String,
    /// Diagnostic category label.
    pub kind: String,
    /// Optional formatted address associated with the diagnostic.
    pub addr: Option<String>,
    /// Human-readable message.
    pub message: String,
}

/// Summary returned by `load_binary` and [`crate::Workbench::load_binary_bytes`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LoadBinaryResponse {
    /// Detected binary format.
    pub format: String,
    /// Detected architecture.
    pub arch: String,
    /// Detected byte order.
    pub endian: String,
    /// Formatted base load address.
    pub base_addr: String,
    /// Numeric base load offset.
    pub base_offset: u64,
    /// Formatted entry point addresses.
    pub entry_points: Vec<String>,
    /// Number of loaded memory segments.
    pub segment_count: usize,
    /// Number of loaded symbols.
    pub symbol_count: usize,
    /// Number of discovered functions.
    pub function_count: usize,
    /// Number of parsed relocations.
    pub reloc_count: usize,
    /// Monotonic program database revision sequence number.
    pub revision: u64,
    /// Canonical revision digest hex string.
    pub digest: String,
    /// Non-fatal loader diagnostics.
    pub diagnostics: Vec<LoadDiagnosticDto>,
}

/// Request parameters for `load_isa` (accepting `.gisa` binary/hex or inline `.slaspec`).
#[derive(Debug, Default, Deserialize)]
pub(crate) struct LoadIsaParams {
    #[serde(default)]
    pub(crate) bytes_hex: Option<String>,
    #[serde(default)]
    pub(crate) hex: Option<String>,
    #[serde(default)]
    pub(crate) hot_isa: Option<bool>,
    #[serde(default)]
    pub(crate) exec_only: Option<bool>,
    #[serde(default)]
    pub(crate) slaspec: Option<String>,
    #[serde(default)]
    pub(crate) name: Option<String>,
    #[serde(default)]
    pub(crate) arch: Option<String>,
    #[serde(default)]
    pub(crate) language_id: Option<String>,
    #[serde(default)]
    pub(crate) files: Option<BTreeMap<String, String>>,
    #[serde(default)]
    pub(crate) pspec_xml: Option<String>,
    #[serde(default)]
    pub(crate) cspec_xml: Option<String>,
    #[serde(default)]
    pub(crate) overlay: Option<SystemOverlaySpec>,
}

/// Request parameters for `load_isa_slaspec`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct LoadIsaSlaspecParams {
    #[serde(default)]
    pub(crate) slaspec: Option<String>,
    #[serde(default)]
    pub(crate) name: Option<String>,
    #[serde(default)]
    pub(crate) arch: Option<String>,
    #[serde(default)]
    pub(crate) language_id: Option<String>,
    #[serde(default)]
    pub(crate) files: Option<BTreeMap<String, String>>,
    #[serde(default)]
    pub(crate) pspec_xml: Option<String>,
    #[serde(default)]
    pub(crate) cspec_xml: Option<String>,
    #[serde(default)]
    pub(crate) overlay: Option<SystemOverlaySpec>,
}

/// Summary returned by `load_isa`, `load_isa_slaspec`, and [`crate::Workbench::load_isa_gisa`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LoadIsaResponse {
    /// Logical SLEIGH language identifier.
    pub language_id: String,
    /// Architecture label.
    pub arch: String,
    /// Byte order label.
    pub endian: String,
    /// Default address space width in bits.
    pub addr_bits: u32,
    /// Total defined registers.
    pub register_count: usize,
    /// Total defined `CALLOTHER` userops.
    pub user_op_count: usize,
    /// Hex-encoded 256-bit specification digest.
    pub spec_digest: String,
    /// Whether the fast `hot_isa` pre-decoder is active.
    pub hot_isa: bool,
    /// Whether display print pieces were stripped (`exec_only` mode).
    pub exec_only: bool,
}

/// Response returned by `info`.
#[derive(Debug, Serialize)]
pub(crate) struct InfoResponse {
    pub(crate) version: &'static str,
    pub(crate) loaded: bool,
    pub(crate) revision: Option<u64>,
    pub(crate) digest: Option<String>,
    pub(crate) arch: Option<String>,
    pub(crate) endian: Option<String>,
    pub(crate) format: Option<String>,
    pub(crate) base_addr: Option<String>,
    pub(crate) entry_points: Vec<String>,
    pub(crate) function_count: usize,
    pub(crate) symbol_count: usize,
    pub(crate) segment_count: usize,
    pub(crate) annotation_count: usize,
    pub(crate) reloc_count: usize,
    pub(crate) isa_loaded: bool,
    pub(crate) isa_language_id: Option<String>,
    pub(crate) isa_arch: Option<String>,
    pub(crate) isa_addr_bits: Option<u32>,
    pub(crate) isa_digest: Option<String>,
    pub(crate) isa_hot_isa: bool,
    pub(crate) isa_exec_only: bool,
    pub(crate) emu_active: bool,
    pub(crate) ttd_active: bool,
    pub(crate) sys_active: bool,
    pub(crate) world_active: bool,
    pub(crate) jit_smc_epoch: u32,
    pub(crate) policy: PolicyDto,
    pub(crate) last_error: Option<String>,
}

/// Response returned by `reset`.
#[derive(Debug, Serialize)]
pub(crate) struct ResetResponse {
    pub(crate) reset: bool,
}

// ---------------------------------------------------------------------------
// Analysis / Listing / Decompile / Query / Edit DTOs
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
pub(crate) struct ListFunctionsParams {
    #[serde(default)]
    pub(crate) offset: Option<CursorInput>,
    #[serde(default)]
    pub(crate) cursor: Option<CursorInput>,
    #[serde(default)]
    pub(crate) limit: Option<u64>,
    #[serde(default)]
    pub(crate) filter: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct FunctionItemDto {
    pub(crate) id: u64,
    pub(crate) name: String,
    pub(crate) addr: String,
    pub(crate) offset: u64,
    pub(crate) size: Option<u64>,
    pub(crate) is_noreturn: bool,
    pub(crate) is_thunk: bool,
}

#[derive(Debug, Serialize)]
pub(crate) struct ListFunctionsResponse {
    pub(crate) items: Vec<FunctionItemDto>,
    pub(crate) total: usize,
    pub(crate) offset: usize,
    pub(crate) limit: usize,
    pub(crate) next_offset: Option<usize>,
    pub(crate) truncated: bool,
}

#[derive(Debug, Serialize)]
pub(crate) struct SegmentItemDto {
    pub(crate) name: String,
    pub(crate) space: u16,
    pub(crate) start: String,
    pub(crate) end: String,
    pub(crate) start_offset: u64,
    pub(crate) end_offset: u64,
    pub(crate) size: u64,
    pub(crate) perms: String,
    pub(crate) initialized_len: u64,
    pub(crate) zero_fill: bool,
    pub(crate) file_offset: Option<u64>,
}

#[derive(Debug, Serialize)]
pub(crate) struct ListSegmentsResponse {
    pub(crate) items: Vec<SegmentItemDto>,
    pub(crate) total: usize,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct ListSymbolsParams {
    #[serde(default)]
    pub(crate) offset: Option<CursorInput>,
    #[serde(default)]
    pub(crate) cursor: Option<CursorInput>,
    #[serde(default)]
    pub(crate) limit: Option<u64>,
    #[serde(default)]
    pub(crate) filter: Option<String>,
    #[serde(default)]
    pub(crate) kind: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct SymbolItemDto {
    pub(crate) id: u64,
    pub(crate) name: String,
    pub(crate) addr: String,
    pub(crate) offset: u64,
    pub(crate) size: u64,
    pub(crate) kind: String,
}

#[derive(Debug, Serialize)]
pub(crate) struct ListSymbolsResponse {
    pub(crate) items: Vec<SymbolItemDto>,
    pub(crate) total: usize,
    pub(crate) offset: usize,
    pub(crate) limit: usize,
    pub(crate) next_offset: Option<usize>,
    pub(crate) truncated: bool,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct DisasmParams {
    #[serde(default)]
    pub(crate) func: Option<TargetInput>,
    #[serde(default)]
    pub(crate) name: Option<TargetInput>,
    #[serde(default)]
    pub(crate) addr: Option<AddrInput>,
    #[serde(default)]
    pub(crate) count: Option<u64>,
    #[serde(default)]
    pub(crate) linear: Option<bool>,
}

#[derive(Debug, Serialize)]
pub(crate) struct DisasmInstDto {
    pub(crate) addr: String,
    pub(crate) offset: u64,
    pub(crate) len: u8,
    pub(crate) bytes_hex: String,
    pub(crate) mnemonic: String,
    pub(crate) operands: String,
    pub(crate) text: String,
    pub(crate) pcode_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) comment: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct DisasmResponse {
    pub(crate) function: Option<String>,
    pub(crate) start_addr: String,
    pub(crate) start_offset: u64,
    pub(crate) mode: &'static str,
    pub(crate) count: usize,
    pub(crate) truncated: bool,
    pub(crate) instructions: Vec<DisasmInstDto>,
    pub(crate) diagnostics: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct TargetParams {
    #[serde(default)]
    pub(crate) func: Option<TargetInput>,
    #[serde(default)]
    pub(crate) name: Option<TargetInput>,
    #[serde(default)]
    pub(crate) addr: Option<AddrInput>,
}

#[derive(Debug, Serialize)]
pub(crate) struct MidIrResponse {
    pub(crate) function: String,
    pub(crate) addr: String,
    pub(crate) offset: u64,
    pub(crate) block_count: usize,
    pub(crate) value_count: usize,
    pub(crate) effect_count: usize,
    pub(crate) slot_count: usize,
    pub(crate) param_count: usize,
    pub(crate) return_count: usize,
    pub(crate) text: String,
    pub(crate) blocks: Vec<MidBlockSummary>,
    pub(crate) diagnostics: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct DecompileParams {
    #[serde(default)]
    pub(crate) func: Option<TargetInput>,
    #[serde(default)]
    pub(crate) name: Option<TargetInput>,
    #[serde(default)]
    pub(crate) addr: Option<AddrInput>,
    #[serde(default)]
    pub(crate) format: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct SourceSpanDto {
    pub(crate) line: u32,
    pub(crate) col_start: u32,
    pub(crate) col_end: u32,
    pub(crate) byte_start: usize,
    pub(crate) byte_end: usize,
    pub(crate) addr: String,
    pub(crate) offset: u64,
}

#[derive(Debug, Serialize)]
pub(crate) struct DecompDiagnosticDto {
    pub(crate) code: String,
    pub(crate) addr: String,
    pub(crate) message: String,
}

#[derive(Debug, Serialize)]
pub(crate) struct DecompileResponse {
    pub(crate) function: String,
    pub(crate) addr: String,
    pub(crate) offset: u64,
    pub(crate) format: &'static str,
    pub(crate) code: String,
    pub(crate) metrics: DecompMetrics,
    pub(crate) source_map: Vec<SourceSpanDto>,
    pub(crate) comments: BTreeMap<String, String>,
    pub(crate) trivial_kind: String,
    pub(crate) diagnostics: Vec<DecompDiagnosticDto>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct DecompileBatchParams {
    #[serde(default)]
    pub(crate) funcs: Option<Vec<TargetInput>>,
    #[serde(default)]
    pub(crate) offset: Option<CursorInput>,
    #[serde(default)]
    pub(crate) cursor: Option<CursorInput>,
    #[serde(default)]
    pub(crate) limit: Option<u64>,
    #[serde(default)]
    pub(crate) format: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct DecompileBatchItemDto {
    pub(crate) func: String,
    pub(crate) addr: String,
    pub(crate) offset: u64,
    pub(crate) ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) data: Option<DecompileResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) error: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct DecompileBatchResponse {
    pub(crate) items: Vec<DecompileBatchItemDto>,
    pub(crate) total: usize,
    pub(crate) offset: usize,
    pub(crate) limit: usize,
    pub(crate) next_offset: Option<usize>,
    pub(crate) truncated: bool,
    pub(crate) succeeded: usize,
    pub(crate) failed: usize,
    pub(crate) format: &'static str,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct RunGndqlParams {
    #[serde(default)]
    pub(crate) query: Option<String>,
    #[serde(default)]
    pub(crate) source: Option<String>,
    #[serde(default)]
    pub(crate) limit: Option<u64>,
}

#[derive(Debug, Serialize)]
pub(crate) struct QueryResultSetDto {
    pub(crate) columns: Vec<String>,
    pub(crate) rows: Vec<Vec<QueryAtomDto>>,
    pub(crate) row_count: usize,
}

#[derive(Debug, Serialize)]
pub(crate) struct RunGndqlResponse {
    pub(crate) columns: Vec<String>,
    pub(crate) rows: Vec<Vec<QueryAtomDto>>,
    pub(crate) row_count: usize,
    pub(crate) results: Vec<QueryResultSetDto>,
    pub(crate) isa_loaded: bool,
    pub(crate) functions_analyzed: usize,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct CweScanParams {
    #[serde(default)]
    pub(crate) limit: Option<u64>,
}

#[derive(Debug, Serialize)]
pub(crate) struct FindingItemDto {
    pub(crate) id: String,
    pub(crate) rule_id: String,
    pub(crate) cwe: Option<String>,
    pub(crate) title: String,
    pub(crate) severity: String,
    pub(crate) fidelity: String,
    pub(crate) func_addr: String,
    pub(crate) func_offset: u64,
    pub(crate) site_addr: String,
    pub(crate) site_offset: u64,
    pub(crate) message: String,
    pub(crate) evidence: Vec<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct CweScanResponse {
    pub(crate) findings: Vec<FindingItemDto>,
    pub(crate) total: usize,
    pub(crate) truncated: bool,
    pub(crate) isa_loaded: bool,
    pub(crate) functions_analyzed: usize,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct CweSarifParams {
    #[serde(default)]
    pub(crate) binary_uri: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct SetCommentParams {
    #[serde(default)]
    pub(crate) addr: Option<AddrInput>,
    #[serde(default)]
    pub(crate) text: Option<String>,
    #[serde(default)]
    pub(crate) comment: Option<String>,
    #[serde(default)]
    pub(crate) key: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct SetCommentResponse {
    pub(crate) addr: String,
    pub(crate) offset: u64,
    pub(crate) key: String,
    pub(crate) text: String,
    pub(crate) revision: u64,
    pub(crate) digest: String,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct SetSymbolParams {
    #[serde(default)]
    pub(crate) addr: Option<AddrInput>,
    #[serde(default)]
    pub(crate) name: Option<String>,
    #[serde(default)]
    pub(crate) kind: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct SetSymbolResponse {
    pub(crate) id: u64,
    pub(crate) addr: String,
    pub(crate) offset: u64,
    pub(crate) name: String,
    pub(crate) kind: String,
    pub(crate) revision: u64,
    pub(crate) digest: String,
}

// ---------------------------------------------------------------------------
// Emulator, TTD, and Wasm-JIT Bridge DTOs
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
pub(crate) struct EmuRunParams {
    #[serde(default)]
    pub(crate) hex: Option<String>,
    #[serde(default)]
    pub(crate) bytes_hex: Option<String>,
    #[serde(default)]
    pub(crate) base: Option<AddrInput>,
    #[serde(default)]
    pub(crate) entry: Option<AddrInput>,
    #[serde(default)]
    pub(crate) regs: Option<BTreeMap<String, AddrInput>>,
    #[serde(default)]
    pub(crate) record_ttd: Option<bool>,
    #[serde(default)]
    pub(crate) reset: Option<bool>,
    #[serde(default)]
    pub(crate) linux_user: Option<bool>,
    #[serde(default)]
    pub(crate) stdin_hex: Option<String>,
    #[serde(default)]
    pub(crate) max_insns: Option<u64>,
    #[serde(default)]
    pub(crate) breakpoints: Option<Vec<AddrInput>>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct EmuStepParams {
    #[serde(default)]
    pub(crate) count: Option<u64>,
    #[serde(default)]
    pub(crate) record_ttd: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct TtdSeekParams {
    #[serde(default)]
    pub(crate) action: Option<String>,
    #[serde(default)]
    pub(crate) icount: Option<u64>,
    #[serde(default)]
    pub(crate) count: Option<u64>,
    #[serde(default)]
    pub(crate) breakpoints: Option<Vec<AddrInput>>,
}

#[derive(Debug, Serialize)]
pub(crate) struct FidelityHitDto {
    pub(crate) component: String,
    pub(crate) fidelity: String,
    pub(crate) count: u64,
}

#[derive(Debug, Serialize)]
pub(crate) struct FidelitySummaryDto {
    pub(crate) hits: Vec<FidelityHitDto>,
    pub(crate) total_hits: u64,
}

#[derive(Debug, Serialize)]
pub(crate) struct EmuSummaryResponse {
    pub(crate) exit: String,
    pub(crate) pc: String,
    pub(crate) pc_offset: u64,
    pub(crate) icount: u64,
    pub(crate) min_icount: u64,
    pub(crate) max_icount: u64,
    pub(crate) ttd_active: bool,
    pub(crate) regs: BTreeMap<String, String>,
    pub(crate) stdout: String,
    pub(crate) stderr: String,
    pub(crate) exit_code: Option<i32>,
    pub(crate) fidelity: FidelitySummaryDto,
}

#[cfg(any(target_arch = "wasm32", test))]
#[derive(Debug, Serialize)]
pub(crate) struct JitSyncOutData {
    pub(crate) target_kind: u32,
    pub(crate) exit: String,
    pub(crate) exit_reason: u32,
    pub(crate) done: bool,
    pub(crate) halted: bool,
    pub(crate) insns: u64,
    pub(crate) insns_executed: u64,
    pub(crate) stepped: bool,
    pub(crate) stepped_insns: u64,
    pub(crate) icount: u64,
    pub(crate) budget_remaining: u64,
    pub(crate) pc: String,
    pub(crate) pc_lo: u32,
    pub(crate) pc_hi: u32,
    pub(crate) ctx_w0: u32,
    pub(crate) smc_epoch: u32,
    pub(crate) tlb_gen: u32,
    pub(crate) compiled_blocks: u64,
    pub(crate) exit_code: Option<i32>,
    pub(crate) stdout_len: usize,
    pub(crate) stderr_len: usize,
    pub(crate) stdout_delta: String,
    pub(crate) stderr_delta: String,
    pub(crate) error: Option<String>,
}
