// SPDX-License-Identifier: MIT OR Apache-2.0
//! Streaming single-pass typed JSON encoder with Deflate-D compaction and boundary sanitization.

use std::collections::BTreeSet;
use std::fmt;

use serde::Serialize;
use serde::ser::{
    self, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
    SerializeTupleStruct, SerializeTupleVariant, Serializer,
};

use super::{OutputSanitization, sanitize_str};
use crate::error::AgentError;

/// Encode any strongly-typed `T: Serialize` directly to a JSON string in a single pass,
/// applying optional `Deflate-D` compaction (omitting `null`, `[]`, and `{}` object fields
/// while preserving positional array elements and a root `{}`) and [`OutputSanitization`]
/// without allocating an intermediate `serde_json::Value` DOM.
pub fn encode_typed_json<T: Serialize + ?Sized>(
    value: &T,
    compact: bool,
    sanitization: OutputSanitization,
) -> Result<String, AgentError> {
    let sanitize_tokens = !matches!(sanitization, OutputSanitization::Raw);
    let ser = TypedJsonSerializer {
        compact,
        sanitize_tokens,
    };
    let encoded = value
        .serialize(ser)
        .map_err(|err| AgentError::InvalidArgument(format!("JSON serialization error: {err}")))?;
    match sanitization {
        OutputSanitization::Quarantine => Ok(llm_tool::quarantine_tool_output(&encoded.json)),
        OutputSanitization::SanitizeTokens | OutputSanitization::Raw => Ok(encoded.json),
    }
}

#[derive(Clone, Debug)]
struct EncodedJson {
    json: String,
    is_empty_field: bool,
}

#[derive(Clone, Debug)]
struct EncError(String);

impl fmt::Display for EncError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EncError {}

impl ser::Error for EncError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

#[derive(Clone, Copy)]
struct TypedJsonSerializer {
    compact: bool,
    sanitize_tokens: bool,
}

impl TypedJsonSerializer {
    fn encode_string(self, s: &str) -> Result<String, EncError> {
        let cleaned = if self.sanitize_tokens {
            sanitize_str(s)
        } else {
            s.to_string()
        };
        serde_json::to_string(&cleaned).map_err(|e| EncError(e.to_string()))
    }
}

impl Serializer for TypedJsonSerializer {
    type Ok = EncodedJson;
    type Error = EncError;
    type SerializeSeq = TypedSeqSerializer;
    type SerializeTuple = TypedSeqSerializer;
    type SerializeTupleStruct = TypedSeqSerializer;
    type SerializeTupleVariant = TypedTupleVariantSerializer;
    type SerializeMap = TypedMapSerializer;
    type SerializeStruct = TypedMapSerializer;
    type SerializeStructVariant = TypedStructVariantSerializer;

    fn serialize_bool(self, v: bool) -> Result<Self::Ok, Self::Error> {
        Ok(EncodedJson {
            json: if v { "true" } else { "false" }.to_string(),
            is_empty_field: false,
        })
    }

    fn serialize_i8(self, v: i8) -> Result<Self::Ok, Self::Error> {
        Ok(EncodedJson {
            json: v.to_string(),
            is_empty_field: false,
        })
    }

    fn serialize_i16(self, v: i16) -> Result<Self::Ok, Self::Error> {
        Ok(EncodedJson {
            json: v.to_string(),
            is_empty_field: false,
        })
    }

    fn serialize_i32(self, v: i32) -> Result<Self::Ok, Self::Error> {
        Ok(EncodedJson {
            json: v.to_string(),
            is_empty_field: false,
        })
    }

    fn serialize_i64(self, v: i64) -> Result<Self::Ok, Self::Error> {
        Ok(EncodedJson {
            json: v.to_string(),
            is_empty_field: false,
        })
    }

    fn serialize_i128(self, v: i128) -> Result<Self::Ok, Self::Error> {
        Ok(EncodedJson {
            json: v.to_string(),
            is_empty_field: false,
        })
    }

    fn serialize_u8(self, v: u8) -> Result<Self::Ok, Self::Error> {
        Ok(EncodedJson {
            json: v.to_string(),
            is_empty_field: false,
        })
    }

    fn serialize_u16(self, v: u16) -> Result<Self::Ok, Self::Error> {
        Ok(EncodedJson {
            json: v.to_string(),
            is_empty_field: false,
        })
    }

    fn serialize_u32(self, v: u32) -> Result<Self::Ok, Self::Error> {
        Ok(EncodedJson {
            json: v.to_string(),
            is_empty_field: false,
        })
    }

    fn serialize_u64(self, v: u64) -> Result<Self::Ok, Self::Error> {
        Ok(EncodedJson {
            json: v.to_string(),
            is_empty_field: false,
        })
    }

    fn serialize_u128(self, v: u128) -> Result<Self::Ok, Self::Error> {
        Ok(EncodedJson {
            json: v.to_string(),
            is_empty_field: false,
        })
    }

    fn serialize_f32(self, v: f32) -> Result<Self::Ok, Self::Error> {
        let json = serde_json::to_string(&v).map_err(|e| EncError(e.to_string()))?;
        Ok(EncodedJson {
            is_empty_field: json == "null",
            json,
        })
    }

    fn serialize_f64(self, v: f64) -> Result<Self::Ok, Self::Error> {
        let json = serde_json::to_string(&v).map_err(|e| EncError(e.to_string()))?;
        Ok(EncodedJson {
            is_empty_field: json == "null",
            json,
        })
    }

    fn serialize_char(self, v: char) -> Result<Self::Ok, Self::Error> {
        let mut buf = [0u8; 4];
        self.serialize_str(v.encode_utf8(&mut buf))
    }

    fn serialize_str(self, v: &str) -> Result<Self::Ok, Self::Error> {
        Ok(EncodedJson {
            json: self.encode_string(v)?,
            is_empty_field: false,
        })
    }

    fn serialize_bytes(self, v: &[u8]) -> Result<Self::Ok, Self::Error> {
        let mut seq = self.serialize_seq(Some(v.len()))?;
        for b in v {
            SerializeSeq::serialize_element(&mut seq, b)?;
        }
        SerializeSeq::end(seq)
    }

    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Ok(EncodedJson {
            json: "null".to_string(),
            is_empty_field: true,
        })
    }

    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        self.serialize_none()
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
        self.serialize_none()
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        self.serialize_str(variant)
    }

    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        let mut map = self.serialize_map(Some(1))?;
        map.serialize_entry(variant, value)?;
        SerializeMap::end(map)
    }

    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Ok(TypedSeqSerializer {
            parent: self,
            items: Vec::with_capacity(len.unwrap_or(0)),
        })
    }

    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Ok(TypedTupleVariantSerializer {
            parent: self,
            variant,
            items: Vec::with_capacity(len),
        })
    }

    fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Ok(TypedMapSerializer {
            parent: self,
            entries: Vec::with_capacity(len.unwrap_or(0)),
            pending_key: None,
        })
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        self.serialize_map(Some(len))
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Ok(TypedStructVariantSerializer {
            parent: self,
            variant,
            inner: TypedMapSerializer {
                parent: self,
                entries: Vec::with_capacity(len),
                pending_key: None,
            },
        })
    }
}

struct TypedSeqSerializer {
    parent: TypedJsonSerializer,
    items: Vec<String>,
}

impl SerializeSeq for TypedSeqSerializer {
    type Ok = EncodedJson;
    type Error = EncError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        let enc = value.serialize(self.parent)?;
        self.items.push(enc.json);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        let is_empty = self.items.is_empty();
        let mut out = String::from("[");
        for (idx, item) in self.items.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(item);
        }
        out.push(']');
        Ok(EncodedJson {
            json: out,
            is_empty_field: is_empty,
        })
    }
}

impl SerializeTuple for TypedSeqSerializer {
    type Ok = EncodedJson;
    type Error = EncError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}

impl SerializeTupleStruct for TypedSeqSerializer {
    type Ok = EncodedJson;
    type Error = EncError;

    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}

struct TypedTupleVariantSerializer {
    parent: TypedJsonSerializer,
    variant: &'static str,
    items: Vec<String>,
}

impl SerializeTupleVariant for TypedTupleVariantSerializer {
    type Ok = EncodedJson;
    type Error = EncError;

    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        let enc = value.serialize(self.parent)?;
        self.items.push(enc.json);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        let key_json = self.parent.encode_string(self.variant)?;
        let mut out = format!("{{{key_json}:[");
        for (idx, item) in self.items.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(item);
        }
        out.push_str("]}");
        Ok(EncodedJson {
            json: out,
            is_empty_field: false,
        })
    }
}

struct TypedMapEntry {
    raw_key: String,
    value_json: String,
}

struct TypedMapSerializer {
    parent: TypedJsonSerializer,
    entries: Vec<TypedMapEntry>,
    pending_key: Option<String>,
}

impl TypedMapSerializer {
    fn push_entry(&mut self, key: String, enc: EncodedJson) {
        if self.parent.compact && enc.is_empty_field {
            return;
        }
        self.entries.push(TypedMapEntry {
            raw_key: key,
            value_json: enc.json,
        });
    }

    fn finish(self) -> Result<EncodedJson, EncError> {
        if self.entries.is_empty() {
            return Ok(EncodedJson {
                json: "{}".to_string(),
                is_empty_field: true,
            });
        }
        let mut used_keys: BTreeSet<String> = BTreeSet::new();
        let mut clean_entries: Vec<(String, String)> = Vec::with_capacity(self.entries.len());
        let mut renamed: Vec<(String, String)> = Vec::new();
        for entry in self.entries {
            let clean = if self.parent.sanitize_tokens {
                sanitize_str(&entry.raw_key)
            } else {
                entry.raw_key.clone()
            };
            if clean == entry.raw_key {
                let _ins = used_keys.insert(clean.clone());
                clean_entries.push((clean, entry.value_json));
            } else {
                renamed.push((clean, entry.value_json));
            }
        }
        for (base, val_json) in renamed {
            let final_key = if used_keys.insert(base.clone()) {
                base
            } else {
                let mut suffix = 1u64;
                loop {
                    let cand = format!("{base}#{suffix}");
                    if used_keys.insert(cand.clone()) {
                        break cand;
                    }
                    suffix = suffix.saturating_add(1);
                }
            };
            clean_entries.push((final_key, val_json));
        }

        let mut out = String::from("{");
        for (idx, (k, v_json)) in clean_entries.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let k_json = serde_json::to_string(k).map_err(|e| EncError(e.to_string()))?;
            out.push_str(&k_json);
            out.push(':');
            out.push_str(v_json);
        }
        out.push('}');
        Ok(EncodedJson {
            json: out,
            is_empty_field: false,
        })
    }
}

struct MapKeyExtractor;

impl Serializer for MapKeyExtractor {
    type Ok = String;
    type Error = EncError;
    type SerializeSeq = ser::Impossible<String, EncError>;
    type SerializeTuple = ser::Impossible<String, EncError>;
    type SerializeTupleStruct = ser::Impossible<String, EncError>;
    type SerializeTupleVariant = ser::Impossible<String, EncError>;
    type SerializeMap = ser::Impossible<String, EncError>;
    type SerializeStruct = ser::Impossible<String, EncError>;
    type SerializeStructVariant = ser::Impossible<String, EncError>;

    fn serialize_bool(self, v: bool) -> Result<String, EncError> {
        Ok(v.to_string())
    }
    fn serialize_i8(self, v: i8) -> Result<String, EncError> {
        Ok(v.to_string())
    }
    fn serialize_i16(self, v: i16) -> Result<String, EncError> {
        Ok(v.to_string())
    }
    fn serialize_i32(self, v: i32) -> Result<String, EncError> {
        Ok(v.to_string())
    }
    fn serialize_i64(self, v: i64) -> Result<String, EncError> {
        Ok(v.to_string())
    }
    fn serialize_u8(self, v: u8) -> Result<String, EncError> {
        Ok(v.to_string())
    }
    fn serialize_u16(self, v: u16) -> Result<String, EncError> {
        Ok(v.to_string())
    }
    fn serialize_u32(self, v: u32) -> Result<String, EncError> {
        Ok(v.to_string())
    }
    fn serialize_u64(self, v: u64) -> Result<String, EncError> {
        Ok(v.to_string())
    }
    fn serialize_f32(self, _v: f32) -> Result<String, EncError> {
        Err(EncError(
            "JSON map key must be string or integer".to_string(),
        ))
    }
    fn serialize_f64(self, _v: f64) -> Result<String, EncError> {
        Err(EncError(
            "JSON map key must be string or integer".to_string(),
        ))
    }
    fn serialize_char(self, v: char) -> Result<String, EncError> {
        Ok(v.to_string())
    }
    fn serialize_str(self, v: &str) -> Result<String, EncError> {
        Ok(v.to_string())
    }
    fn serialize_bytes(self, _v: &[u8]) -> Result<String, EncError> {
        Err(EncError("JSON map key must be string".to_string()))
    }
    fn serialize_none(self) -> Result<String, EncError> {
        Err(EncError("JSON map key must not be null".to_string()))
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<String, EncError> {
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<String, EncError> {
        Err(EncError("JSON map key must not be unit".to_string()))
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<String, EncError> {
        Err(EncError("JSON map key must not be unit struct".to_string()))
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<String, EncError> {
        Ok(variant.to_string())
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<String, EncError> {
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<String, EncError> {
        Err(EncError("JSON map key must be string".to_string()))
    }
    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, EncError> {
        Err(EncError("JSON map key must be string".to_string()))
    }
    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, EncError> {
        Err(EncError("JSON map key must be string".to_string()))
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, EncError> {
        Err(EncError("JSON map key must be string".to_string()))
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, EncError> {
        Err(EncError("JSON map key must be string".to_string()))
    }
    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, EncError> {
        Err(EncError("JSON map key must be string".to_string()))
    }
    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, EncError> {
        Err(EncError("JSON map key must be string".to_string()))
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, EncError> {
        Err(EncError("JSON map key must be string".to_string()))
    }
}

impl SerializeMap for TypedMapSerializer {
    type Ok = EncodedJson;
    type Error = EncError;

    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
        self.pending_key = Some(key.serialize(MapKeyExtractor)?);
        Ok(())
    }

    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        let key = self
            .pending_key
            .take()
            .ok_or_else(|| EncError("serialize_value called before serialize_key".to_string()))?;
        let enc = value.serialize(self.parent)?;
        self.push_entry(key, enc);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        self.finish()
    }
}

impl SerializeStruct for TypedMapSerializer {
    type Ok = EncodedJson;
    type Error = EncError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        let enc = value.serialize(self.parent)?;
        self.push_entry(key.to_string(), enc);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        self.finish()
    }
}

struct TypedStructVariantSerializer {
    parent: TypedJsonSerializer,
    variant: &'static str,
    inner: TypedMapSerializer,
}

impl SerializeStructVariant for TypedStructVariantSerializer {
    type Ok = EncodedJson;
    type Error = EncError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        SerializeStruct::serialize_field(&mut self.inner, key, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        let body = self.inner.finish()?;
        let key_json = self.parent.encode_string(self.variant)?;
        Ok(EncodedJson {
            json: format!("{{{key_json}:{}}}", body.json),
            is_empty_field: false,
        })
    }
}
