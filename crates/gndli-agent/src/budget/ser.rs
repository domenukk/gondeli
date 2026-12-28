// SPDX-License-Identifier: MIT OR Apache-2.0
//! Typed `serde::Serializer` producing [`BudgetNode`] trees for slow-path budget truncation.

use std::collections::BTreeSet;
use std::fmt;

use serde::Serialize;
use serde::ser::{
    self, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
    SerializeTupleStruct, SerializeTupleVariant, Serializer,
};

use super::BudgetNode;
use crate::error::AgentError;
use crate::sanitize::sanitize_str;

/// Serialize any `T: Serialize` into a [`BudgetNode`] tree on the slow truncation path.
pub(super) fn serialize_to_budget_node<T: Serialize + ?Sized>(
    value: &T,
    compact: bool,
    sanitize_tokens: bool,
) -> Result<BudgetNode, AgentError> {
    value
        .serialize(BudgetNodeSerializer {
            compact,
            sanitize_tokens,
        })
        .map_err(|err| AgentError::InvalidArgument(format!("budget serialization error: {err}")))
}

#[derive(Clone, Debug)]
struct NodeSerError(String);

impl fmt::Display for NodeSerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NodeSerError {}

impl ser::Error for NodeSerError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

#[derive(Clone, Copy)]
struct BudgetNodeSerializer {
    compact: bool,
    sanitize_tokens: bool,
}

impl BudgetNodeSerializer {
    fn clean_str(self, s: &str) -> String {
        if self.sanitize_tokens {
            sanitize_str(s)
        } else {
            s.to_string()
        }
    }
}

impl Serializer for BudgetNodeSerializer {
    type Ok = BudgetNode;
    type Error = NodeSerError;
    type SerializeSeq = NodeSeqSerializer;
    type SerializeTuple = NodeSeqSerializer;
    type SerializeTupleStruct = NodeSeqSerializer;
    type SerializeTupleVariant = NodeTupleVariantSerializer;
    type SerializeMap = NodeMapSerializer;
    type SerializeStruct = NodeMapSerializer;
    type SerializeStructVariant = NodeStructVariantSerializer;

    fn serialize_bool(self, v: bool) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Bool(v))
    }
    fn serialize_i8(self, v: i8) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Number(v.to_string()))
    }
    fn serialize_i16(self, v: i16) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Number(v.to_string()))
    }
    fn serialize_i32(self, v: i32) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Number(v.to_string()))
    }
    fn serialize_i64(self, v: i64) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Number(v.to_string()))
    }
    fn serialize_i128(self, v: i128) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Number(v.to_string()))
    }
    fn serialize_u8(self, v: u8) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Number(v.to_string()))
    }
    fn serialize_u16(self, v: u16) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Number(v.to_string()))
    }
    fn serialize_u32(self, v: u32) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Number(v.to_string()))
    }
    fn serialize_u64(self, v: u64) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Number(v.to_string()))
    }
    fn serialize_u128(self, v: u128) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Number(v.to_string()))
    }
    fn serialize_f32(self, v: f32) -> Result<Self::Ok, Self::Error> {
        if v.is_finite() {
            Ok(BudgetNode::Number(v.to_string()))
        } else {
            Ok(BudgetNode::Null)
        }
    }
    fn serialize_f64(self, v: f64) -> Result<Self::Ok, Self::Error> {
        if v.is_finite() {
            Ok(BudgetNode::Number(v.to_string()))
        } else {
            Ok(BudgetNode::Null)
        }
    }
    fn serialize_char(self, v: char) -> Result<Self::Ok, Self::Error> {
        let mut buf = [0u8; 4];
        Ok(BudgetNode::Str(self.clean_str(v.encode_utf8(&mut buf))))
    }
    fn serialize_str(self, v: &str) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Str(self.clean_str(v)))
    }
    fn serialize_bytes(self, v: &[u8]) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Array(
            v.iter()
                .map(|b| BudgetNode::Number(b.to_string()))
                .collect(),
        ))
    }
    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Null)
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Null)
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Null)
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _idx: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Str(self.clean_str(variant)))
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
        _idx: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        let mut map = self.serialize_map(Some(1))?;
        map.serialize_entry(variant, value)?;
        SerializeMap::end(map)
    }
    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Ok(NodeSeqSerializer {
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
        _idx: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Ok(NodeTupleVariantSerializer {
            parent: self,
            variant,
            items: Vec::with_capacity(len),
        })
    }
    fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Ok(NodeMapSerializer {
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
        _idx: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Ok(NodeStructVariantSerializer {
            parent: self,
            variant,
            inner: NodeMapSerializer {
                parent: self,
                entries: Vec::with_capacity(len),
                pending_key: None,
            },
        })
    }
}

struct NodeSeqSerializer {
    parent: BudgetNodeSerializer,
    items: Vec<BudgetNode>,
}

impl SerializeSeq for NodeSeqSerializer {
    type Ok = BudgetNode;
    type Error = NodeSerError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.items.push(value.serialize(self.parent)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Array(self.items))
    }
}

impl SerializeTuple for NodeSeqSerializer {
    type Ok = BudgetNode;
    type Error = NodeSerError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}

impl SerializeTupleStruct for NodeSeqSerializer {
    type Ok = BudgetNode;
    type Error = NodeSerError;

    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}

struct NodeTupleVariantSerializer {
    parent: BudgetNodeSerializer,
    variant: &'static str,
    items: Vec<BudgetNode>,
}

impl SerializeTupleVariant for NodeTupleVariantSerializer {
    type Ok = BudgetNode;
    type Error = NodeSerError;

    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.items.push(value.serialize(self.parent)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Object(vec![(
            self.parent.clean_str(self.variant),
            BudgetNode::Array(self.items),
        )]))
    }
}

struct NodeMapSerializer {
    parent: BudgetNodeSerializer,
    entries: Vec<(String, BudgetNode)>,
    pending_key: Option<String>,
}

impl NodeMapSerializer {
    fn push_entry(&mut self, key: String, val: BudgetNode) {
        if self.parent.compact && val.is_empty_field() {
            return;
        }
        self.entries.push((key, val));
    }

    fn finish(self) -> BudgetNode {
        let mut used: BTreeSet<String> = BTreeSet::new();
        let mut clean_entries: Vec<(String, BudgetNode)> = Vec::with_capacity(self.entries.len());
        let mut renamed: Vec<(String, BudgetNode)> = Vec::new();
        for (raw_key, val) in self.entries {
            let clean = self.parent.clean_str(&raw_key);
            if clean == raw_key {
                let _ins = used.insert(clean.clone());
                clean_entries.push((clean, val));
            } else {
                renamed.push((clean, val));
            }
        }
        for (base, val) in renamed {
            let final_key = if used.insert(base.clone()) {
                base
            } else {
                let mut suffix = 1u64;
                loop {
                    let cand = format!("{base}#{suffix}");
                    if used.insert(cand.clone()) {
                        break cand;
                    }
                    suffix = suffix.saturating_add(1);
                }
            };
            clean_entries.push((final_key, val));
        }
        BudgetNode::Object(clean_entries)
    }
}

struct NodeKeySerializer;

impl Serializer for NodeKeySerializer {
    type Ok = String;
    type Error = NodeSerError;
    type SerializeSeq = ser::Impossible<String, NodeSerError>;
    type SerializeTuple = ser::Impossible<String, NodeSerError>;
    type SerializeTupleStruct = ser::Impossible<String, NodeSerError>;
    type SerializeTupleVariant = ser::Impossible<String, NodeSerError>;
    type SerializeMap = ser::Impossible<String, NodeSerError>;
    type SerializeStruct = ser::Impossible<String, NodeSerError>;
    type SerializeStructVariant = ser::Impossible<String, NodeSerError>;

    fn serialize_bool(self, v: bool) -> Result<String, NodeSerError> {
        Ok(v.to_string())
    }
    fn serialize_i8(self, v: i8) -> Result<String, NodeSerError> {
        Ok(v.to_string())
    }
    fn serialize_i16(self, v: i16) -> Result<String, NodeSerError> {
        Ok(v.to_string())
    }
    fn serialize_i32(self, v: i32) -> Result<String, NodeSerError> {
        Ok(v.to_string())
    }
    fn serialize_i64(self, v: i64) -> Result<String, NodeSerError> {
        Ok(v.to_string())
    }
    fn serialize_u8(self, v: u8) -> Result<String, NodeSerError> {
        Ok(v.to_string())
    }
    fn serialize_u16(self, v: u16) -> Result<String, NodeSerError> {
        Ok(v.to_string())
    }
    fn serialize_u32(self, v: u32) -> Result<String, NodeSerError> {
        Ok(v.to_string())
    }
    fn serialize_u64(self, v: u64) -> Result<String, NodeSerError> {
        Ok(v.to_string())
    }
    fn serialize_f32(self, _v: f32) -> Result<String, NodeSerError> {
        Err(NodeSerError("map key must be string or int".to_string()))
    }
    fn serialize_f64(self, _v: f64) -> Result<String, NodeSerError> {
        Err(NodeSerError("map key must be string or int".to_string()))
    }
    fn serialize_char(self, v: char) -> Result<String, NodeSerError> {
        Ok(v.to_string())
    }
    fn serialize_str(self, v: &str) -> Result<String, NodeSerError> {
        Ok(v.to_string())
    }
    fn serialize_bytes(self, _v: &[u8]) -> Result<String, NodeSerError> {
        Err(NodeSerError("map key must be string".to_string()))
    }
    fn serialize_none(self) -> Result<String, NodeSerError> {
        Err(NodeSerError("map key must not be null".to_string()))
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<String, NodeSerError> {
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<String, NodeSerError> {
        Err(NodeSerError("map key must not be unit".to_string()))
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<String, NodeSerError> {
        Err(NodeSerError("map key must not be unit".to_string()))
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _idx: u32,
        variant: &'static str,
    ) -> Result<String, NodeSerError> {
        Ok(variant.to_string())
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<String, NodeSerError> {
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<String, NodeSerError> {
        Err(NodeSerError("map key must be string".to_string()))
    }
    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, NodeSerError> {
        Err(NodeSerError("map key must be string".to_string()))
    }
    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, NodeSerError> {
        Err(NodeSerError("map key must be string".to_string()))
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, NodeSerError> {
        Err(NodeSerError("map key must be string".to_string()))
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, NodeSerError> {
        Err(NodeSerError("map key must be string".to_string()))
    }
    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, NodeSerError> {
        Err(NodeSerError("map key must be string".to_string()))
    }
    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, NodeSerError> {
        Err(NodeSerError("map key must be string".to_string()))
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, NodeSerError> {
        Err(NodeSerError("map key must be string".to_string()))
    }
}

impl SerializeMap for NodeMapSerializer {
    type Ok = BudgetNode;
    type Error = NodeSerError;

    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
        self.pending_key = Some(key.serialize(NodeKeySerializer)?);
        Ok(())
    }

    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        let key = self
            .pending_key
            .take()
            .ok_or_else(|| NodeSerError("serialize_value before serialize_key".to_string()))?;
        let val = value.serialize(self.parent)?;
        self.push_entry(key, val);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(self.finish())
    }
}

impl SerializeStruct for NodeMapSerializer {
    type Ok = BudgetNode;
    type Error = NodeSerError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        let val = value.serialize(self.parent)?;
        self.push_entry(key.to_string(), val);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(self.finish())
    }
}

struct NodeStructVariantSerializer {
    parent: BudgetNodeSerializer,
    variant: &'static str,
    inner: NodeMapSerializer,
}

impl SerializeStructVariant for NodeStructVariantSerializer {
    type Ok = BudgetNode;
    type Error = NodeSerError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        SerializeStruct::serialize_field(&mut self.inner, key, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(BudgetNode::Object(vec![(
            self.parent.clean_str(self.variant),
            self.inner.finish(),
        )]))
    }
}
