//! Clean-room pure-Rust Ghidra `.sla` v4 backend implementing `SleighBackend`.

pub(crate) mod arena;
mod codec;
mod codec_io;
mod decode;
mod emit;
mod exec;
pub(crate) mod legacy_v2;
mod lut;
pub(crate) mod model;
mod parse;

use gndli_core::{Address, AddressSpaceId, DEFAULT_RAM_SPACE};
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::backend::{RawDecoded, SleighBackend};
use crate::context::{ContextFieldDef, ContextState};
use crate::error::SleighError;
use crate::hash::{CtorKey, CtorSemanticHash, hash_sla_spec_constructors};
use crate::model::{RegisterDef, SpaceDef};
use crate::sla_v4::arena::NONE_U32;
use crate::sla_v4::decode::inflate_sla_v4;
use crate::sla_v4::exec::{
    decode_instruction_with_lut, match_decision_node, matched_constructors_with_lut,
};
use crate::sla_v4::lut::RootLut16Table;
use crate::sla_v4::model::{SlaSpec, SymbolKind};

pub use decode::{MAX_SLA_UNCOMPRESSED, SLA_V4_MAGIC};
pub use lut::RootLutOffsets;

/// Wire-format tag for serialized `.sla` v4 backend blobs inside `.gisa` caches.
pub const SLA_V4_BACKEND_TAG: &str = "gndli-sla-v4-1";

/// Immutable decoded `.sla` v4 specification tables shared via [`Arc`] for `O(1)` cloning.
#[derive(Debug)]
pub struct CompiledSleighTables {
    fingerprint: [u8; 32],
    exec_only: bool,
    spec: SlaSpec,
    root_lut: Option<RootLut16Table>,
}

impl CompiledSleighTables {
    /// Returns `true` when loaded in execution-only mode (display print pieces omitted).
    #[must_use]
    pub const fn is_exec_only(&self) -> bool {
        self.exec_only
    }

    pub(crate) fn spec(&self) -> &SlaSpec {
        &self.spec
    }

    /// Returns `(context_entry_count, stage2_page_count)` for the 2-stage root LUT, if built.
    #[must_use]
    pub fn root_lut_stats(&self) -> Option<(usize, usize)> {
        self.root_lut
            .as_ref()
            .map(|lut| (lut.entry_count(), lut.stage2_page_count()))
    }

    /// Returns the instruction byte offsets indexed by each context entry of the 2-stage root LUT.
    #[must_use]
    pub fn root_lut_offsets(&self) -> Vec<RootLutOffsets> {
        self.root_lut
            .as_ref()
            .map_or_else(Vec::new, RootLut16Table::byte_offsets)
    }

    pub(crate) fn validate(&self) -> Result<(), SleighError> {
        self.spec.validate_limits()?;
        if let Some(lut) = &self.root_lut {
            let root_dec = match self.spec.symbols[self.spec.root_subtable_id as usize].kind {
                SymbolKind::Subtable { decision, .. } if decision != NONE_U32 => Some(decision),
                _ => None,
            };
            if root_dec != Some(lut.root_node) {
                return Err(SleighError::Cache(
                    "cached RootLut16Table root_node does not match root subtable decision"
                        .to_string(),
                ));
            }
            lut.validate(self.spec.arena.decisions.len())?;
        }
        Ok(())
    }

    /// Verifies that the 2-stage root LUT matches the raw root `DecisionNode` for `(bytes, ctx)`.
    #[must_use]
    pub fn verify_root_lut_at(&self, bytes: &[u8], ctx: ContextState) -> bool {
        let Some(SymbolKind::Subtable { decision, .. }) = self
            .spec
            .symbols
            .get(self.spec.root_subtable_id as usize)
            .map(|s| s.kind)
        else {
            return self.root_lut.is_none();
        };
        if decision == NONE_U32 {
            return self.root_lut.is_none();
        }
        let Some(lut) = &self.root_lut else {
            return true;
        };
        let ctx_words = exec::ctx_state_to_ghidra_words(ctx);
        let expected = match_decision_node(&self.spec.arena, decision, &ctx_words, bytes, 0);
        let via_lut = lut.lookup(&self.spec.arena, &ctx_words, bytes, 0);
        lut.root_node == decision && expected == via_lut
    }
}

/// Pure-Rust SLEIGH backend loaded directly from a precompiled Ghidra `.sla` v4 file.
#[derive(Clone)]
pub(crate) struct SlaV4Backend {
    tables: Arc<CompiledSleighTables>,
}

impl SlaV4Backend {
    /// Restores a `.sla` v4 backend directly from pre-parsed cached [`CompiledSleighTables`].
    pub(crate) fn from_tables(tables: CompiledSleighTables) -> Result<Self, SleighError> {
        tables.validate()?;
        Ok(Self {
            tables: Arc::new(tables),
        })
    }

    /// Parse and validate a `.sla` v4 binary specification from raw bytes, optionally skipping
    /// display print pieces when `exec_only` is `true`.
    pub(crate) fn from_sla_bytes_with_options(
        bytes: &[u8],
        exec_only: bool,
    ) -> Result<Self, SleighError> {
        let inflated = inflate_sla_v4(bytes)?;
        let spec = SlaSpec::parse_with_options(&inflated, exec_only)?;
        let root_lut = match spec
            .symbols
            .get(spec.root_subtable_id as usize)
            .map(|s| s.kind)
        {
            Some(SymbolKind::Subtable { decision, .. }) if decision != NONE_U32 => {
                RootLut16Table::build(&spec.arena, decision)
            }
            _ => None,
        };
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"gndli-sla-v4-fp-v1\0");
        hasher.update(SLA_V4_BACKEND_TAG.as_bytes());
        hasher.update(bytes);
        let fingerprint = *hasher.finalize().as_bytes();
        let tables = Arc::new(CompiledSleighTables {
            fingerprint,
            exec_only,
            spec,
            root_lut,
        });
        Ok(Self { tables })
    }

    /// Returns a cloned handle to the shared decoded tables (`O(1)`).
    pub(crate) fn tables(&self) -> Arc<CompiledSleighTables> {
        Arc::clone(&self.tables)
    }
}

impl SleighBackend for SlaV4Backend {
    fn backend_tag(&self) -> &'static str {
        SLA_V4_BACKEND_TAG
    }

    fn spec_fingerprint(&self) -> [u8; 32] {
        self.tables.fingerprint
    }

    fn spaces(&self) -> &[SpaceDef] {
        &self.tables.spec.spaces
    }

    fn default_space(&self) -> AddressSpaceId {
        DEFAULT_RAM_SPACE
    }

    fn registers(&self) -> &[RegisterDef] {
        &self.tables.spec.registers
    }

    fn context_fields(&self) -> &[ContextFieldDef] {
        &self.tables.spec.context_fields
    }

    fn user_ops(&self) -> &[String] {
        &self.tables.spec.user_ops
    }

    fn context_len(&self) -> usize {
        self.tables.spec.context_len
    }

    fn max_inst_len(&self) -> u8 {
        let _align = self.tables.spec.alignment;
        let _delay = self.tables.spec.max_delay;
        let _secs = self.tables.spec.num_sections;
        16
    }

    fn unique_base(&self) -> u64 {
        self.tables.spec.unique_base
    }

    fn unique_mask(&self) -> u32 {
        self.tables.spec.unique_mask
    }

    fn is_big_endian(&self) -> bool {
        self.tables.spec.big_endian
    }

    fn is_exec_only(&self) -> bool {
        self.tables.exec_only
    }

    fn sla_tables(&self) -> Option<Arc<CompiledSleighTables>> {
        Some(self.tables())
    }

    fn root_lut_stats(&self) -> Option<(usize, usize)> {
        self.tables.root_lut_stats()
    }

    fn verify_root_lut_at(&self, bytes: &[u8], ctx: ContextState) -> Option<bool> {
        Some(self.tables.verify_root_lut_at(bytes, ctx))
    }

    fn ctor_semantic_hashes(&self) -> BTreeMap<(u32, u32), CtorSemanticHash> {
        hash_sla_spec_constructors(&self.tables.spec)
    }

    fn matched_constructors(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Option<Vec<CtorKey>> {
        matched_constructors_with_lut(
            &self.tables.spec,
            self.tables.root_lut.as_ref(),
            addr,
            bytes,
            ctx,
        )
    }

    fn decode_raw(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<RawDecoded, SleighError> {
        decode_instruction_with_lut(
            &self.tables.spec,
            self.tables.root_lut.as_ref(),
            addr,
            bytes,
            ctx,
            self.tables.exec_only,
        )
    }

    fn decode_raw_exec_only(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<RawDecoded, SleighError> {
        decode_instruction_with_lut(
            &self.tables.spec,
            self.tables.root_lut.as_ref(),
            addr,
            bytes,
            ctx,
            true,
        )
    }

    fn serialize_backend(&self) -> Result<Vec<u8>, SleighError> {
        let mut out = Vec::new();
        self.tables.encode_v3(&mut out)?;
        Ok(out)
    }
}
