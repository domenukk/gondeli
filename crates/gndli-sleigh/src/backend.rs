//! Public [`Decoder`] trait and private `SleighBackend` abstraction.

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId};

use crate::context::{ContextFieldDef, ContextState};
use crate::error::SleighError;
use crate::hash::{CtorKey, CtorSemanticHash};
use crate::isa::IsaInfo;
use crate::model::{DecodedInst, PcodeInst, RegisterDef, SpaceDef};
use crate::sla_v4::CompiledSleighTables;

/// Raw per-instruction context commit emitted by `globalset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RawContextEffect {
    /// Target byte offset in the instruction's address space.
    pub target_offset: u64,
    /// Bitmask of the committed context field.
    pub mask: ContextState,
    /// Committed value placed at the field's bit positions.
    pub value: ContextState,
}

/// Raw decoded instruction returned by a [`SleighBackend`] prior to invariant
/// checking and `noflow` context normalization inside `CompiledIsa::decode`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RawDecoded {
    pub len: u8,
    pub delay_slot_bytes: u8,
    pub mnemonic: String,
    pub operands_text: String,
    pub ops: Vec<PcodeInst>,
    pub context_effects: Vec<RawContextEffect>,
}

/// Private backend trait hiding `wazabin-sleigh` (or future `.sla` v4 / fallback
/// backends) so zero third-party types leak outside `gndli-sleigh`.
pub(crate) trait SleighBackend: Send + Sync {
    /// Stable identifier identifying the backend and its wire format.
    fn backend_tag(&self) -> &'static str;

    /// Deterministic content fingerprint of the compiled specification itself.
    fn spec_fingerprint(&self) -> [u8; 32];

    /// Declared address spaces in stable ID order.
    fn spaces(&self) -> &[SpaceDef];

    /// Default code/data address space identifier.
    fn default_space(&self) -> AddressSpaceId;

    /// Declared registers (not required to be sorted; `CompiledIsa` builds `RegisterMap`).
    fn registers(&self) -> &[RegisterDef];

    /// Declared context register bitfields in stable deterministic order.
    fn context_fields(&self) -> &[ContextFieldDef];

    /// Declared `define pcodeop` names indexed by `UserOpId.0`.
    fn user_ops(&self) -> &[String];

    /// Declared context register width in bytes (`<= 16`).
    fn context_len(&self) -> usize;

    /// Conservative maximum single-instruction fetch length in bytes.
    fn max_inst_len(&self) -> u8;

    /// Base offset reserved for `unique` temporaries.
    fn unique_base(&self) -> u64;

    /// Bitmask applied to `unique` offsets for VLIW packet isolation (`0` for Wave 1 ISAs).
    fn unique_mask(&self) -> u32;

    /// Whether the backend detected big-endian default encoding.
    fn is_big_endian(&self) -> bool;

    /// Whether the backend skips display-piece construction and formatting.
    fn is_exec_only(&self) -> bool {
        false
    }

    /// Returns the shared decoded `.sla` v4 table handle when backed by `.sla` v4.
    fn sla_tables(&self) -> Option<Arc<CompiledSleighTables>> {
        None
    }

    /// Optional `(context_entries, stage2_pages)` statistics for an accelerated root LUT.
    fn root_lut_stats(&self) -> Option<(usize, usize)> {
        None
    }

    /// Optional check asserting that any accelerated root LUT matches raw decision-tree dispatch.
    fn verify_root_lut_at(&self, _bytes: &[u8], _ctx: ContextState) -> Option<bool> {
        None
    }

    /// Per-constructor semantic BLAKE3 hashes keyed by `(table_id, ctor_idx)`.
    fn ctor_semantic_hashes(&self) -> BTreeMap<(u32, u32), CtorSemanticHash> {
        BTreeMap::new()
    }

    /// Returns the ordered list of constructors matched while decoding one instruction at `addr`
    /// (root first, then operand subtables and any delay slots), or `None` if unsupported or
    /// decoding fails.
    fn matched_constructors(
        &self,
        _addr: Address,
        _bytes: &[u8],
        _ctx: ContextState,
    ) -> Option<Vec<CtorKey>> {
        None
    }

    /// Decodes a single instruction purely without mutating backend state.
    fn decode_raw(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<RawDecoded, SleighError>;

    /// Decodes a single instruction skipping display-string formatting when the backend supports
    /// per-call `exec_only` suppression (default delegates to [`Self::decode_raw`]).
    fn decode_raw_exec_only(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<RawDecoded, SleighError> {
        self.decode_raw(addr, bytes, ctx)
    }

    /// Serializes the backend's compiled representation into bytes for caching.
    fn serialize_backend(&self) -> Result<Vec<u8>, SleighError>;
}

/// Pure, thread-safe, deterministic instruction decoder interface (`CONTRACT_W1` §3.2).
pub trait Decoder: Send + Sync {
    /// Decodes one instruction at `addr` from `bytes` under decode mode `ctx`.
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError>;

    /// Returns the 256-bit digest uniquely identifying the compiled spec, metadata,
    /// and attached `SystemOverlaySpec`.
    fn spec_digest(&self) -> [u8; 32];

    /// Returns static architectural metadata for this decoder.
    fn isa_info(&self) -> &IsaInfo;
}
