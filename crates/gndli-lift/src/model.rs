//! Core data structures for lifted instructions, basic blocks, CFG recovery, and diagnostics.

use core::fmt;
use std::collections::BTreeMap;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, AddressSpaceKind, BlockId, FastMap, FastSet, new_fast_map,
    new_fast_set,
};
use gndli_sleigh::{ContextState, DecodedInst, IsaInfo, PcodeOp};
use serde::{Deserialize, Serialize};

use crate::error::LiftError;
use crate::flow::inst_has_external_transfer;

/// Maximum initial capacity pre-allocated when deserializing `LiftedFunction::blocks`.
const INITIAL_BLOCKS_CAP: usize = 4_096;

/// Canonical cache key for a single lifted instruction (`CONTRACT_W1` §4.1).
///
/// Embedding `spec_digest`, `addr`, `context`, `bytes_len`, and `bytes_hash`
/// guarantees automatic invalidation on self-modifying code and specification upgrades.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LiftKey {
    /// 256-bit BLAKE3 digest of the compiled ISA specification and overlay.
    pub spec_digest: [u8; 32],
    /// Qualified guest instruction address.
    pub addr: Address,
    /// Decoder context state under which the instruction was decoded.
    pub context: ContextState,
    /// Exact encoded byte length covered by `bytes_hash` (`decoded.len + decoded.delay_slot_bytes`,
    /// or the available mapped prefix when a delay slot is truncated).
    pub bytes_len: u8,
    /// BLAKE3 digest of the `bytes_len` raw guest instruction bytes at `addr`.
    pub bytes_hash: [u8; 32],
}

/// Content-addressed lifted instruction pairing its [`LiftKey`] with its [`DecodedInst`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiftedInst {
    /// Content-addressed verification key for this decoded instruction.
    pub key: LiftKey,
    /// Decoded guest instruction and lowered flat P-Code.
    pub decoded: DecodedInst,
}

impl LiftedInst {
    /// Construct a [`LiftedInst`] by hashing the instruction's bytes (including any mapped
    /// `delay_slot_bytes`) with BLAKE3 so patching a delay slot invalidates cached lifts.
    ///
    /// Returns [`LiftError::InvalidCfg`] if `decoded.len == 0`, `raw_bytes` is shorter than
    /// `decoded.len`, or `decoded.len + decoded.delay_slot_bytes` overflows `u8`.
    pub fn from_decoded(
        spec_digest: [u8; 32],
        context: ContextState,
        raw_bytes: &[u8],
        decoded: DecodedInst,
    ) -> Result<Self, LiftError> {
        let len = usize::from(decoded.len);
        if len == 0 {
            return Err(LiftError::InvalidCfg {
                block: BlockId(0),
                detail: format!("decoded instruction at {} has len == 0", decoded.addr),
            });
        }
        if raw_bytes.len() < len {
            return Err(LiftError::InvalidCfg {
                block: BlockId(0),
                detail: format!(
                    "decoded instruction at {} claims len {len}, but only {} byte(s) are available",
                    decoded.addr,
                    raw_bytes.len()
                ),
            });
        }
        let full_span = decoded
            .len
            .checked_add(decoded.delay_slot_bytes)
            .ok_or_else(|| LiftError::InvalidCfg {
                block: BlockId(0),
                detail: format!(
                    "decoded instruction at {} len {} + delay_slot_bytes {} overflows u8",
                    decoded.addr, decoded.len, decoded.delay_slot_bytes
                ),
            })?;
        let hashed_len = usize::from(full_span).min(raw_bytes.len());
        let bytes_len = hashed_len as u8;
        let bytes_hash = *blake3::hash(&raw_bytes[..hashed_len]).as_bytes();
        let key = LiftKey {
            spec_digest,
            addr: decoded.addr,
            context,
            bytes_len,
            bytes_hash,
        };
        Ok(Self { key, decoded })
    }

    /// Return the total byte span covered by this instruction including any delay slot.
    pub const fn total_bytes(&self) -> u64 {
        (self.decoded.len as u64) + (self.decoded.delay_slot_bytes as u64)
    }

    /// Return the exclusive end offset of this instruction (including any delay slot),
    /// returning [`LiftError::AddressOverflow`] on `u64` overflow.
    pub fn end_offset(&self) -> Result<u64, LiftError> {
        let delta = self.total_bytes();
        self.decoded
            .addr
            .offset
            .checked_add(delta)
            .ok_or(LiftError::AddressOverflow {
                addr: self.decoded.addr,
                delta,
            })
    }
}

/// Semantic classification of a control-flow edge leaving a [`BasicBlock`] (`CONTRACT_W1` §4.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CfgEdgeKind {
    /// Sequential fall-through to the immediately following instruction or split block.
    Fallthrough,
    /// Unconditional direct branch/jump.
    Branch,
    /// Taken branch of a conditional jump.
    CondTrue,
    /// Not-taken (fall-through) branch of a conditional jump.
    CondFalse,
    /// Direct subroutine call.
    Call,
    /// Return continuation immediately following a call instruction.
    CallFallthrough,
    /// Return from subroutine.
    Return,
    /// Indirect branch or call (with `target: None` when unresolved).
    Indirect,
    /// Asynchronous or synchronous exception edge.
    Exception,
    /// Explicit non-returning trap instruction (e.g., `ud2`, `ebreak`, `trap`).
    Trap,
}

impl CfgEdgeKind {
    /// Return a stable numeric tag (`0..=9`) for deterministic hashing and FID digests.
    #[must_use]
    pub const fn tag(self) -> u16 {
        match self {
            Self::Fallthrough => 0,
            Self::Branch => 1,
            Self::CondTrue => 2,
            Self::CondFalse => 3,
            Self::Call => 4,
            Self::CallFallthrough => 5,
            Self::Return => 6,
            Self::Indirect => 7,
            Self::Exception => 8,
            Self::Trap => 9,
        }
    }

    /// Return `true` if edges of this kind must carry a concrete `target: Some(_)`.
    #[must_use]
    pub const fn requires_target(self) -> bool {
        matches!(
            self,
            Self::Fallthrough
                | Self::Branch
                | Self::CondTrue
                | Self::CondFalse
                | Self::Call
                | Self::CallFallthrough
        )
    }
}

impl fmt::Display for CfgEdgeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Fallthrough => "fallthrough",
            Self::Branch => "branch",
            Self::CondTrue => "cond_true",
            Self::CondFalse => "cond_false",
            Self::Call => "call",
            Self::CallFallthrough => "call_fallthrough",
            Self::Return => "return",
            Self::Indirect => "indirect",
            Self::Exception => "exception",
            Self::Trap => "trap",
        };
        f.write_str(label)
    }
}

/// Directed control-flow edge emitted at the end of a [`BasicBlock`] (`CONTRACT_W1` §4.2).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CfgEdge {
    /// Semantic kind of the edge.
    pub kind: CfgEdgeKind,
    /// Destination address (`None` for unresolved indirect flow, returns, or traps).
    pub target: Option<Address>,
    /// Decoder context state at `target`, when known.
    pub target_context: Option<ContextState>,
}

/// Contiguous sequence of lifted instructions with a single entry and terminal exit edges
/// (`CONTRACT_W1` §4.2).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BasicBlock {
    /// Deterministic block identifier unique within its [`LiftedFunction`].
    pub id: BlockId,
    /// Half-open byte range `[start, end)` spanning all instructions (and any trailing delay slot).
    pub range: AddrRange,
    /// Non-empty contiguous sequence of lifted instructions.
    pub insts: Vec<LiftedInst>,
    /// Outgoing control-flow edges from the final instruction of this block.
    pub edges: Vec<CfgEdge>,
}

/// Context-qualified key uniquely identifying a [`BasicBlock`] within a [`LiftedFunction`].
///
/// Including [`ContextState`] keeps dual-context blocks at the same address (such as ARM
/// `TMode=0` and Thumb `TMode=1`) strictly separate.
pub type BlockKey = (Address, ContextState);

/// Category of non-fatal diagnostic emitted during CFG lifting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LiftDiagnosticKind {
    /// Control flow targeted an unmapped or non-zero-filled uninitialized address.
    UnmappedTarget,
    /// Decoder failed to decode an instruction at the target address.
    DecodeError,
    /// Instruction executed a `CALLOTHER` userop with `ExecutionFidelity::Unmodeled`.
    UnmodeledUserOp,
    /// Instruction performs unresolved indirect control flow (`BranchInd` or `CallInd`).
    IndirectFlow,
    /// Control flow targeted a byte offset strictly inside an existing decoded instruction.
    OverlappingInstruction,
    /// Function recovery reached [`LiftConfig::max_blocks`].
    MaxBlocksReached,
    /// Function recovery reached [`LiftConfig::max_total_insns`].
    MaxInsnsReached,
    /// Instruction delay slot extended past mapped memory or overflowed `u64`.
    TruncatedDelaySlot,
    /// Conflicting decoder context commits or paints targeted the same address.
    ContextConflict,
}

impl fmt::Display for LiftDiagnosticKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::UnmappedTarget => "unmapped_target",
            Self::DecodeError => "decode_error",
            Self::UnmodeledUserOp => "unmodeled_user_op",
            Self::IndirectFlow => "indirect_flow",
            Self::OverlappingInstruction => "overlapping_instruction",
            Self::MaxBlocksReached => "max_blocks_reached",
            Self::MaxInsnsReached => "max_insns_reached",
            Self::TruncatedDelaySlot => "truncated_delay_slot",
            Self::ContextConflict => "context_conflict",
        };
        f.write_str(label)
    }
}

/// Structured, non-silent diagnostic emitted while lifting a function.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LiftDiagnostic {
    /// Diagnostic category.
    pub kind: LiftDiagnosticKind,
    /// Address associated with the diagnostic.
    pub addr: Address,
    /// Human-readable explanation.
    pub message: String,
}

impl LiftDiagnostic {
    /// Create a new [`LiftDiagnostic`].
    #[must_use]
    pub fn new(kind: LiftDiagnosticKind, addr: Address, message: impl Into<String>) -> Self {
        Self {
            kind,
            addr,
            message: message.into(),
        }
    }
}

impl fmt::Display for LiftDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}: {}", self.kind, self.addr, self.message)
    }
}

mod blocks_serde {
    use core::fmt;
    use std::collections::BTreeMap;

    use serde::de::{SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};

    use super::{BasicBlock, BlockKey, INITIAL_BLOCKS_CAP};

    pub fn serialize<S: Serializer>(
        blocks: &BTreeMap<BlockKey, BasicBlock>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(blocks.iter())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<BlockKey, BasicBlock>, D::Error> {
        struct BlocksVisitor;

        impl<'de> Visitor<'de> for BlocksVisitor {
            type Value = BTreeMap<BlockKey, BasicBlock>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a sequence of (BlockKey, BasicBlock) entries")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let cap = seq.size_hint().unwrap_or(0).min(INITIAL_BLOCKS_CAP);
                let mut pairs = Vec::with_capacity(cap);
                while let Some(pair) = seq.next_element::<(BlockKey, BasicBlock)>()? {
                    pairs.push(pair);
                }
                let mut map = BTreeMap::new();
                for (key, block) in pairs {
                    if map.insert(key, block).is_some() {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate block key at {}",
                            key.0
                        )));
                    }
                }
                Ok(map)
            }
        }

        deserializer.deserialize_seq(BlocksVisitor)
    }
}

/// Recovered intra-procedural (or call-following) control-flow graph for a single function.
///
/// `blocks` serializes as a canonically sorted sequence of `(BlockKey, BasicBlock)` pairs so
/// both binary (`postcard`) and text (`serde_json`) formats roundtrip without non-string map keys.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiftedFunction {
    /// Normalized entry address of the function.
    pub entry: Address,
    /// Decoder context state at `entry`.
    pub entry_context: ContextState,
    /// Recovered basic blocks keyed deterministically by `(entry_addr, entry_context)`.
    #[serde(with = "blocks_serde")]
    pub blocks: BTreeMap<BlockKey, BasicBlock>,
    /// Diagnostics emitted during lifting, in deterministic discovery order.
    pub diagnostics: Vec<LiftDiagnostic>,
}

impl LiftedFunction {
    /// Validate all `CONTRACT_W1` §4.2 CFG invariants using each instruction's own address space
    /// to classify external vs. intra-instruction branches.
    pub fn validate(&self) -> Result<(), LiftError> {
        self.validate_inner(None)
    }

    /// Validate all `CONTRACT_W1` §4.2 CFG invariants using full [`IsaInfo`] space metadata
    /// (also detecting cross-space branches such as Harvard code/ROM transfers).
    pub fn validate_with_isa(&self, isa: &IsaInfo) -> Result<(), LiftError> {
        self.validate_inner(Some(isa))
    }

    fn validate_inner(&self, isa: Option<&IsaInfo>) -> Result<(), LiftError> {
        let mut seen_ids: FastSet<BlockId> = new_fast_set();
        let mut inst_owner: FastMap<BlockKey, (BlockKey, usize)> = new_fast_map();
        let inferred_const = if isa.is_none() {
            infer_const_space(&self.blocks)
        } else {
            None
        };
        let capped = self
            .diagnostics
            .iter()
            .any(|d| d.kind == LiftDiagnosticKind::MaxBlocksReached);

        for (key, block) in &self.blocks {
            if !seen_ids.insert(block.id) {
                return Err(LiftError::InvalidCfg {
                    block: block.id,
                    detail: format!("duplicate BlockId {}", block.id),
                });
            }
            block
                .range
                .validate()
                .map_err(|err| LiftError::InvalidCfg {
                    block: block.id,
                    detail: format!("invalid block range: {err}"),
                })?;
            let Some(first) = block.insts.first() else {
                return Err(LiftError::InvalidCfg {
                    block: block.id,
                    detail: "basic block contains zero instructions".to_string(),
                });
            };
            if first.decoded.addr != key.0 || first.key.context != key.1 {
                return Err(LiftError::InvalidCfg {
                    block: block.id,
                    detail: format!(
                        "block key ({}, {:?}) does not match first instruction ({}, {:?})",
                        key.0, key.1, first.decoded.addr, first.key.context
                    ),
                });
            }
            if block.range.start != first.decoded.addr.offset
                || block.range.space != first.decoded.addr.space
            {
                return Err(LiftError::InvalidCfg {
                    block: block.id,
                    detail: format!(
                        "block range start {} does not match first instruction address {}",
                        block.range, first.decoded.addr
                    ),
                });
            }

            let last_idx = block.insts.len() - 1;
            let mut expected_offset = block.range.start;

            for (idx, inst) in block.insts.iter().enumerate() {
                if inst.decoded.addr != inst.key.addr {
                    return Err(LiftError::InvalidCfg {
                        block: block.id,
                        detail: format!(
                            "inst[{idx}] decoded addr {} != key addr {}",
                            inst.decoded.addr, inst.key.addr
                        ),
                    });
                }
                let total_bytes = inst.total_bytes();
                if inst.decoded.len == 0
                    || inst.key.bytes_len < inst.decoded.len
                    || u64::from(inst.key.bytes_len) > total_bytes
                {
                    return Err(LiftError::InvalidCfg {
                        block: block.id,
                        detail: format!(
                            "inst[{idx}] has invalid len {} + delay {} (key bytes_len {})",
                            inst.decoded.len, inst.decoded.delay_slot_bytes, inst.key.bytes_len
                        ),
                    });
                }
                if inst.decoded.addr.space != block.range.space {
                    return Err(LiftError::InvalidCfg {
                        block: block.id,
                        detail: format!(
                            "inst[{idx}] space {} differs from block space {}",
                            inst.decoded.addr.space, block.range.space
                        ),
                    });
                }
                if inst.decoded.addr.offset != expected_offset {
                    return Err(LiftError::InvalidCfg {
                        block: block.id,
                        detail: format!(
                            "inst[{idx}] at {:#x} is not contiguous with previous end {expected_offset:#x}",
                            inst.decoded.addr.offset
                        ),
                    });
                }

                let inst_end = inst.end_offset()?;
                if idx < last_idx {
                    if inst.decoded.delay_slot_bytes > 0 {
                        return Err(LiftError::InvalidCfg {
                            block: block.id,
                            detail: format!(
                                "non-final inst[{idx}] at {} carries delay_slot_bytes={}",
                                inst.decoded.addr, inst.decoded.delay_slot_bytes
                            ),
                        });
                    }
                    let is_const_target = |space: AddressSpaceId| match isa {
                        Some(info) => info
                            .space(space)
                            .is_some_and(|sp| sp.kind == AddressSpaceKind::Constant),
                        None => {
                            inferred_const.map_or(space != inst.decoded.addr.space, |c| space == c)
                        }
                    };
                    let is_const_cond = |space: AddressSpaceId| match isa {
                        Some(info) => info
                            .space(space)
                            .is_some_and(|sp| sp.kind == AddressSpaceKind::Constant),
                        None => inferred_const.is_some_and(|c| space == c),
                    };
                    if inst_has_external_transfer(&inst.decoded, is_const_target, is_const_cond) {
                        return Err(LiftError::InvalidCfg {
                            block: block.id,
                            detail: format!(
                                "non-final inst[{idx}] at {} transfers control externally",
                                inst.decoded.addr
                            ),
                        });
                    }
                }

                let inst_key = (inst.decoded.addr, inst.key.context);
                if let Some((prev_owner, _prev_idx)) = inst_owner.insert(inst_key, (*key, idx)) {
                    return Err(LiftError::InvalidCfg {
                        block: block.id,
                        detail: format!(
                            "duplicate instruction ({}, {:?}) also owned by block {}",
                            inst.decoded.addr, inst.key.context, prev_owner.0
                        ),
                    });
                }
                expected_offset = inst_end;
            }

            if block.range.end != expected_offset {
                return Err(LiftError::InvalidCfg {
                    block: block.id,
                    detail: format!(
                        "block range end {:#x} does not match final instruction end {expected_offset:#x}",
                        block.range.end
                    ),
                });
            }

            for (edge_idx, edge) in block.edges.iter().enumerate() {
                if edge.kind.requires_target() && edge.target.is_none() {
                    return Err(LiftError::InvalidCfg {
                        block: block.id,
                        detail: format!(
                            "edge[{edge_idx}] of kind `{}` is missing required target",
                            edge.kind
                        ),
                    });
                }
                if edge.kind == CfgEdgeKind::Fallthrough
                    && let Some(target) = edge.target
                    && target == key.0
                    && edge.target_context == Some(key.1)
                {
                    return Err(LiftError::InvalidCfg {
                        block: block.id,
                        detail: format!("block {} has self-referential fallthrough edge", key.0),
                    });
                }
            }
        }

        // Verify no intra-procedural control-flow edge lands strictly inside an existing
        // block at a matching instruction boundary (unless recovery hit `max_blocks`).
        if !capped {
            for block in self.blocks.values() {
                for edge in &block.edges {
                    if matches!(
                        edge.kind,
                        CfgEdgeKind::Call
                            | CfgEdgeKind::Return
                            | CfgEdgeKind::Trap
                            | CfgEdgeKind::Exception
                    ) {
                        continue;
                    }
                    let (Some(target), Some(target_ctx)) = (edge.target, edge.target_context)
                    else {
                        continue;
                    };
                    if let Some((owner_key, idx)) = inst_owner.get(&(target, target_ctx))
                        && *idx > 0
                    {
                        return Err(LiftError::InvalidCfg {
                            block: block.id,
                            detail: format!(
                                "edge `{}` to ({target}, {target_ctx:?}) lands at unsplit instruction index {idx} inside block {}",
                                edge.kind, owner_key.0
                            ),
                        });
                    }
                }
            }
        }

        Ok(())
    }
}

/// Infer the `Constant` address space ID from `Load`/`Store`/`CallOther` or relative
/// `Branch`/`CBranch` operands when validating without an [`IsaInfo`].
fn infer_const_space(blocks: &BTreeMap<BlockKey, BasicBlock>) -> Option<AddressSpaceId> {
    for block in blocks.values() {
        for inst in &block.insts {
            for op in &inst.decoded.ops {
                match op.op {
                    PcodeOp::Load | PcodeOp::Store | PcodeOp::CallOther => {
                        if let Some(first) = op.inputs.first() {
                            return Some(first.space);
                        }
                    }
                    PcodeOp::Branch | PcodeOp::CBranch => {
                        if let Some(first) = op.inputs.first()
                            && first.space != inst.decoded.addr.space
                        {
                            return Some(first.space);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    None
}

/// Cumulative counters reported by [`crate::LiftCache`] and lifting routines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LiftStats {
    /// Number of cache lookups verified against live memory.
    pub cache_hits: u64,
    /// Number of cache lookups that missed or failed live-memory verification.
    pub cache_misses: u64,
    /// Total number of guest instructions decoded/inserted.
    pub decoded_insns: u64,
    /// Total number of flat P-Code operations decoded/inserted.
    pub pcode_ops: u64,
    /// Total number of basic blocks recorded (when tracked by the caller/lifter).
    pub blocks: u64,
}

impl LiftStats {
    /// Return the cache hit fraction in `0.0..=1.0`, or `0.0` when no lookups occurred.
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        let total = self.cache_hits.saturating_add(self.cache_misses);
        if total == 0 {
            0.0
        } else {
            (self.cache_hits as f64) / (total as f64)
        }
    }
}

/// Resource bounds and behavioral toggles for [`crate::Lifter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LiftConfig {
    /// Maximum number of basic blocks recovered in a single [`LiftedFunction`].
    pub max_blocks: usize,
    /// Maximum number of instructions placed into a single [`BasicBlock`] before continuing
    /// via a [`CfgEdgeKind::Fallthrough`] edge.
    pub max_insns_per_block: usize,
    /// Maximum total instructions decoded across a single [`LiftedFunction`].
    pub max_total_insns: usize,
    /// When `true`, direct [`CfgEdgeKind::Call`] targets are also enqueued into the worklist.
    pub follow_calls: bool,
    /// When `true`, matching `.cspec` / overlay `callfixup` and `callotherfixup` snippets are
    /// spliced into lifted instructions.
    pub apply_fixups: bool,
}

impl Default for LiftConfig {
    fn default() -> Self {
        Self {
            max_blocks: 4_096,
            max_insns_per_block: 1_024,
            max_total_insns: 65_536,
            follow_calls: false,
            apply_fixups: true,
        }
    }
}
