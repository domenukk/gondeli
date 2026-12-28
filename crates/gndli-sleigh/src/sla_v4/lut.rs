//! Two-stage 16-bit root decision-tree lookup table (`RootLut16Table`) for `.sla` v4.
//!
//! Indexes directly into [`SlaArena::decisions`] (zero duplicate decision-tree copy)
//! and precomputes a compact 2-stage byte-indexed lookup table (stage 1 indexed by the
//! subtree's primary decision byte `b0_off`, stage 2 indexed by its secondary decision
//! byte `b1_off` on demand) for each non-context-decision entry reached from the root.
//! Keying on each subtree's actual byte offsets ensures byte-0-opcode ISAs (x86-64,
//! RISC-V), byte-1-opcode ISAs (Thumb), and high-byte-opcode little-endian ISAs (ARM32,
//! AArch64 — bytes 3 and 2) dispatch in 1–2 table loads.
//!
//! Soundness invariant: for every `(ctx_words, bytes, offset)`, [`RootLut16Table::lookup`]
//! returns the exact same `Option<u32>` constructor index as walking the original
//! decision tree via [`match_decision_node`], including on truncated slices shorter than
//! `b0_off` or `b1_off`.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::error::SleighError;
use crate::sla_v4::arena::{NONE_U32, SlaArena};
use crate::sla_v4::exec::{extract_be_bits_ctx, match_decision_node};
use crate::sla_v4::model::{MaskWord, PatBlock};

/// Number of entries in a single byte-indexed LUT page.
pub(crate) const LUT_PAGE_LEN: usize = 256;

/// Encoded little-endian byte size of a single 256-entry LUT page.
pub(crate) const LUT_PAGE_BYTES: usize = LUT_PAGE_LEN * 4;

/// Maximum number of distinct top-level context-split subtrees indexed by a 2-stage LUT.
pub(crate) const MAX_CTX_ENTRIES: usize = 64;

/// Maximum number of 256-entry stage-2 pages (`1 KiB` each -> `<= 1 MiB` total per spec).
pub(crate) const MAX_STAGE2_PAGES: usize = 1_024;

/// Maximum leaf pattern count inspected when folding a `(b0, b1)` pair to a direct ctor.
const MAX_DIRECT_LEAF_PAIRS: usize = 32;

/// Maximum instruction byte offset considered when choosing `(b0_off, b1_off)`.
const MAX_LUT_BYTE_OFF: usize = 15;

/// Maximum child nodes visited when voting on a subtree's secondary decision byte.
const MAX_VOTE_NODES: usize = 64;

const TAG_SHIFT: u32 = 30;
const PAYLOAD_MASK: u32 = (1u32 << TAG_SHIFT) - 1;
const TAG_NO_MATCH: u32 = 0;
const TAG_NODE: u32 = 1;
const TAG_DIRECT_CTOR: u32 = 2;
const TAG_SUBTABLE: u32 = 3;

/// Instruction-relative byte offsets indexed by one entry of `RootLut16Table`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RootLutOffsets {
    /// Byte offset queried by stage 1 (primary decision byte).
    pub b0_off: u8,
    /// Byte offset queried by stage 2 (secondary decision byte, distinct from `b0_off`).
    pub b1_off: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct LutEntry(u32);

impl LutEntry {
    pub(crate) const NO_MATCH: Self = Self(TAG_NO_MATCH << TAG_SHIFT);

    #[inline]
    pub(crate) const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    #[inline]
    pub(crate) const fn raw(self) -> u32 {
        self.0
    }

    #[inline]
    fn node(idx: u32) -> Option<Self> {
        (idx <= PAYLOAD_MASK).then_some(Self((TAG_NODE << TAG_SHIFT) | idx))
    }

    #[inline]
    fn direct_ctor(ctor_idx: u32) -> Option<Self> {
        (ctor_idx <= PAYLOAD_MASK).then_some(Self((TAG_DIRECT_CTOR << TAG_SHIFT) | ctor_idx))
    }

    #[inline]
    fn subtable(page_idx: usize) -> Option<Self> {
        let raw = u32::try_from(page_idx).unwrap_or(u32::MAX);
        (raw <= PAYLOAD_MASK).then_some(Self((TAG_SUBTABLE << TAG_SHIFT) | raw))
    }

    #[inline]
    const fn tag(self) -> u32 {
        self.0 >> TAG_SHIFT
    }

    #[inline]
    const fn payload(self) -> u32 {
        self.0 & PAYLOAD_MASK
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LutPage(pub(crate) [LutEntry; LUT_PAGE_LEN]);

/// One context-specialized 2-stage LUT anchored at `node_idx` in `SlaArena::decisions`.
#[derive(Clone, Debug)]
pub(crate) struct LutRootEntry {
    pub(crate) node_idx: u32,
    pub(crate) offsets: RootLutOffsets,
    pub(crate) stage1: [LutEntry; LUT_PAGE_LEN],
}

/// Two-stage 16-bit lookup table accelerating `.sla` v4 root `instruction` dispatch.
#[derive(Clone, Debug)]
pub(crate) struct RootLut16Table {
    /// Root `instruction` decision-node index in `SlaArena::decisions`.
    pub(crate) root_node: u32,
    /// Strictly sorted entries for non-context subtrees reachable from `root_node`.
    pub(crate) entries: Vec<LutRootEntry>,
    /// Shared pool of 256-entry stage-2 pages indexed by `TAG_SUBTABLE` payloads.
    pub(crate) stage2: Vec<LutPage>,
}

impl RootLut16Table {
    /// Build a [`RootLut16Table`] referencing `root_node` inside `arena.decisions`.
    ///
    /// Returns `None` if `root_node` is out of range or `arena.decisions` exceeds the
    /// 30-bit internal index bound.
    pub(crate) fn build(arena: &SlaArena, root_node: u32) -> Option<Self> {
        if (root_node as usize) >= arena.decisions.len()
            || arena.decisions.len() > (PAYLOAD_MASK as usize) + 1
        {
            return None;
        }

        // Collect distinct non-context nodes reachable from root via context-only decisions.
        let mut roots = Vec::new();
        let mut queue = VecDeque::new();
        let mut visited_count = 0usize;
        queue.push_back(root_node);
        const MAX_CTX_QUEUE: usize = MAX_CTX_ENTRIES * 8;
        while let Some(idx) = queue.pop_front() {
            if roots.len() >= MAX_CTX_ENTRIES || visited_count >= MAX_CTX_QUEUE {
                break;
            }
            visited_count += 1;
            let node = &arena.decisions[idx as usize];
            if node.size > 0 && node.context_decision {
                for &child in node
                    .children
                    .slice(&arena.decision_children)
                    .iter()
                    .take(MAX_CTX_QUEUE)
                {
                    if queue.len() >= MAX_CTX_QUEUE {
                        break;
                    }
                    if !queue.contains(&child) {
                        queue.push_back(child);
                    }
                }
            } else if !roots.contains(&idx) {
                roots.push(idx);
            }
        }
        roots.sort_unstable();

        let mut stage2 = Vec::new();
        let mut entries = Vec::with_capacity(roots.len());
        for start_idx in roots {
            let offsets = pick_byte_offsets(arena, start_idx);
            let mut stage1 = [LutEntry::NO_MATCH; LUT_PAGE_LEN];
            for (b0_usize, slot) in stage1.iter_mut().enumerate() {
                let b0 = b0_usize as u8;
                *slot = match resolve_prefix(arena, start_idx, offsets, b0, None) {
                    PrefixOutcome::NoMatch => LutEntry::NO_MATCH,
                    PrefixOutcome::DirectCtor(c) => {
                        LutEntry::direct_ctor(c).unwrap_or(LutEntry::node(start_idx)?)
                    }
                    PrefixOutcome::Node(n) => LutEntry::node(n)?,
                    PrefixOutcome::NeedByte1(mid) => {
                        if stage2.len() < MAX_STAGE2_PAGES {
                            let mut page = [LutEntry::NO_MATCH; LUT_PAGE_LEN];
                            for (b1_usize, pslot) in page.iter_mut().enumerate() {
                                let b1 = b1_usize as u8;
                                *pslot = match resolve_prefix(arena, mid, offsets, b0, Some(b1)) {
                                    PrefixOutcome::NoMatch => LutEntry::NO_MATCH,
                                    PrefixOutcome::DirectCtor(c) => {
                                        LutEntry::direct_ctor(c).unwrap_or(LutEntry::node(mid)?)
                                    }
                                    PrefixOutcome::Node(n) | PrefixOutcome::NeedByte1(n) => {
                                        LutEntry::node(n)?
                                    }
                                };
                            }
                            let page_idx = stage2.len();
                            stage2.push(LutPage(page));
                            LutEntry::subtable(page_idx)?
                        } else {
                            LutEntry::node(mid)?
                        }
                    }
                };
            }
            entries.push(LutRootEntry {
                node_idx: start_idx,
                offsets,
                stage1,
            });
        }

        Some(Self {
            root_node,
            entries,
            stage2,
        })
    }

    /// Number of top-level context-specialized LUT entries built.
    pub(crate) fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Number of 256-entry stage-2 pages allocated.
    pub(crate) fn stage2_page_count(&self) -> usize {
        self.stage2.len()
    }

    /// Returns the chosen `(b0_off, b1_off)` byte offsets for every context-specialized entry.
    pub(crate) fn byte_offsets(&self) -> Vec<RootLutOffsets> {
        self.entries.iter().map(|e| e.offsets).collect()
    }

    /// Validates internal indices after deserializing a cached [`RootLut16Table`].
    ///
    /// Note: `SlaArena::validate` separately verifies that every `DecisionNode` child
    /// edge in `arena.decisions` is in bounds and strictly forward (acyclic).
    pub(crate) fn validate(&self, decisions_len: usize) -> Result<(), SleighError> {
        if decisions_len == 0 || (self.root_node as usize) >= decisions_len {
            return Err(SleighError::Cache(
                "cached RootLut16Table root_node out of bounds".to_string(),
            ));
        }
        if self.entries.len() > MAX_CTX_ENTRIES || self.stage2.len() > MAX_STAGE2_PAGES {
            return Err(SleighError::Cache(
                "cached RootLut16Table exceeds configured capacity".to_string(),
            ));
        }
        let stage2_len = self.stage2.len();
        let mut prev_idx: Option<u32> = None;
        for entry in &self.entries {
            if (entry.node_idx as usize) >= decisions_len {
                return Err(SleighError::Cache(
                    "cached RootLut16Table entry index out of bounds".to_string(),
                ));
            }
            if prev_idx.is_some_and(|p| entry.node_idx <= p) {
                return Err(SleighError::Cache(
                    "cached RootLut16Table entries are not strictly sorted".to_string(),
                ));
            }
            if usize::from(entry.offsets.b0_off) > MAX_LUT_BYTE_OFF
                || usize::from(entry.offsets.b1_off) > MAX_LUT_BYTE_OFF
                || entry.offsets.b0_off == entry.offsets.b1_off
            {
                return Err(SleighError::Cache(
                    "cached RootLut16Table byte offsets out of bounds".to_string(),
                ));
            }
            prev_idx = Some(entry.node_idx);
            validate_lut_entries(&entry.stage1, decisions_len, stage2_len, true)?;
        }
        for page in &self.stage2 {
            validate_lut_entries(&page.0, decisions_len, stage2_len, false)?;
        }
        Ok(())
    }

    /// Match the root decision tree using the 2-stage 16-bit lookup table.
    #[inline]
    pub(crate) fn lookup(
        &self,
        arena: &SlaArena,
        ctx_words: &[u32; 4],
        bytes: &[u8],
        offset: usize,
    ) -> Option<u32> {
        let mut cur = self.root_node;
        loop {
            let node = arena.decisions.get(cur as usize)?;
            if node.size == 0 || !node.context_decision {
                break;
            }
            let idx = extract_be_bits_ctx(ctx_words, node.start_bit, node.size) as usize;
            cur = *node.children.slice(&arena.decision_children).get(idx)?;
        }

        let lut = if let Some(first) = self.entries.first()
            && first.node_idx == cur
        {
            first
        } else {
            match self.entries.binary_search_by_key(&cur, |e| e.node_idx) {
                Ok(pos) => &self.entries[pos],
                Err(_miss) => return match_decision_node(arena, cur, ctx_words, bytes, offset),
            }
        };

        let Some(&b0) = offset
            .checked_add(usize::from(lut.offsets.b0_off))
            .and_then(|pos| bytes.get(pos))
        else {
            return match_decision_node(arena, cur, ctx_words, bytes, offset);
        };

        let s1 = lut.stage1[usize::from(b0)];
        match s1.tag() {
            TAG_NO_MATCH => None,
            TAG_DIRECT_CTOR => Some(s1.payload()),
            TAG_NODE => match_decision_node(arena, s1.payload(), ctx_words, bytes, offset),
            _ => {
                // TAG_SUBTABLE: requires the secondary byte; on a shorter slice fall back directly.
                let Some(&b1) = offset
                    .checked_add(usize::from(lut.offsets.b1_off))
                    .and_then(|pos| bytes.get(pos))
                else {
                    return match_decision_node(arena, cur, ctx_words, bytes, offset);
                };
                let s2 = self.stage2[s1.payload() as usize].0[usize::from(b1)];
                match s2.tag() {
                    TAG_NO_MATCH => None,
                    TAG_DIRECT_CTOR => Some(s2.payload()),
                    _ => match_decision_node(arena, s2.payload(), ctx_words, bytes, offset),
                }
            }
        }
    }
}

pub(crate) fn validate_lut_entries(
    entries: &[LutEntry; LUT_PAGE_LEN],
    arena_len: usize,
    stage2_len: usize,
    allow_subtable: bool,
) -> Result<(), SleighError> {
    for &entry in entries {
        match entry.tag() {
            TAG_NO_MATCH | TAG_DIRECT_CTOR => {}
            TAG_NODE => {
                if (entry.payload() as usize) >= arena_len {
                    return Err(SleighError::Cache(
                        "cached RootLut16Table node pointer out of bounds".to_string(),
                    ));
                }
            }
            TAG_SUBTABLE => {
                if !allow_subtable || (entry.payload() as usize) >= stage2_len {
                    return Err(SleighError::Cache(
                        "cached RootLut16Table stage-2 page index out of bounds".to_string(),
                    ));
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}

fn pick_byte_offsets(arena: &SlaArena, start_idx: u32) -> RootLutOffsets {
    let default = RootLutOffsets {
        b0_off: 0,
        b1_off: 1,
    };
    let Some(root) = arena.decisions.get(start_idx as usize) else {
        return default;
    };
    if root.size == 0 || root.context_decision || root.size > 32 {
        return default;
    }
    let sb = (root.start_bit / 8) as usize;
    if sb > MAX_LUT_BYTE_OFF {
        return default;
    }
    let b0 = sb as u8;
    let eb = (root.start_bit.saturating_add(root.size - 1) / 8) as usize;
    if eb > sb && eb <= MAX_LUT_BYTE_OFF && eb == sb + 1 {
        return RootLutOffsets {
            b0_off: b0,
            b1_off: b0 + 1,
        };
    }

    // Vote for the most frequently tested distinct byte among nearby descendant decisions.
    let mut votes = [0u32; MAX_LUT_BYTE_OFF + 1];
    let mut queue = VecDeque::new();
    for &child in root
        .children
        .slice(&arena.decision_children)
        .iter()
        .take(MAX_VOTE_NODES)
    {
        queue.push_back(child);
    }
    let mut visited = 0usize;
    while let Some(idx) = queue.pop_front() {
        if visited >= MAX_VOTE_NODES {
            break;
        }
        visited += 1;
        let Some(node) = arena.decisions.get(idx as usize) else {
            continue;
        };
        if node.size == 0 || node.context_decision || node.size > 32 {
            continue;
        }
        let n_sb = (node.start_bit / 8) as usize;
        let n_eb = (node.start_bit.saturating_add(node.size - 1) / 8) as usize;
        if n_sb <= MAX_LUT_BYTE_OFF && n_sb != sb {
            votes[n_sb] = votes[n_sb].saturating_add(1);
        } else if n_eb <= MAX_LUT_BYTE_OFF && n_eb != sb {
            votes[n_eb] = votes[n_eb].saturating_add(1);
        } else {
            for &child in node.children.slice(&arena.decision_children) {
                if queue.len() < MAX_VOTE_NODES {
                    queue.push_back(child);
                }
            }
        }
    }

    let mut best_b1: Option<u8> = None;
    let mut best_score = 0u32;
    for (byte_idx, &count) in votes.iter().enumerate() {
        if byte_idx == sb || count == 0 {
            continue;
        }
        let cand = byte_idx as u8;
        let better = match best_b1 {
            None => true,
            Some(prev) => {
                count > best_score
                    || (count == best_score
                        && (cand.abs_diff(b0) < prev.abs_diff(b0)
                            || (cand.abs_diff(b0) == prev.abs_diff(b0) && cand < prev)))
            }
        };
        if better {
            best_b1 = Some(cand);
            best_score = count;
        }
    }

    let b1 = best_b1.unwrap_or(if sb < MAX_LUT_BYTE_OFF {
        b0 + 1
    } else {
        b0 - 1
    });
    RootLutOffsets {
        b0_off: b0,
        b1_off: b1,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PatPrefixMatch {
    Never,
    Always,
    Maybe,
}

fn eval_pat_inst_prefix(
    pb: &PatBlock,
    mask_pool: &[MaskWord],
    offsets: RootLutOffsets,
    b0: u8,
    b1: Option<u8>,
) -> PatPrefixMatch {
    if pb.nonzero == 0 {
        return PatPrefixMatch::Always;
    }
    let off0 = usize::from(offsets.b0_off);
    let off1 = usize::from(offsets.b1_off);
    let mut depends_beyond = false;
    for (i, mw) in pb.masks.slice(mask_pool).iter().enumerate() {
        if mw.mask == 0 {
            continue;
        }
        let Some(base) = i
            .checked_mul(4)
            .and_then(|d| (pb.offset as usize).checked_add(d))
        else {
            return PatPrefixMatch::Never;
        };
        for b in 0..4usize {
            let byte_mask = ((mw.mask >> (24 - b * 8)) & 0xff) as u8;
            let byte_val = ((mw.val >> (24 - b * 8)) & 0xff) as u8;
            if byte_mask == 0 {
                if byte_val != 0 {
                    return PatPrefixMatch::Never;
                }
                continue;
            }
            let Some(rel) = base.checked_add(b) else {
                return PatPrefixMatch::Never;
            };
            if rel == off0 {
                if (b0 & byte_mask) != byte_val {
                    return PatPrefixMatch::Never;
                }
            } else if rel == off1 {
                if let Some(byte1) = b1 {
                    if (byte1 & byte_mask) != byte_val {
                        return PatPrefixMatch::Never;
                    }
                } else {
                    depends_beyond = true;
                }
            } else {
                depends_beyond = true;
            }
        }
    }
    if depends_beyond {
        PatPrefixMatch::Maybe
    } else {
        PatPrefixMatch::Always
    }
}

enum PrefixOutcome {
    NoMatch,
    DirectCtor(u32),
    Node(u32),
    NeedByte1(u32),
}

fn resolve_prefix(
    arena: &SlaArena,
    mut cur: u32,
    offsets: RootLutOffsets,
    b0: u8,
    b1: Option<u8>,
) -> PrefixOutcome {
    let off0 = u32::from(offsets.b0_off);
    let off1 = u32::from(offsets.b1_off);
    let lo = off0.min(off1);
    let hi = off0.max(off1);
    let adjacent = hi == lo + 1;
    loop {
        let Some(node) = arena.decisions.get(cur as usize) else {
            return PrefixOutcome::NoMatch;
        };
        if node.size == 0 {
            let pairs = node.pairs.slice(&arena.pat_pairs);
            if pairs.is_empty() {
                return PrefixOutcome::NoMatch;
            }
            if pairs.len() <= MAX_DIRECT_LEAF_PAIRS {
                let mut saw_maybe = false;
                for pair in pairs {
                    let inst_m = if pair.inst != NONE_U32 {
                        eval_pat_inst_prefix(
                            &arena.pat_blocks[pair.inst as usize],
                            &arena.mask_words,
                            offsets,
                            b0,
                            b1,
                        )
                    } else {
                        PatPrefixMatch::Always
                    };
                    if inst_m == PatPrefixMatch::Never {
                        continue;
                    }
                    let ctx_always =
                        pair.ctx == NONE_U32 || arena.pat_blocks[pair.ctx as usize].nonzero == 0;
                    if inst_m == PatPrefixMatch::Always && ctx_always {
                        if !saw_maybe {
                            return PrefixOutcome::DirectCtor(pair.ctor_idx);
                        }
                        break;
                    }
                    saw_maybe = true;
                }
                if !saw_maybe {
                    return PrefixOutcome::NoMatch;
                }
            }
            return PrefixOutcome::Node(cur);
        }
        if node.context_decision || node.size > 16 {
            return PrefixOutcome::Node(cur);
        }
        let Some(end_bit) = node.start_bit.checked_add(node.size - 1) else {
            return PrefixOutcome::NoMatch;
        };
        let s_byte = node.start_bit / 8;
        let e_byte = end_bit / 8;
        let idx = if s_byte == off0 && e_byte == off0 {
            let shift = 7 - (end_bit % 8);
            let mask = ((1u16 << node.size) - 1) as u8;
            usize::from((b0 >> shift) & mask)
        } else if s_byte == off1 && e_byte == off1 {
            let Some(byte1) = b1 else {
                return PrefixOutcome::NeedByte1(cur);
            };
            let shift = 7 - (end_bit % 8);
            let mask = ((1u16 << node.size) - 1) as u8;
            usize::from((byte1 >> shift) & mask)
        } else if adjacent && s_byte >= lo && e_byte <= hi {
            let Some(byte1) = b1 else {
                return PrefixOutcome::NeedByte1(cur);
            };
            let (hi_byte, lo_byte) = if off0 == lo { (b0, byte1) } else { (byte1, b0) };
            let word16 = (u16::from(hi_byte) << 8) | u16::from(lo_byte);
            let end_rel = end_bit - lo * 8 + 1;
            let shift = 16 - end_rel;
            let mask = if node.size == 16 {
                0xffffu16
            } else {
                (1u16 << node.size) - 1
            };
            usize::from((word16 >> shift) & mask)
        } else {
            return PrefixOutcome::Node(cur);
        };
        let Some(&next) = node.children.slice(&arena.decision_children).get(idx) else {
            return PrefixOutcome::NoMatch;
        };
        cur = next;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use gndli_core::{AddressSpaceId, AddressSpaceKind};

    use super::*;
    use crate::cache::{
        CACHE_MAGIC, CachedBackendOwned, CachedBackendRef, CachedIsaEnvelopeRef,
        LEGACY_CACHE_FORMAT_VERSION, V2CachedBackendOwned, V2CachedIsaEnvelopeOwned,
        compute_frame_checksum, decode_envelope, encode_envelope,
    };
    use crate::isa::{CompileConfig, CompiledIsa};
    use crate::model::SpaceDef;
    use crate::sla_v4::arena::Span;
    use crate::sla_v4::decode::MAX_SLA_DEPTH;
    use crate::sla_v4::legacy_v2::{
        V2CompiledSleighTables, V2DecisionNode, V2DisjointPat, V2FlatDecisionNode,
        V2RootLut16Table, V2SlaSpec, V2SlaSymbol, V2SymbolKind,
    };
    use crate::sla_v4::model::{
        DecisionNode, PatExpr, PatPair, RawSpace, SlaSpec, SlaSymbol, SymbolKind,
    };
    use crate::sla_v4::{CompiledSleighTables, SLA_V4_BACKEND_TAG, SlaV4Backend};

    fn sample_arena() -> SlaArena {
        SlaArena {
            pat_pairs: vec![PatPair {
                ctx: NONE_U32,
                inst: NONE_U32,
                ctor_idx: 0,
            }],
            decision_children: vec![1, 2, 3, 4],
            decisions: vec![
                DecisionNode {
                    start_bit: 0,
                    size: 1,
                    pairs: Span::EMPTY,
                    children: Span { start: 0, len: 2 },
                    context_decision: true,
                },
                DecisionNode {
                    start_bit: 0,
                    size: 1,
                    pairs: Span::EMPTY,
                    children: Span { start: 2, len: 2 },
                    context_decision: false,
                },
                DecisionNode::default(),
                DecisionNode::default(),
                DecisionNode {
                    pairs: Span { start: 0, len: 1 },
                    ..DecisionNode::default()
                },
            ],
            ..SlaArena::default()
        }
    }

    fn minimal_spaces() -> (Vec<Option<RawSpace>>, Vec<SpaceDef>) {
        (
            vec![
                Some(RawSpace {
                    mapped_id: AddressSpaceId(0),
                    addr_bytes: 8,
                    wordsize: 1,
                }),
                Some(RawSpace {
                    mapped_id: AddressSpaceId(1),
                    addr_bytes: 4,
                    wordsize: 1,
                }),
            ],
            vec![
                SpaceDef {
                    id: AddressSpaceId(0),
                    name: "const".to_string(),
                    kind: AddressSpaceKind::Constant,
                    addr_bytes: 8,
                    wordsize: 1,
                    is_default: false,
                    big_endian: false,
                },
                SpaceDef {
                    id: AddressSpaceId(1),
                    name: "ram".to_string(),
                    kind: AddressSpaceKind::Ram,
                    addr_bytes: 4,
                    wordsize: 1,
                    is_default: true,
                    big_endian: false,
                },
            ],
        )
    }

    fn minimal_sla_spec(mut arena: SlaArena) -> SlaSpec {
        let (raw_spaces, spaces) = minimal_spaces();
        let name = arena.push_str("instruction").expect("name");
        SlaSpec {
            big_endian: false,
            alignment: 1,
            unique_base: 0,
            unique_mask: 0,
            max_delay: 0,
            num_sections: 0,
            raw_spaces,
            spaces,
            default_space_raw: 1,
            registers: Vec::new(),
            context_fields: Vec::new(),
            context_len: 0,
            user_ops: Vec::new(),
            symbols: vec![SlaSymbol {
                name,
                scope: 0,
                kind: SymbolKind::Subtable {
                    constructors: Span::EMPTY,
                    decision: 0,
                },
            }],
            arena,
            root_subtable_id: 0,
        }
    }

    fn frame_v2(env: &V2CachedIsaEnvelopeOwned) -> Vec<u8> {
        let payload = postcard::to_allocvec(env).expect("encode v2");
        let len_u64 = payload.len() as u64;
        let csum = compute_frame_checksum(LEGACY_CACHE_FORMAT_VERSION, 0, len_u64, &payload);
        let mut out = Vec::with_capacity(48 + payload.len());
        out.extend_from_slice(CACHE_MAGIC);
        out.extend_from_slice(&LEGACY_CACHE_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&csum);
        out.extend_from_slice(&len_u64.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn build_and_validate_accept_forward_arena_and_empty_slices() {
        let arena = sample_arena();
        assert!(arena.validate().is_ok());
        let lut = RootLut16Table::build(&arena, 0).expect("build lut");
        lut.validate(arena.decisions.len()).expect("valid lut");
    }

    #[test]
    fn from_bytes_rejects_cyclic_and_malformed_gisa_v3_blobs() {
        let arena = sample_arena();
        let lut = RootLut16Table::build(&arena, 0).expect("build lut");
        let tables = CompiledSleighTables {
            fingerprint: [0x5au8; 32],
            exec_only: false,
            spec: minimal_sla_spec(arena),
            root_lut: Some(lut),
        };
        let backend = SlaV4Backend::from_tables(tables).expect("valid tables");
        let isa = CompiledIsa::assemble(
            Arc::new(backend),
            "tiny-lut:LE:32:default".to_string(),
            CompileConfig::default(),
        )
        .expect("assemble isa");
        let valid_blob = isa.to_bytes().expect("to_bytes");
        assert!(CompiledIsa::from_bytes(&valid_blob).is_ok());

        let decoded = decode_envelope(&valid_blob).expect("decode valid envelope");
        let CachedBackendOwned::SlaV4(base_tables) = decoded.envelope.backend else {
            panic!("expected SlaV4 backend");
        };
        let reencode = |t: &CompiledSleighTables| {
            let env_ref = CachedIsaEnvelopeRef {
                backend_tag: SLA_V4_BACKEND_TAG,
                spec_digest: decoded.envelope.spec_digest,
                exec_only: decoded.envelope.exec_only,
                enable_hot_isa: decoded.envelope.enable_hot_isa,
                metadata: &decoded.envelope.metadata,
                backend: CachedBackendRef::SlaV4(t),
            };
            encode_envelope(&env_ref, &decoded.compiler_id).expect("encode crafted")
        };

        // Self-loop and 2-node cycle in DecisionNode arena.
        let cyclic_cases = [
            (
                vec![0u32],
                vec![DecisionNode {
                    size: 1,
                    children: Span { start: 0, len: 1 },
                    ..DecisionNode::default()
                }],
            ),
            (
                vec![1u32, 0u32],
                vec![
                    DecisionNode {
                        size: 1,
                        children: Span { start: 0, len: 1 },
                        ..DecisionNode::default()
                    },
                    DecisionNode {
                        size: 1,
                        children: Span { start: 1, len: 1 },
                        ..DecisionNode::default()
                    },
                ],
            ),
        ];
        for (children, decisions) in cyclic_cases {
            let mut spec = base_tables.spec.clone();
            spec.arena.decision_children = children;
            spec.arena.decisions = decisions;
            let crafted = reencode(&CompiledSleighTables {
                fingerprint: base_tables.fingerprint,
                exec_only: false,
                spec,
                root_lut: Some(RootLut16Table {
                    root_node: 0,
                    entries: Vec::new(),
                    stage2: Vec::new(),
                }),
            });
            assert!(decode_envelope(&crafted).is_ok());
            let err = CompiledIsa::from_bytes(&crafted).expect_err("cyclic decision rejected");
            assert!(
                matches!(err, SleighError::Cache(ref msg) if msg.contains("non-forward")),
                "unexpected error: {err:?}"
            );
        }

        // Overlapping DecisionNode child slices (anti-O(N^2) DoS guard).
        let mut overlap_spec = base_tables.spec.clone();
        overlap_spec.arena.decision_children = vec![2];
        overlap_spec.arena.decisions = vec![
            DecisionNode {
                size: 1,
                children: Span { start: 0, len: 1 },
                ..DecisionNode::default()
            },
            DecisionNode {
                size: 1,
                children: Span { start: 0, len: 1 },
                ..DecisionNode::default()
            },
            DecisionNode::default(),
        ];
        let overlap_blob = reencode(&CompiledSleighTables {
            fingerprint: base_tables.fingerprint,
            exec_only: false,
            spec: overlap_spec,
            root_lut: None,
        });
        assert!(matches!(
            CompiledIsa::from_bytes(&overlap_blob),
            Err(SleighError::Cache(ref msg)) if msg.contains("overlap")
        ));

        // Non-backward (cyclic) and overly deep PatExpr chains.
        let mut cyc_expr = base_tables.spec.clone();
        cyc_expr.arena.pat_exprs = vec![PatExpr::Minus(0)];
        let cyc_blob = reencode(&CompiledSleighTables {
            fingerprint: base_tables.fingerprint,
            exec_only: false,
            spec: cyc_expr,
            root_lut: None,
        });
        assert!(matches!(
            CompiledIsa::from_bytes(&cyc_blob),
            Err(SleighError::Cache(ref msg)) if msg.contains("non-backward")
        ));

        let mut deep_expr = base_tables.spec.clone();
        deep_expr.arena.pat_exprs = vec![PatExpr::Const(1)];
        for i in 0..MAX_SLA_DEPTH {
            deep_expr.arena.pat_exprs.push(PatExpr::Minus(i as u32));
        }
        let deep_blob = reencode(&CompiledSleighTables {
            fingerprint: base_tables.fingerprint,
            exec_only: false,
            spec: deep_expr,
            root_lut: None,
        });
        assert!(matches!(
            CompiledIsa::from_bytes(&deep_blob),
            Err(SleighError::Cache(ref msg)) if msg.contains("nesting depth")
        ));

        // Diamond-DAG PatExpr bomb (`e[i] = Plus(i-1, i-1)`) rejected in O(N).
        let mut dag_expr = base_tables.spec.clone();
        dag_expr.arena.pat_exprs = vec![PatExpr::Const(1), PatExpr::Plus(0, 0)];
        let dag_blob = reencode(&CompiledSleighTables {
            fingerprint: base_tables.fingerprint,
            exec_only: false,
            spec: dag_expr,
            root_lut: None,
        });
        assert!(matches!(
            CompiledIsa::from_bytes(&dag_blob),
            Err(SleighError::Cache(ref msg)) if msg.contains("non-tree DAG")
        ));

        // Non-char-boundary UTF-8 StrSpan rejected cleanly.
        let mut bad_utf8 = base_tables.spec.clone();
        bad_utf8.arena.strings = "é".to_string();
        bad_utf8.symbols[0].name = crate::sla_v4::arena::StrSpan { start: 0, len: 1 };
        let bad_utf8_blob = reencode(&CompiledSleighTables {
            fingerprint: base_tables.fingerprint,
            exec_only: false,
            spec: bad_utf8,
            root_lut: None,
        });
        assert!(CompiledIsa::from_bytes(&bad_utf8_blob).is_err());

        // Overlapping spans and shared single-owner indices rejected (anti-amplification).
        let reject_spec = |spec: SlaSpec, needle: &str| {
            let blob = reencode(&CompiledSleighTables {
                fingerprint: base_tables.fingerprint,
                exec_only: false,
                spec,
                root_lut: None,
            });
            let err = CompiledIsa::from_bytes(&blob).expect_err(needle);
            assert!(
                matches!(err, SleighError::Cache(ref msg) if msg.contains(needle)),
                "expected `{needle}`, got {err:?}"
            );
        };
        let mut dup_str = base_tables.spec.clone();
        let lit = crate::sla_v4::arena::StrSpan { start: 0, len: 1 };
        dup_str.arena.print_pieces = vec![crate::sla_v4::arena::PrintPiece::literal(lit)];
        reject_spec(dup_str, "string spans overlap");

        let mut dup_vn = base_tables.spec.clone();
        dup_vn.arena.varnode_tpls = vec![crate::sla_v4::arena::PackedVarnodeTpl::default()];
        let op = crate::sla_v4::model::OpTpl {
            code: 1,
            output: NONE_U32,
            inputs: Span { start: 0, len: 1 },
        };
        dup_vn.arena.op_tpls = vec![op, op];
        reject_spec(dup_vn, "varnode spans overlap");

        let mut dup_pb = base_tables.spec.clone();
        dup_pb.arena.pat_blocks = vec![PatBlock::default()];
        dup_pb.arena.pat_pairs[0] = PatPair {
            ctx: 0,
            inst: 0,
            ctor_idx: 0,
        };
        reject_spec(dup_pb, "shares a PatBlock");

        let mut dup_tpl = base_tables.spec.clone();
        dup_tpl.arena.construct_tpls = vec![crate::sla_v4::model::ConstructTpl {
            delay_slot: 0,
            num_labels: 0,
            section_id: -1,
            result: NONE_U32,
            ops: Span::EMPTY,
        }];
        let ctor = crate::sla_v4::model::Constructor {
            operands: Span::EMPTY,
            print_pieces: Span::EMPTY,
            context_changes: Span::EMPTY,
            named_tpls: Span::EMPTY,
            first_whitespace: -1,
            min_len: 1,
            main_tpl: 0,
        };
        dup_tpl.arena.constructors = vec![ctor, ctor];
        reject_spec(dup_tpl, "ConstructTpl is referenced more than once");

        let mut dup_expr_root = base_tables.spec.clone();
        dup_expr_root.arena.pat_exprs = vec![PatExpr::Const(1)];
        let cc = crate::sla_v4::model::ContextChange::Op {
            word_idx: 0,
            shift: 0,
            mask: 1,
            expr: 0,
        };
        dup_expr_root.arena.context_changes = vec![cc, cc];
        reject_spec(dup_expr_root, "PatExpr root is referenced more than once");

        let mut deep_dec = base_tables.spec.clone();
        deep_dec.arena.decision_children = (1..=(MAX_SLA_DEPTH as u32)).collect();
        deep_dec.arena.decisions = (0..=MAX_SLA_DEPTH)
            .map(|i| DecisionNode {
                size: u32::from(i < MAX_SLA_DEPTH),
                children: if i < MAX_SLA_DEPTH {
                    Span {
                        start: i as u32,
                        len: 1,
                    }
                } else {
                    Span::EMPTY
                },
                ..DecisionNode::default()
            })
            .collect();
        reject_spec(deep_dec, "DecisionNode exceeds maximum nesting depth");

        // Legacy v2 recursive `postcard` depth guard rejects > MAX_SLA_DEPTH without overflow.
        let mut deep_v2_expr = vec![16u8; MAX_SLA_DEPTH + 10]; // variant 16 = V2PatExpr::Minus
        deep_v2_expr.push(3); // variant 3 = V2PatExpr::Start
        assert!(
            postcard::from_bytes::<crate::sla_v4::legacy_v2::V2PatExpr>(&deep_v2_expr).is_err()
        );

        // Legacy `.gisa` v2 valid load + cyclic v2 RootLut16Table rejection.
        let make_v2 = |arena: Vec<V2FlatDecisionNode>| {
            let (raw_spaces, spaces) = minimal_spaces();
            frame_v2(&V2CachedIsaEnvelopeOwned {
                backend_tag: SLA_V4_BACKEND_TAG.to_string(),
                spec_digest: decoded.envelope.spec_digest,
                exec_only: false,
                enable_hot_isa: false,
                metadata: decoded.envelope.metadata.clone(),
                backend: V2CachedBackendOwned::SlaV4(Box::new(V2CompiledSleighTables {
                    fingerprint: [0x5au8; 32],
                    exec_only: false,
                    spec: V2SlaSpec {
                        big_endian: false,
                        alignment: 1,
                        unique_base: 0,
                        unique_mask: 0,
                        max_delay: 0,
                        num_sections: 0,
                        raw_spaces,
                        spaces,
                        default_space_raw: 1,
                        registers: Vec::new(),
                        context_fields: Vec::new(),
                        context_len: 0,
                        user_ops: Vec::new(),
                        symbols: vec![V2SlaSymbol {
                            name: "instruction".to_string(),
                            scope: 0,
                            kind: V2SymbolKind::Subtable {
                                constructors: Vec::new(),
                                decision: Some(V2DecisionNode {
                                    pairs: vec![(V2DisjointPat::default(), 0)],
                                    ..V2DecisionNode::default()
                                }),
                            },
                        }],
                        root_subtable_id: 0,
                    },
                    root_lut: Some(V2RootLut16Table {
                        arena,
                        entries: Vec::new(),
                        stage2: Vec::new(),
                    }),
                })),
            })
        };
        let valid_v2 = make_v2(vec![V2FlatDecisionNode {
            start_bit: 0,
            size: 0,
            context_decision: false,
            pairs: Vec::new(),
            children_start: 0,
            children_len: 0,
        }]);
        let restored_v2 = CompiledIsa::from_bytes(&valid_v2).expect("valid v2 loads");
        assert_eq!(restored_v2.spec_digest(), isa.spec_digest());

        let cyclic_v2 = make_v2(vec![V2FlatDecisionNode {
            start_bit: 0,
            size: 1,
            context_decision: false,
            pairs: Vec::new(),
            children_start: 0,
            children_len: 1,
        }]);
        let err_v2 = CompiledIsa::from_bytes(&cyclic_v2).expect_err("cyclic v2 rejected");
        assert!(
            matches!(err_v2, SleighError::Cache(ref msg) if msg.contains("non-forward")),
            "unexpected v2 error: {err_v2:?}"
        );

        // `load_or_refresh_cached_at` atomically upgrades a matching v2 blob to v3 in place.
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut v2_with_cid = valid_v2.clone();
            v2_with_cid.push(0x00); // `Option<String>::None` trailer
            let flags = crate::cache::FLAG_HAS_COMPILER_ID;
            let plen = (v2_with_cid.len() - 48) as u64;
            let csum = compute_frame_checksum(
                LEGACY_CACHE_FORMAT_VERSION,
                flags,
                plen,
                &v2_with_cid[48..],
            );
            v2_with_cid[6..8].copy_from_slice(&flags.to_le_bytes());
            v2_with_cid[8..40].copy_from_slice(&csum);
            v2_with_cid[40..48].copy_from_slice(&plen.to_le_bytes());
            let dir = std::env::temp_dir()
                .join(format!("gndli_sleigh_v2_upgrade_{}", std::process::id()));
            let _rm = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("mkdir");
            let path = dir.join("tiny.gisa");
            std::fs::write(&path, &v2_with_cid).expect("write v2");
            let upgraded = crate::LanguageRegistry::load_or_refresh_cached_at(
                &dir.join("missing_sleigh_dir"),
                &path,
                "tiny-lut:LE:32:default",
                None,
            )
            .expect("upgrade v2 without scanning sleigh_dir");
            assert_eq!(upgraded.spec_digest(), isa.spec_digest());
            let on_disk = std::fs::read(&path).expect("read upgraded");
            assert_eq!(
                u16::from_le_bytes([on_disk[4], on_disk[5]]),
                crate::cache::CACHE_FORMAT_VERSION
            );
            let _cleanup = std::fs::remove_dir_all(&dir);
        }
    }
}
