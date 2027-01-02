//! Hierarchical 2-level dirty bitsets and word-coalesced CSR wire-fanout indices.

#![forbid(unsafe_code)]

use super::ecp5_cells::{FAST_WIRE_TABLE_LEN, FastDff, WireId};

const WORD_BITS_SHIFT: usize = 6;
const WORD_BITS_MASK: usize = 63;

/// Fixed L0 bitset capacity (`1024 * 64 = 65,536` bits) for zero-bounds-check `u16` fast paths.
pub(crate) const FAST_BITSET_L0_LEN: usize = FAST_WIRE_TABLE_LEN >> WORD_BITS_SHIFT;
/// Fixed L1 bitset capacity (`1024 / 64 = 16` words) summarizing [`FAST_BITSET_L0_LEN`].
pub(crate) const FAST_BITSET_L1_LEN: usize = FAST_BITSET_L0_LEN >> WORD_BITS_SHIFT;

/// Sentinel in [`WireFanout::comb_inline`] indicating a wire has zero combinational consumers.
pub(crate) const COMB_INLINE_NONE: u32 = 0;
/// High-bit tag in [`WireFanout::comb_inline`] marking an index into `comb_word_ranges`.
pub(crate) const COMB_INLINE_MULTI_TAG: u32 = 0x8000_0000;
/// Mask extracting the range index from a multi-consumer [`WireFanout::comb_inline`] entry.
pub(crate) const COMB_INLINE_INDEX_MASK: u32 = 0x7FFF_FFFF;

/// Wire drives at least one combinational execution node.
pub(crate) const WIRE_FLAG_HAS_COMB: u8 = 1 << 0;
/// Wire drives at least one flip-flop input (`dff` CSR is non-empty).
pub(crate) const WIRE_FLAG_HAS_DFF: u8 = 1 << 1;
/// Wire drives at least one `DP16KD` block RAM input (`bram` CSR is non-empty).
pub(crate) const WIRE_FLAG_HAS_BRAM: u8 = 1 << 2;
/// Wire drives GSR, an asynchronous FF reset/preload, or an asynchronous BRAM reset.
pub(crate) const WIRE_FLAG_ASYNC_RST: u8 = 1 << 3;
/// Wire drives an `EHXPLLL` reset or `CLKI` forwarded to `REFCLK`.
pub(crate) const WIRE_FLAG_PLL: u8 = 1 << 4;
/// Union of all non-combinational wire fanout flags checked off the hot comb path.
pub(crate) const WIRE_FLAG_NON_COMB_MASK: u8 =
    WIRE_FLAG_HAS_DFF | WIRE_FLAG_HAS_BRAM | WIRE_FLAG_ASYNC_RST | WIRE_FLAG_PLL;

/// Sentinel indicating a sequential element does not belong to any non-constant clock queue.
pub(crate) const NO_SEQ_QUEUE: u32 = u32::MAX;

/// Compact 2-level hierarchical bitset (`l1` summarizes non-zero 64-bit words in `l0`).
#[derive(Clone, Debug)]
pub(crate) struct TwoLevelBitset {
    pub l0: Vec<u64>,
    pub l1: Vec<u64>,
    pub len: usize,
    pub active_l0_words: usize,
    pub active_l1_words: usize,
}

impl TwoLevelBitset {
    pub(crate) fn new(len: usize) -> Self {
        let active_l0_words = len.div_ceil(u64::BITS as usize);
        let active_l1_words = active_l0_words.div_ceil(u64::BITS as usize);
        Self {
            l0: vec![0u64; active_l0_words],
            l1: vec![0u64; active_l1_words],
            len,
            active_l0_words,
            active_l1_words,
        }
    }

    /// Construct a bitset padded to [`FAST_BITSET_L0_LEN`] / [`FAST_BITSET_L1_LEN`] when `len`
    /// fits within `FAST_WIRE_TABLE_LEN`, enabling compile-time bounds-check elimination.
    pub(crate) fn new_padded(len: usize, pad_fast: bool) -> Self {
        let active_l0_words = len.div_ceil(u64::BITS as usize);
        let active_l1_words = active_l0_words.div_ceil(u64::BITS as usize);
        let alloc_l0 = if pad_fast {
            active_l0_words.max(FAST_BITSET_L0_LEN)
        } else {
            active_l0_words
        };
        let alloc_l1 = if pad_fast {
            active_l1_words.max(FAST_BITSET_L1_LEN)
        } else {
            active_l1_words
        };
        Self {
            l0: vec![0u64; alloc_l0],
            l1: vec![0u64; alloc_l1],
            len,
            active_l0_words,
            active_l1_words,
        }
    }

    #[inline(always)]
    pub(crate) fn set(&mut self, idx: u32) {
        set_bitset_bit(&mut self.l0, &mut self.l1, idx);
    }

    pub(crate) fn set_all(&mut self) {
        if self.len == 0 {
            return;
        }
        let full_words = self.len >> WORD_BITS_SHIFT;
        let rem_bits = self.len & WORD_BITS_MASK;
        for w in &mut self.l0[..full_words] {
            *w = u64::MAX;
        }
        if rem_bits != 0 {
            self.l0[full_words] = (1u64 << rem_bits) - 1;
        }
        let full_l1 = self.active_l0_words >> WORD_BITS_SHIFT;
        let rem_l1 = self.active_l0_words & WORD_BITS_MASK;
        for w in &mut self.l1[..full_l1] {
            *w = u64::MAX;
        }
        if rem_l1 != 0 {
            self.l1[full_l1] = (1u64 << rem_l1) - 1;
        }
    }

    pub(crate) fn clear_all(&mut self) {
        self.l0[..self.active_l0_words].fill(0);
        self.l1[..self.active_l1_words].fill(0);
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.l1[..self.active_l1_words].iter().all(|&w| w == 0)
    }

    /// Visit and clear every set bit in strict ascending index order.
    #[inline]
    pub(crate) fn drain_ascending(&mut self, mut f: impl FnMut(usize)) {
        for l1_idx in 0..self.active_l1_words {
            let mut l1_word = self.l1[l1_idx];
            if l1_word == 0 {
                continue;
            }
            self.l1[l1_idx] = 0;
            while l1_word != 0 {
                let l1_bit = l1_word.trailing_zeros() as usize;
                l1_word &= l1_word - 1;
                let word_idx = (l1_idx << WORD_BITS_SHIFT) | l1_bit;
                let mut w0 = self.l0[word_idx];
                self.l0[word_idx] = 0;
                while w0 != 0 {
                    let bit = w0.trailing_zeros() as usize;
                    w0 &= w0 - 1;
                    f((word_idx << WORD_BITS_SHIFT) | bit);
                }
            }
        }
    }
}

/// Set `idx` directly in raw 2-level bitset slices (supports simultaneous drain + insert).
#[inline(always)]
pub(crate) fn set_bitset_bit(l0: &mut [u64], l1: &mut [u64], idx: u32) {
    let word = (idx as usize) >> WORD_BITS_SHIFT;
    let prev = l0[word];
    l0[word] = prev | (1u64 << ((idx as usize) & WORD_BITS_MASK));
    if prev == 0 {
        l1[word >> WORD_BITS_SHIFT] |= 1u64 << (word & WORD_BITS_MASK);
    }
}

/// OR a 64-bit mask into `l0[word]` and update `l1` when `l0[word]` transitions from zero.
#[inline(always)]
pub(crate) fn set_bitset_word_mask(l0: &mut [u64], l1: &mut [u64], word: usize, mask: u64) {
    let prev = l0[word];
    l0[word] = prev | mask;
    if prev == 0 {
        l1[word >> WORD_BITS_SHIFT] |= 1u64 << (word & WORD_BITS_MASK);
    }
}

/// Directed edge from a source key (wire) to a `u32` consumer index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct CsrEdge {
    pub key: u32,
    pub target: u32,
}

/// Slice range `[start..end)` inside a flat CSR payload buffer.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CsrRange {
    pub start: u32,
    pub end: u32,
}

/// Pre-coalesced 64-bit word mask for marking up to 64 combinational ops in one OR.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CombWordMask {
    pub word: u32,
    pub mask: u64,
}

/// Built combinational fanout table with inline single-consumer fast path and word-mask CSR.
pub(crate) struct BuiltCombFanout {
    pub inline: Vec<u32>,
    pub ranges: Vec<CsrRange>,
    pub masks: Vec<CombWordMask>,
}

/// Build inline single-consumer entries and coalesced 64-bit word masks from raw wire->op edges.
pub(crate) fn build_comb_fanout(table_len: usize, mut edges: Vec<CsrEdge>) -> BuiltCombFanout {
    edges.sort_unstable();
    edges.dedup();
    let mut inline = vec![COMB_INLINE_NONE; table_len];
    let mut ranges: Vec<CsrRange> = Vec::new();
    let mut masks: Vec<CombWordMask> = Vec::new();

    let mut i = 0usize;
    while i < edges.len() {
        let key = edges[i].key;
        let mut j = i + 1;
        while j < edges.len() && edges[j].key == key {
            j += 1;
        }
        if j == i + 1 {
            inline[key as usize] = edges[i].target + 1;
        } else {
            let range_idx = ranges.len() as u32;
            let start = masks.len() as u32;
            let mut cur_word = edges[i].target >> WORD_BITS_SHIFT;
            let mut cur_mask = 1u64 << ((edges[i].target as usize) & WORD_BITS_MASK);
            for e in &edges[i + 1..j] {
                let w = e.target >> WORD_BITS_SHIFT;
                let bit_mask = 1u64 << ((e.target as usize) & WORD_BITS_MASK);
                if w == cur_word {
                    cur_mask |= bit_mask;
                } else {
                    masks.push(CombWordMask {
                        word: cur_word,
                        mask: cur_mask,
                    });
                    cur_word = w;
                    cur_mask = bit_mask;
                }
            }
            masks.push(CombWordMask {
                word: cur_word,
                mask: cur_mask,
            });
            let end = masks.len() as u32;
            ranges.push(CsrRange { start, end });
            inline[key as usize] = COMB_INLINE_MULTI_TAG | range_idx;
        }
        i = j;
    }

    BuiltCombFanout {
        inline,
        ranges,
        masks,
    }
}

/// Target location of a sequential element inside one clock-edge queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SeqFanoutTarget {
    pub queue_idx: u32,
    pub local_idx: u32,
}

impl SeqFanoutTarget {
    pub(crate) const NONE: Self = Self {
        queue_idx: NO_SEQ_QUEUE,
        local_idx: 0,
    };

    #[inline(always)]
    pub(crate) const fn is_valid(self) -> bool {
        self.queue_idx != NO_SEQ_QUEUE
    }
}

/// Directed edge from a wire key to a sequential queue entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SeqCsrEdge {
    pub key: u32,
    pub target: SeqFanoutTarget,
}

/// Pre-coalesced 64-bit word mask targeting up to 64 entries in one sequential dirty queue.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SeqWordMask {
    pub queue_idx: u32,
    pub word_idx: u32,
    pub mask: u64,
}

/// Compressed sparse row table mapping `wire -> &[SeqWordMask]`.
#[derive(Clone, Debug)]
pub(crate) struct SeqWordCsrIndex {
    pub offsets: Vec<u32>,
    pub targets: Vec<SeqWordMask>,
}

impl SeqWordCsrIndex {
    pub(crate) fn from_edges(num_keys: usize, mut edges: Vec<SeqCsrEdge>) -> Self {
        edges.sort_unstable();
        edges.dedup();
        let mut offsets = vec![0u32; num_keys + 1];
        let mut targets: Vec<SeqWordMask> = Vec::new();
        let mut i = 0usize;
        let mut next_key = 0usize;
        while i < edges.len() {
            let key = edges[i].key as usize;
            while next_key <= key {
                offsets[next_key] = targets.len() as u32;
                next_key += 1;
            }
            let mut j = i + 1;
            while j < edges.len() && edges[j].key as usize == key {
                j += 1;
            }
            let mut cur_q = edges[i].target.queue_idx;
            let mut cur_word = edges[i].target.local_idx >> WORD_BITS_SHIFT;
            let mut cur_mask = 1u64 << ((edges[i].target.local_idx as usize) & WORD_BITS_MASK);
            for e in &edges[i + 1..j] {
                let q = e.target.queue_idx;
                let w = e.target.local_idx >> WORD_BITS_SHIFT;
                let b = 1u64 << ((e.target.local_idx as usize) & WORD_BITS_MASK);
                if q == cur_q && w == cur_word {
                    cur_mask |= b;
                } else {
                    targets.push(SeqWordMask {
                        queue_idx: cur_q,
                        word_idx: cur_word,
                        mask: cur_mask,
                    });
                    cur_q = q;
                    cur_word = w;
                    cur_mask = b;
                }
            }
            targets.push(SeqWordMask {
                queue_idx: cur_q,
                word_idx: cur_word,
                mask: cur_mask,
            });
            i = j;
        }
        while next_key <= num_keys {
            offsets[next_key] = targets.len() as u32;
            next_key += 1;
        }
        Self { offsets, targets }
    }

    #[inline(always)]
    pub(crate) fn slice(&self, key: usize) -> &[SeqWordMask] {
        let start = self.offsets[key] as usize;
        let end = self.offsets[key + 1] as usize;
        &self.targets[start..end]
    }
}

/// Per-clock-edge contiguous queue of flip-flops with its own dirty bitset.
#[derive(Clone, Debug)]
pub(crate) struct DffEdgeQueue {
    pub dffs: Vec<FastDff>,
    pub dirty: TwoLevelBitset,
}

/// Entry inside a per-clock-edge `DP16KD` queue with precomputed port hit flags.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BramQueueEntry {
    pub bram_idx: u32,
    pub hit_a: bool,
    pub hit_b: bool,
}

/// Per-clock-edge contiguous queue of `DP16KD` block RAMs with its own dirty bitset.
#[derive(Clone, Debug)]
pub(crate) struct BramEdgeQueue {
    pub entries: Vec<BramQueueEntry>,
    pub dirty: TwoLevelBitset,
}

/// Up to two clock-edge queue locations owned by a single `DP16KD` (port A and port B).
#[derive(Clone, Copy, Debug)]
pub(crate) struct BramQueueLocs {
    pub port_a: SeqFanoutTarget,
    pub port_b: SeqFanoutTarget,
}

/// Complete static fanout graph from compact wire IDs to combinational and sequential consumers.
#[derive(Clone, Debug)]
pub(crate) struct WireFanout {
    pub flags: Vec<u8>,
    pub comb_inline: Vec<u32>,
    pub comb_word_ranges: Vec<CsrRange>,
    pub comb_word_masks: Vec<CombWordMask>,
    pub dff: SeqWordCsrIndex,
    pub bram: SeqWordCsrIndex,
}

/// Non-combinational mutable dirty targets updated off the hot combinational path.
pub(crate) struct NonCombDirtyTargets<'a> {
    pub dff_queues: &'a mut [DffEdgeQueue],
    pub bram_queues: &'a mut [BramEdgeQueue],
    pub async_rst_dirty: &'a mut bool,
    pub pll_dirty: &'a mut bool,
}

/// Mutable dirty-state bundle updated whenever any signal wire flips value.
pub(crate) struct DirtyTargets<'a> {
    pub dirty_l0: &'a mut [u64],
    pub dirty_l1: &'a mut [u64],
    pub non_comb: NonCombDirtyTargets<'a>,
}

/// Notify all combinational and sequential consumers of a wire that changed value.
#[inline(always)]
pub(crate) fn notify_wire_changed(wire: WireId, fanout: &WireFanout, dst: &mut DirtyTargets<'_>) {
    let w = wire as usize;
    let entry = fanout.comb_inline[w];
    if entry != COMB_INLINE_NONE {
        if (entry & COMB_INLINE_MULTI_TAG) == 0 {
            set_bitset_bit(dst.dirty_l0, dst.dirty_l1, entry - 1);
        } else {
            let r = fanout.comb_word_ranges[(entry & COMB_INLINE_INDEX_MASK) as usize];
            for &m in &fanout.comb_word_masks[r.start as usize..r.end as usize] {
                set_bitset_word_mask(dst.dirty_l0, dst.dirty_l1, m.word as usize, m.mask);
            }
        }
    }
    let flags = fanout.flags[w];
    if (flags & WIRE_FLAG_NON_COMB_MASK) != 0 {
        notify_wire_non_comb(w, flags, fanout, &mut dst.non_comb);
    }
}

/// Notify only non-combinational consumers of a wire that changed during a full combinational pass.
#[inline(always)]
pub(crate) fn notify_wire_non_comb_if_any(
    wire: WireId,
    fanout: &WireFanout,
    non_comb: &mut NonCombDirtyTargets<'_>,
) {
    let w = wire as usize;
    let flags = fanout.flags[w];
    if (flags & WIRE_FLAG_NON_COMB_MASK) != 0 {
        notify_wire_non_comb(w, flags, fanout, non_comb);
    }
}

#[cold]
#[inline(never)]
pub(crate) fn notify_wire_non_comb(
    w: usize,
    flags: u8,
    fanout: &WireFanout,
    non_comb: &mut NonCombDirtyTargets<'_>,
) {
    if (flags & WIRE_FLAG_HAS_DFF) != 0 {
        for &m in fanout.dff.slice(w) {
            let q = &mut non_comb.dff_queues[m.queue_idx as usize].dirty;
            set_bitset_word_mask(&mut q.l0, &mut q.l1, m.word_idx as usize, m.mask);
        }
    }
    if (flags & WIRE_FLAG_HAS_BRAM) != 0 {
        for &m in fanout.bram.slice(w) {
            let q = &mut non_comb.bram_queues[m.queue_idx as usize].dirty;
            set_bitset_word_mask(&mut q.l0, &mut q.l1, m.word_idx as usize, m.mask);
        }
    }
    if (flags & WIRE_FLAG_ASYNC_RST) != 0 {
        *non_comb.async_rst_dirty = true;
    }
    if (flags & WIRE_FLAG_PLL) != 0 {
        *non_comb.pll_dirty = true;
    }
}
