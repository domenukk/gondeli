// SPDX-License-Identifier: MIT OR Apache-2.0
//! `#![no_std]` masked-byte, nibble-wildcard, and multi-pattern binary scanner.
//!
//! Supports IDA/YARA-style hexadecimal pattern strings (`"48 89 ?? 4? c3"`, optional `0x`
//! prefixes, arbitrary whitespace, and explicit `(byte, mask)` construction) with:
//! - Rare-byte-anchored SWAR (`u64`) 8-byte-at-a-time single-pattern scanning ([`BytePattern`]).
//! - Bounded Aho-Corasick exact-run automation combined with 1-byte / masked-nibble bucket
//!   dispatch for deterministic multi-pattern scanning ([`PatternSet`]).

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use serde::{Deserialize, Serialize};

use crate::db::ProgramView;
use crate::id::Address;
use crate::memory::{MemoryImage, Perms};

/// Maximum byte length permitted in a single [`BytePattern`].
pub const MAX_PATTERN_LEN: usize = 4_096;

/// Maximum number of patterns permitted in a single [`PatternSet`].
pub const MAX_PATTERN_SET_PATTERNS: usize = 4_096;

/// Default maximum match cap for [`ScanOptions`].
pub const DEFAULT_MAX_MATCHES: usize = 65_536;

/// Maximum Aho-Corasick trie states allocated inside a [`PatternSet`].
const MAX_AC_STATES: usize = 65_536;

/// Maximum exact sub-run length indexed into the Aho-Corasick automaton per pattern.
const MAX_AC_RUN_LEN: usize = 64;

/// Number of possible byte values (`0..=255`).
const BYTE_SPACE_SIZE: usize = 256;

/// Full-byte exact mask (`0xff`).
const FULL_BYTE_MASK: u8 = 0xff;

/// Low-nibble bitmask (`0x0f`).
const LO_NIBBLE_MASK: u8 = 0x0f;

/// Bit shift placing the high nibble in bits `7..=4`.
const HI_NIBBLE_SHIFT: u32 = 4;

/// Number of bytes processed per SWAR `u64` word.
const SWAR_WORD_BYTES: usize = 8;

/// Bit shift converting a byte-lane bit index (`0, 8, 16, ...`) to a byte offset (`0..8`).
const BITS_PER_BYTE_SHIFT: u32 = 3;

/// Low bit set in every byte lane (`0x0101_0101_0101_0101`) for SWAR zero-byte detection.
const SWAR_LO_ONES: u64 = 0x0101_0101_0101_0101;

/// High bit set in every byte lane (`0x8080_8080_8080_8080`) for SWAR zero-byte detection.
const SWAR_HI_BITS: u64 = 0x8080_8080_8080_8080;

/// Rarity score for common binary/code bytes (zero, sign-extension, padding, common opcodes).
const RARITY_VERY_COMMON: u8 = 1;
/// Rarity score for moderately frequent instruction/ASCII bytes.
const RARITY_COMMON: u8 = 3;
/// Rarity score for typical unconstrained bytes.
const RARITY_NORMAL: u8 = 6;

/// Errors produced when parsing or constructing [`BytePattern`] or [`PatternSet`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PatternError {
    /// Pattern string or atom slice contained zero bytes.
    #[error("byte pattern must not be empty")]
    Empty,

    /// Pattern contained no constrained bits (every mask byte was `0x00`).
    #[error("byte pattern must constrain at least one bit (all-wildcard pattern rejected)")]
    AllWildcard,

    /// Pattern byte length exceeded [`MAX_PATTERN_LEN`].
    #[error("byte pattern length {len} exceeds maximum {max}")]
    TooLong {
        /// Supplied pattern length in bytes.
        len: usize,
        /// Configured maximum length.
        max: usize,
    },

    /// Token contained an odd number of hexadecimal/wildcard nibbles.
    #[error("byte pattern token `{token}` has an odd number of nibbles")]
    OddNibbles {
        /// Offending token text.
        token: String,
    },

    /// Token contained a non-hexadecimal, non-wildcard character.
    #[error("byte pattern token `{token}` contains invalid hexadecimal characters")]
    InvalidHex {
        /// Offending token text.
        token: String,
    },

    /// `bytes.len()` did not equal `masks.len()` in [`BytePattern::from_bytes_and_masks`].
    #[error("pattern bytes length ({bytes_len}) does not match masks length ({masks_len})")]
    LengthMismatch {
        /// Length of the byte slice.
        bytes_len: usize,
        /// Length of the mask slice.
        masks_len: usize,
    },

    /// Pattern count in [`PatternSet`] exceeded [`MAX_PATTERN_SET_PATTERNS`].
    #[error("pattern set count {count} exceeds maximum {max}")]
    PatternSetTooLarge {
        /// Supplied number of patterns.
        count: usize,
        /// Configured maximum count.
        max: usize,
    },
}

/// One masked byte atom matching candidate byte `b` iff `(b & mask) == (byte & mask)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MaskedByte {
    /// Canonicalized target byte (`byte & mask`).
    pub byte: u8,
    /// Bitmask of constrained bits (`0x00` = wildcard, `0xff` = exact byte).
    pub mask: u8,
}

impl MaskedByte {
    /// Construct a canonicalized [`MaskedByte`] with `byte = byte & mask`.
    #[inline]
    #[must_use]
    pub const fn new(byte: u8, mask: u8) -> Self {
        Self {
            byte: byte & mask,
            mask,
        }
    }

    /// Construct an exact byte matcher (`mask == 0xff`).
    #[inline]
    #[must_use]
    pub const fn exact(byte: u8) -> Self {
        Self {
            byte,
            mask: FULL_BYTE_MASK,
        }
    }

    /// Construct a full-byte wildcard (`mask == 0x00`).
    #[inline]
    #[must_use]
    pub const fn wildcard() -> Self {
        Self { byte: 0, mask: 0 }
    }

    /// Return `true` when `candidate` satisfies `(candidate & self.mask) == self.byte`.
    #[inline]
    #[must_use]
    pub const fn matches(self, candidate: u8) -> bool {
        (candidate & self.mask) == self.byte
    }

    /// Return `true` when all 8 bits are constrained (`mask == 0xff`).
    #[inline]
    #[must_use]
    pub const fn is_exact(self) -> bool {
        self.mask == FULL_BYTE_MASK
    }
}

/// Filtering and capping options for memory and slice pattern scans.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScanOptions {
    /// Restrict [`MemoryImage`] / [`ProgramView`] scans to segments carrying [`Perms::EXECUTE`].
    pub executable_only: bool,
    /// Stop once at most `max_matches` deterministic matches have been collected.
    pub max_matches: usize,
    /// Required byte alignment of matched addresses (`0` or `1` disables alignment filtering).
    pub align: usize,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            executable_only: false,
            max_matches: DEFAULT_MAX_MATCHES,
            align: 1,
        }
    }
}

/// One deterministic pattern match recorded during a scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PatternMatch {
    /// Zero-based index of the matched pattern (`0` for single-[`BytePattern`] scans).
    pub pattern_id: usize,
    /// Virtual address (or base-adjusted offset) of the match start.
    pub addr: Address,
    /// Matched pattern length in bytes.
    pub len: usize,
}

/// Precomputed anchor atom used by the SWAR fast path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AnchorCheck {
    offset: usize,
    byte: u8,
    mask: u8,
}

/// Compiled masked-byte/nibble pattern with rare-byte SWAR anchor metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BytePattern {
    atoms: Vec<MaskedByte>,
    primary_anchor: AnchorCheck,
    secondary_anchor: Option<AnchorCheck>,
    remaining_checks: Vec<AnchorCheck>,
}

impl BytePattern {
    /// Parse a whitespace-separated hexadecimal pattern string.
    ///
    /// Supported tokens:
    /// - Exact bytes: `"48"`, `"c3"`, `"0x48"`, or contiguous even-length runs like `"4889e5"`.
    /// - Full-byte wildcards: `"??"`, `"**"`.
    /// - Masked nibbles: `"4?"`, `"?4"`, `"0x4?"`, `"a*"`.
    ///
    /// Fails loudly on empty input, odd nibble counts, non-hex characters, patterns longer than
    /// [`MAX_PATTERN_LEN`], or all-wildcard patterns with zero constrained bits.
    pub fn parse(spec: &str) -> Result<Self, PatternError> {
        let mut atoms = Vec::new();
        for raw_token in spec.split_ascii_whitespace() {
            let token = raw_token
                .strip_prefix("0x")
                .or_else(|| raw_token.strip_prefix("0X"))
                .unwrap_or(raw_token);
            let bytes = token.as_bytes();
            if bytes.is_empty() {
                return Err(PatternError::InvalidHex {
                    token: raw_token.to_string(),
                });
            }
            if !bytes.len().is_multiple_of(2) {
                return Err(PatternError::OddNibbles {
                    token: raw_token.to_string(),
                });
            }
            let (pairs, _) = bytes.as_chunks::<2>();
            for pair in pairs {
                let hi = parse_nibble(pair[0], raw_token)?;
                let lo = parse_nibble(pair[1], raw_token)?;
                let byte = (hi.val << HI_NIBBLE_SHIFT) | lo.val;
                let mask = (hi.mask << HI_NIBBLE_SHIFT) | lo.mask;
                atoms.push(MaskedByte::new(byte, mask));
                if atoms.len() > MAX_PATTERN_LEN {
                    return Err(PatternError::TooLong {
                        len: atoms.len(),
                        max: MAX_PATTERN_LEN,
                    });
                }
            }
        }
        Self::from_masked(&atoms)
    }

    /// Construct a [`BytePattern`] matching an exact byte slice (`mask == 0xff` everywhere).
    pub fn from_exact(bytes: &[u8]) -> Result<Self, PatternError> {
        if bytes.is_empty() {
            return Err(PatternError::Empty);
        }
        if bytes.len() > MAX_PATTERN_LEN {
            return Err(PatternError::TooLong {
                len: bytes.len(),
                max: MAX_PATTERN_LEN,
            });
        }
        let atoms: Vec<MaskedByte> = bytes.iter().copied().map(MaskedByte::exact).collect();
        Self::build(atoms)
    }

    /// Construct a [`BytePattern`] from parallel `bytes` and `masks` slices.
    pub fn from_bytes_and_masks(bytes: &[u8], masks: &[u8]) -> Result<Self, PatternError> {
        if bytes.len() != masks.len() {
            return Err(PatternError::LengthMismatch {
                bytes_len: bytes.len(),
                masks_len: masks.len(),
            });
        }
        if bytes.is_empty() {
            return Err(PatternError::Empty);
        }
        if bytes.len() > MAX_PATTERN_LEN {
            return Err(PatternError::TooLong {
                len: bytes.len(),
                max: MAX_PATTERN_LEN,
            });
        }
        let atoms: Vec<MaskedByte> = bytes
            .iter()
            .zip(masks.iter())
            .map(|(&b, &m)| MaskedByte::new(b, m))
            .collect();
        Self::build(atoms)
    }

    /// Construct a [`BytePattern`] from explicit [`MaskedByte`] atoms.
    pub fn from_masked(atoms: &[MaskedByte]) -> Result<Self, PatternError> {
        if atoms.is_empty() {
            return Err(PatternError::Empty);
        }
        if atoms.len() > MAX_PATTERN_LEN {
            return Err(PatternError::TooLong {
                len: atoms.len(),
                max: MAX_PATTERN_LEN,
            });
        }
        let normalized: Vec<MaskedByte> = atoms
            .iter()
            .map(|a| MaskedByte::new(a.byte, a.mask))
            .collect();
        Self::build(normalized)
    }

    fn build(atoms: Vec<MaskedByte>) -> Result<Self, PatternError> {
        let mut constrained: Vec<AnchorCheck> = atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| a.mask != 0)
            .map(|(offset, a)| AnchorCheck {
                offset,
                byte: a.byte,
                mask: a.mask,
            })
            .collect();
        if constrained.is_empty() {
            return Err(PatternError::AllWildcard);
        }
        constrained.sort_by(|a, b| {
            anchor_score(*b)
                .cmp(&anchor_score(*a))
                .then_with(|| a.offset.cmp(&b.offset))
        });
        let primary_anchor = constrained[0];
        let secondary_anchor = constrained.get(1).copied();
        let skip = if secondary_anchor.is_some() { 2 } else { 1 };
        let remaining_checks = constrained[skip..].to_vec();
        Ok(Self {
            atoms,
            primary_anchor,
            secondary_anchor,
            remaining_checks,
        })
    }

    /// Return the pattern length in bytes (`1..=MAX_PATTERN_LEN`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.atoms.len()
    }

    /// Always returns `false` because empty patterns are rejected at construction time.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    /// Borrow the canonicalized [`MaskedByte`] slice.
    #[inline]
    #[must_use]
    pub fn atoms(&self) -> &[MaskedByte] {
        &self.atoms
    }

    /// Return `true` when this pattern matches `haystack` starting at `offset`.
    #[inline]
    #[must_use]
    pub fn matches_at(&self, haystack: &[u8], offset: usize) -> bool {
        let Some(end) = offset.checked_add(self.atoms.len()) else {
            return false;
        };
        if end > haystack.len() {
            return false;
        }
        let window = &haystack[offset..end];
        if (window[self.primary_anchor.offset] & self.primary_anchor.mask)
            != self.primary_anchor.byte
        {
            return false;
        }
        if let Some(sec) = self.secondary_anchor
            && (window[sec.offset] & sec.mask) != sec.byte
        {
            return false;
        }
        self.verify_remaining(window)
    }

    /// Find the first offset in `haystack` matching this pattern, if any.
    #[must_use]
    pub fn find_first(&self, haystack: &[u8]) -> Option<usize> {
        let opts = ScanOptions {
            executable_only: false,
            max_matches: 1,
            align: 1,
        };
        let mut out = Vec::with_capacity(1);
        self.scan_slice_into(haystack, 0, opts, &mut out);
        out.first().copied()
    }

    /// Find all matching offsets in `haystack` in ascending order (up to [`DEFAULT_MAX_MATCHES`]).
    #[must_use]
    pub fn find_all(&self, haystack: &[u8]) -> Vec<usize> {
        let mut out = Vec::new();
        self.scan_slice_into(haystack, 0, ScanOptions::default(), &mut out);
        out
    }

    /// Find matching offsets in `haystack` honoring `opts.align` (relative to `base_offset`) and
    /// `opts.max_matches`.
    #[must_use]
    pub fn find_all_with_options(
        &self,
        haystack: &[u8],
        base_offset: u64,
        opts: ScanOptions,
    ) -> Vec<usize> {
        let mut out = Vec::new();
        self.scan_slice_into(haystack, base_offset, opts, &mut out);
        out
    }

    /// Scan all eligible initialized segments of `image` in deterministic `(space, start)` order.
    #[must_use]
    pub fn find_in_image(&self, image: &MemoryImage, opts: ScanOptions) -> Vec<PatternMatch> {
        if opts.max_matches == 0 {
            return Vec::new();
        }
        let mut matches = Vec::new();
        let mut local_hits = Vec::new();
        for seg in image.segments() {
            if matches.len() >= opts.max_matches {
                break;
            }
            if !segment_eligible(seg.perms, opts.executable_only) {
                continue;
            }
            let remaining = opts.max_matches - matches.len();
            let seg_opts = ScanOptions {
                executable_only: opts.executable_only,
                max_matches: remaining,
                align: opts.align,
            };
            local_hits.clear();
            self.scan_slice_into(
                seg.bytes.as_ref(),
                seg.range.start,
                seg_opts,
                &mut local_hits,
            );
            for &off in &local_hits {
                matches.push(PatternMatch {
                    pattern_id: 0,
                    addr: Address::new(seg.range.space, seg.range.start.wrapping_add(off as u64)),
                    len: self.atoms.len(),
                });
            }
        }
        matches
    }

    /// Scan all eligible initialized segments of `view` in deterministic `(space, start)` order.
    #[must_use]
    pub fn find_in_memory(&self, view: &ProgramView, opts: ScanOptions) -> Vec<PatternMatch> {
        self.find_in_image(view.memory(), opts)
    }

    #[inline]
    fn verify_remaining(&self, window: &[u8]) -> bool {
        for chk in &self.remaining_checks {
            if (window[chk.offset] & chk.mask) != chk.byte {
                return false;
            }
        }
        true
    }

    fn scan_slice_into(
        &self,
        haystack: &[u8],
        base_offset: u64,
        opts: ScanOptions,
        out: &mut Vec<usize>,
    ) {
        let pat_len = self.atoms.len();
        if opts.max_matches == 0 || haystack.len() < pat_len {
            return;
        }
        let anchor = self.primary_anchor;
        let search_start = anchor.offset;
        let search_end = haystack.len() - pat_len + anchor.offset + 1;
        let align = opts.align.max(1) as u64;
        let check_align = align > 1;
        let exact_anchor = anchor.mask == FULL_BYTE_MASK;
        let splat_val = u64::from_le_bytes([anchor.byte; SWAR_WORD_BYTES]);
        let splat_mask = u64::from_le_bytes([anchor.mask; SWAR_WORD_BYTES]);

        let mut pos = search_start;
        while pos + SWAR_WORD_BYTES <= search_end {
            let word = u64::from_le_bytes([
                haystack[pos],
                haystack[pos + 1],
                haystack[pos + 2],
                haystack[pos + 3],
                haystack[pos + 4],
                haystack[pos + 5],
                haystack[pos + 6],
                haystack[pos + 7],
            ]);
            let xor = if exact_anchor {
                word ^ splat_val
            } else {
                (word & splat_mask) ^ splat_val
            };
            let mut hits = xor.wrapping_sub(SWAR_LO_ONES) & !xor & SWAR_HI_BITS;
            while hits != 0 {
                let lane = (hits.trailing_zeros() >> BITS_PER_BYTE_SHIFT) as usize;
                let cand = pos + lane - anchor.offset;
                if self.accept_candidate(haystack, cand, base_offset, align, check_align) {
                    out.push(cand);
                    if out.len() >= opts.max_matches {
                        return;
                    }
                }
                hits &= hits - 1;
            }
            pos += SWAR_WORD_BYTES;
        }

        while pos < search_end {
            if (haystack[pos] & anchor.mask) == anchor.byte {
                let cand = pos - anchor.offset;
                if self.accept_candidate(haystack, cand, base_offset, align, check_align) {
                    out.push(cand);
                    if out.len() >= opts.max_matches {
                        return;
                    }
                }
            }
            pos += 1;
        }
    }

    #[inline]
    fn accept_candidate(
        &self,
        haystack: &[u8],
        cand: usize,
        base_offset: u64,
        align: u64,
        check_align: bool,
    ) -> bool {
        let Some(addr_offset) = base_offset.checked_add(cand as u64) else {
            return false;
        };
        if check_align && !addr_offset.is_multiple_of(align) {
            return false;
        }
        let window = &haystack[cand..cand + self.atoms.len()];
        if let Some(sec) = self.secondary_anchor
            && (window[sec.offset] & sec.mask) != sec.byte
        {
            return false;
        }
        self.verify_remaining(window)
    }

    fn longest_exact_run(&self) -> Option<ExactRun> {
        let mut best: Option<ExactRun> = None;
        let mut cur_start = 0usize;
        let mut cur_len = 0usize;
        for (idx, atom) in self.atoms.iter().enumerate() {
            if atom.is_exact() {
                if cur_len == 0 {
                    cur_start = idx;
                }
                cur_len += 1;
                let capped = cur_len.min(MAX_AC_RUN_LEN);
                let replace = match best {
                    None => true,
                    Some(prev) => capped > prev.len,
                };
                if replace {
                    best = Some(ExactRun {
                        start: cur_start,
                        len: capped,
                    });
                }
            } else {
                cur_len = 0;
            }
        }
        best
    }
}

#[derive(Clone, Copy, Debug)]
struct ExactRun {
    start: usize,
    len: usize,
}

#[derive(Clone, Copy, Debug)]
struct AcEdge {
    byte: u8,
    next: u32,
}

#[derive(Clone, Copy, Debug)]
struct AcMatchEntry {
    pattern_id: usize,
    run_end: usize,
}

#[derive(Clone, Debug, Default)]
struct AcNode {
    edges: Vec<AcEdge>,
    fail: u32,
    output_link: u32,
    matches: Vec<AcMatchEntry>,
}

impl AcNode {
    #[inline]
    fn child(&self, byte: u8) -> Option<u32> {
        match self.edges.binary_search_by_key(&byte, |e| e.byte) {
            Ok(idx) => Some(self.edges[idx].next),
            Err(_ins) => None,
        }
    }

    fn insert_child(&mut self, byte: u8, next: u32) {
        match self.edges.binary_search_by_key(&byte, |e| e.byte) {
            Ok(idx) => self.edges[idx].next = next,
            Err(idx) => self.edges.insert(idx, AcEdge { byte, next }),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DispatchEntry {
    pattern_id: usize,
    anchor_offset: usize,
}

/// Deterministic multi-pattern masked-byte scanner backed by bounded Aho-Corasick exact-run
/// matching and 1-byte / masked-nibble bucket dispatch.
#[derive(Clone, Debug)]
pub struct PatternSet {
    patterns: Vec<BytePattern>,
    max_pattern_len: usize,
    has_ac_patterns: bool,
    ac_root_next: [u32; BYTE_SPACE_SIZE],
    ac_nodes: Vec<AcNode>,
    has_dispatch_patterns: bool,
    dispatch_buckets: Box<[Vec<DispatchEntry>; BYTE_SPACE_SIZE]>,
}

impl Default for PatternSet {
    fn default() -> Self {
        Self::new()
    }
}

impl PatternSet {
    /// Construct an empty [`PatternSet`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            patterns: Vec::new(),
            max_pattern_len: 0,
            has_ac_patterns: false,
            ac_root_next: [0u32; BYTE_SPACE_SIZE],
            ac_nodes: vec![AcNode::default()],
            has_dispatch_patterns: false,
            dispatch_buckets: empty_dispatch_buckets(),
        }
    }

    /// Compile a [`PatternSet`] from an ordered list of [`BytePattern`]s.
    ///
    /// Pattern indices (`0..patterns.len()`) are reported in [`PatternMatch::pattern_id`].
    pub fn from_patterns(patterns: Vec<BytePattern>) -> Result<Self, PatternError> {
        if patterns.len() > MAX_PATTERN_SET_PATTERNS {
            return Err(PatternError::PatternSetTooLarge {
                count: patterns.len(),
                max: MAX_PATTERN_SET_PATTERNS,
            });
        }
        let mut max_pattern_len = 0usize;
        let mut ac_nodes = vec![AcNode::default()];
        let mut has_ac_patterns = false;
        let mut dispatch_buckets = empty_dispatch_buckets();
        let mut has_dispatch_patterns = false;

        for (pattern_id, pat) in patterns.iter().enumerate() {
            max_pattern_len = max_pattern_len.max(pat.len());
            let use_ac = pat.longest_exact_run().filter(|run| {
                run.len >= 2 && ac_nodes.len().saturating_add(run.len) <= MAX_AC_STATES
            });
            if let Some(run) = use_ac {
                has_ac_patterns = true;
                let mut state = 0usize;
                for atom in &pat.atoms[run.start..run.start + run.len] {
                    let b = atom.byte;
                    if let Some(next) = ac_nodes[state].child(b) {
                        state = next as usize;
                    } else {
                        let next_id = ac_nodes.len() as u32;
                        ac_nodes.push(AcNode::default());
                        ac_nodes[state].insert_child(b, next_id);
                        state = next_id as usize;
                    }
                }
                ac_nodes[state].matches.push(AcMatchEntry {
                    pattern_id,
                    run_end: run.start + run.len,
                });
            } else {
                has_dispatch_patterns = true;
                let anchor = pat.primary_anchor;
                let entry = DispatchEntry {
                    pattern_id,
                    anchor_offset: anchor.offset,
                };
                for b in 0u8..=u8::MAX {
                    if (b & anchor.mask) == anchor.byte {
                        dispatch_buckets[usize::from(b)].push(entry);
                    }
                }
            }
        }

        let mut ac_root_next = [0u32; BYTE_SPACE_SIZE];
        if has_ac_patterns {
            build_ac_failure_links(&mut ac_nodes, &mut ac_root_next);
        }

        Ok(Self {
            patterns,
            max_pattern_len,
            has_ac_patterns,
            ac_root_next,
            ac_nodes,
            has_dispatch_patterns,
            dispatch_buckets,
        })
    }

    /// Parse and compile a slice of pattern strings into a [`PatternSet`].
    pub fn parse_all(specs: &[&str]) -> Result<Self, PatternError> {
        if specs.len() > MAX_PATTERN_SET_PATTERNS {
            return Err(PatternError::PatternSetTooLarge {
                count: specs.len(),
                max: MAX_PATTERN_SET_PATTERNS,
            });
        }
        let mut patterns = Vec::with_capacity(specs.len());
        for &spec in specs {
            patterns.push(BytePattern::parse(spec)?);
        }
        Self::from_patterns(patterns)
    }

    /// Return the number of compiled patterns in this set.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.patterns.len()
    }

    /// Return `true` when this set contains zero patterns.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    /// Borrow the compiled patterns in ID order.
    #[inline]
    #[must_use]
    pub fn patterns(&self) -> &[BytePattern] {
        &self.patterns
    }

    /// Scan `haystack` for all patterns in this set, returning matches sorted deterministically by
    /// `(addr, pattern_id)`.
    #[must_use]
    pub fn find_all(&self, haystack: &[u8], base: Address, opts: ScanOptions) -> Vec<PatternMatch> {
        let mut out = Vec::new();
        self.scan_slice_into(haystack, base, opts, &mut out);
        out
    }

    /// Scan all eligible initialized segments of `image` in deterministic `(space, start)` order.
    #[must_use]
    pub fn find_in_image(&self, image: &MemoryImage, opts: ScanOptions) -> Vec<PatternMatch> {
        if opts.max_matches == 0 || self.patterns.is_empty() {
            return Vec::new();
        }
        let mut all = Vec::new();
        for seg in image.segments() {
            if all.len() >= opts.max_matches {
                break;
            }
            if !segment_eligible(seg.perms, opts.executable_only) {
                continue;
            }
            let remaining = opts.max_matches - all.len();
            let seg_opts = ScanOptions {
                executable_only: opts.executable_only,
                max_matches: remaining,
                align: opts.align,
            };
            self.scan_slice_into(
                seg.bytes.as_ref(),
                seg.range.start_addr(),
                seg_opts,
                &mut all,
            );
        }
        all
    }

    /// Scan all eligible initialized segments of `view` in deterministic `(space, start)` order.
    #[must_use]
    pub fn find_in_memory(&self, view: &ProgramView, opts: ScanOptions) -> Vec<PatternMatch> {
        self.find_in_image(view.memory(), opts)
    }

    fn scan_slice_into(
        &self,
        haystack: &[u8],
        base: Address,
        opts: ScanOptions,
        out: &mut Vec<PatternMatch>,
    ) {
        if opts.max_matches == 0 || self.patterns.is_empty() || haystack.is_empty() {
            return;
        }
        let align = opts.align.max(1) as u64;
        let mut ctx = ScanCtx {
            base,
            align,
            check_align: align > 1,
            cutoff_start: None,
        };
        let mut raw_hits: Vec<PatternMatch> = Vec::new();
        let mut state = 0usize;

        for (pos, &b) in haystack.iter().enumerate() {
            if let Some(limit_start) = ctx.cutoff_start
                && pos.saturating_sub(self.max_pattern_len) > limit_start
            {
                break;
            }
            if self.has_ac_patterns {
                state = self.ac_step(state, b);
                let mut cur = state;
                while cur != 0 {
                    let node = &self.ac_nodes[cur];
                    for entry in &node.matches {
                        if pos + 1 >= entry.run_end {
                            let start = pos + 1 - entry.run_end;
                            self.record_hit_if_valid(
                                haystack,
                                ctx,
                                start,
                                entry.pattern_id,
                                &mut raw_hits,
                            );
                        }
                    }
                    cur = node.output_link as usize;
                }
            }
            if self.has_dispatch_patterns {
                for entry in &self.dispatch_buckets[usize::from(b)] {
                    if pos >= entry.anchor_offset {
                        let start = pos - entry.anchor_offset;
                        self.record_hit_if_valid(
                            haystack,
                            ctx,
                            start,
                            entry.pattern_id,
                            &mut raw_hits,
                        );
                    }
                }
            }
            let compact_threshold = if ctx.cutoff_start.is_none() {
                opts.max_matches
            } else {
                opts.max_matches.saturating_mul(2)
            };
            if raw_hits.len() >= compact_threshold {
                raw_hits.sort_by(|a, b| {
                    a.addr
                        .cmp(&b.addr)
                        .then_with(|| a.pattern_id.cmp(&b.pattern_id))
                });
                raw_hits.dedup();
                if raw_hits.len() >= opts.max_matches {
                    raw_hits.truncate(opts.max_matches);
                    let max_kept = raw_hits[opts.max_matches - 1].addr.offset;
                    ctx.cutoff_start = Some((max_kept - base.offset) as usize);
                }
            }
        }

        raw_hits.sort_by(|a, b| {
            a.addr
                .cmp(&b.addr)
                .then_with(|| a.pattern_id.cmp(&b.pattern_id))
        });
        raw_hits.dedup();
        raw_hits.truncate(opts.max_matches);
        out.extend(raw_hits);
    }

    #[inline]
    fn ac_step(&self, mut state: usize, byte: u8) -> usize {
        if state == 0 {
            return self.ac_root_next[usize::from(byte)] as usize;
        }
        loop {
            if let Some(next) = self.ac_nodes[state].child(byte) {
                return next as usize;
            }
            state = self.ac_nodes[state].fail as usize;
            if state == 0 {
                return self.ac_root_next[usize::from(byte)] as usize;
            }
        }
    }

    #[inline]
    fn record_hit_if_valid(
        &self,
        haystack: &[u8],
        ctx: ScanCtx,
        start: usize,
        pattern_id: usize,
        hits: &mut Vec<PatternMatch>,
    ) {
        if let Some(limit) = ctx.cutoff_start
            && start > limit
        {
            return;
        }
        let Some(addr_offset) = ctx.base.offset.checked_add(start as u64) else {
            return;
        };
        if ctx.check_align && !addr_offset.is_multiple_of(ctx.align) {
            return;
        }
        let pat = &self.patterns[pattern_id];
        if pat.matches_at(haystack, start) {
            hits.push(PatternMatch {
                pattern_id,
                addr: Address::new(ctx.base.space, addr_offset),
                len: pat.len(),
            });
        }
    }
}

#[derive(Clone, Copy)]
struct ScanCtx {
    base: Address,
    align: u64,
    check_align: bool,
    cutoff_start: Option<usize>,
}

fn build_ac_failure_links(nodes: &mut [AcNode], root_next: &mut [u32; BYTE_SPACE_SIZE]) {
    let mut queue = VecDeque::new();
    let root_edges: Vec<AcEdge> = nodes[0].edges.clone();
    for edge in root_edges {
        root_next[usize::from(edge.byte)] = edge.next;
        nodes[edge.next as usize].fail = 0;
        nodes[edge.next as usize].output_link = 0;
        queue.push_back(edge.next as usize);
    }
    while let Some(state) = queue.pop_front() {
        let edges: Vec<AcEdge> = nodes[state].edges.clone();
        for edge in edges {
            let mut fail = nodes[state].fail as usize;
            let next_fail = loop {
                if let Some(target) = nodes[fail].child(edge.byte) {
                    break target;
                }
                if fail == 0 {
                    break root_next[usize::from(edge.byte)];
                }
                fail = nodes[fail].fail as usize;
            };
            let child = edge.next as usize;
            nodes[child].fail = next_fail;
            let fail_idx = next_fail as usize;
            nodes[child].output_link = if !nodes[fail_idx].matches.is_empty() {
                next_fail
            } else {
                nodes[fail_idx].output_link
            };
            queue.push_back(child);
        }
    }
}

fn empty_dispatch_buckets() -> Box<[Vec<DispatchEntry>; BYTE_SPACE_SIZE]> {
    Box::new(core::array::from_fn(|_| Vec::new()))
}

#[inline]
const fn segment_eligible(perms: Perms, executable_only: bool) -> bool {
    perms.contains(Perms::READ) && (!executable_only || perms.contains(Perms::EXECUTE))
}

#[inline]
const fn anchor_score(anchor: AnchorCheck) -> u16 {
    let bits = anchor.mask.count_ones() as u16;
    let byte_rarity = if anchor.mask == FULL_BYTE_MASK {
        byte_rarity_rank(anchor.byte) as u16
    } else {
        RARITY_NORMAL as u16
    };
    (bits << 4) | byte_rarity
}

#[inline]
const fn byte_rarity_rank(b: u8) -> u8 {
    match b {
        0x00 | 0xff | 0x90 | 0xcc | 0x48 | 0x89 | 0x01 | 0x20 => RARITY_VERY_COMMON,
        0x02 | 0x04 | 0x08 | 0x10 | 0x24 | 0x41 | 0x44 | 0x49 | 0x4c | 0x55 | 0x7f | 0x83
        | 0x85 | 0x8b | 0xc3 | 0xe8 | 0xe9 | 0xfe => RARITY_COMMON,
        _ => RARITY_NORMAL,
    }
}

#[derive(Clone, Copy)]
struct ParsedNibble {
    val: u8,
    mask: u8,
}

fn parse_nibble(ch: u8, raw_token: &str) -> Result<ParsedNibble, PatternError> {
    match ch {
        b'?' | b'*' => Ok(ParsedNibble { val: 0, mask: 0 }),
        b'0'..=b'9' => Ok(ParsedNibble {
            val: ch - b'0',
            mask: LO_NIBBLE_MASK,
        }),
        b'a'..=b'f' => Ok(ParsedNibble {
            val: ch - b'a' + 10,
            mask: LO_NIBBLE_MASK,
        }),
        b'A'..=b'F' => Ok(ParsedNibble {
            val: ch - b'A' + 10,
            mask: LO_NIBBLE_MASK,
        }),
        _ => Err(PatternError::InvalidHex {
            token: raw_token.to_string(),
        }),
    }
}
