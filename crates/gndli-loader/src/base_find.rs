//! $O(N)$ page-remainder base-address recovery, Intel HEX / S-Record parsing, and `FileBytes` anchors.

use std::cmp::Reverse;
use std::collections::BTreeMap;

use gndli_core::{Address, ArchId, Confidence, Endianness};
use serde::{Deserialize, Serialize};

use crate::error::LoaderError;
use crate::recipe::LoadRegion;

/// Page size mask used for `(ptr_val % 4096) == (target_off % 4096)` bucketing.
const PAGE_MASK: u64 = 0xfff;

/// Maximum target offsets stored per page-remainder bucket (keeps join strictly $O(N)$).
const MAX_TARGETS_PER_BUCKET: usize = 64;

/// Maximum raw image bytes scanned for base-address recovery.
const MAX_BASE_SCAN_BYTES: usize = 16 * 1024 * 1024;

/// Maximum ranked base-address candidates returned.
const MAX_CANDIDATES: usize = 16;

/// Maximum confidence assigned to a recovered base-address heuristic (`90.00%`).
const MAX_BASE_CONFIDENCE_BPS: u16 = 9_000;

/// Ranked candidate base address returned by [`infer_raw_base`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BaseCandidate {
    /// Candidate virtual load address (page-aligned when inferred from remainder join).
    pub base: u64,
    /// Composite heuristic score (higher is stronger).
    pub score: u64,
    /// Number of distinct pointer references matched against strings, prologues, or vectors.
    pub matched_refs: usize,
    /// Calibrated heuristic confidence in basis points (`<= 9_000`).
    pub confidence: Confidence,
}

/// Decoded Intel HEX or Motorola S-Record image with contiguous payload bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedHexImage {
    /// Contiguous virtual load regions pointing into [`Self::data`].
    pub regions: Vec<LoadRegion>,
    /// Concatenated decoded payload bytes referenced by `regions[i].file_offset..+file_len`.
    pub data: Vec<u8>,
    /// Optional start/entry address from `S7`/`S8`/`S9` or Intel HEX `03`/`05` records.
    pub start_addr: Option<u64>,
}

/// Content-addressed anchor binding an annotation to raw input bytes so it survives base reload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FileBytesAnchor {
    /// Byte offset in the original input file.
    pub file_offset: u64,
    /// Length of the anchored byte slice.
    pub len: u64,
    /// BLAKE3 digest of `file_bytes[file_offset..file_offset + len]`.
    pub blake3: [u8; 32],
}

impl FileBytesAnchor {
    /// Construct an anchor hashing `bytes[file_offset..file_offset + len]`.
    pub fn from_file(bytes: &[u8], file_offset: u64, len: u64) -> Result<Self, LoaderError> {
        let end = file_offset
            .checked_add(len)
            .ok_or_else(|| LoaderError::AddressOverflow {
                context: "computing FileBytesAnchor end offset".to_string(),
            })?;
        let start_u =
            usize::try_from(file_offset).map_err(|_err| LoaderError::AddressOverflow {
                context: "converting FileBytesAnchor start offset".to_string(),
            })?;
        let end_u = usize::try_from(end).map_err(|_err| LoaderError::AddressOverflow {
            context: "converting FileBytesAnchor end offset".to_string(),
        })?;
        let slice = bytes
            .get(start_u..end_u)
            .ok_or_else(|| LoaderError::TruncatedSegment {
                name: "FileBytesAnchor".to_string(),
                offset: file_offset,
                end,
                input_len: bytes.len() as u64,
            })?;
        Ok(Self {
            file_offset,
            len,
            blake3: *blake3::hash(slice).as_bytes(),
        })
    }

    /// Return `true` if `bytes` still contains the exact anchored slice at `file_offset`.
    #[must_use]
    pub fn matches(&self, bytes: &[u8]) -> bool {
        let Some(end) = self.file_offset.checked_add(self.len) else {
            return false;
        };
        let (Ok(s), Ok(e)) = (usize::try_from(self.file_offset), usize::try_from(end)) else {
            return false;
        };
        let Some(slice) = bytes.get(s..e) else {
            return false;
        };
        blake3::hash(slice).as_bytes() == &self.blake3
    }
}

/// Resolve `anchor` against a (potentially rebased) set of [`LoadRegion`]s after verifying its
/// BLAKE3 digest against `bytes`.
///
/// Returns `None` if the file slice no longer matches the anchor hash or is not covered by any
/// region.
#[must_use]
pub fn rebase_anchor(
    anchor: &FileBytesAnchor,
    bytes: &[u8],
    regions: &[LoadRegion],
) -> Option<Address> {
    if !anchor.matches(bytes) {
        return None;
    }
    let anchor_end = anchor.file_offset.checked_add(anchor.len)?;
    for region in regions {
        let reg_end = region.file_offset.checked_add(region.file_len)?;
        if anchor.file_offset >= region.file_offset && anchor_end <= reg_end {
            let delta = anchor.file_offset - region.file_offset;
            let vaddr = region.vaddr.checked_add(delta)?;
            return Some(Address::new(region.space, vaddr));
        }
    }
    None
}

/// Infer likely base load addresses for a raw firmware blob using an $O(N)$ page-remainder
/// hash-join `(ptr_val % 4096) == (target_off % 4096)` over NUL-terminated ASCII strings and
/// architecture prologues, plus dual-mode ARM Cortex-M / Cortex-R vector-table checks.
#[must_use]
pub fn infer_raw_base(bytes: &[u8], arch: ArchId, endian: Endianness) -> Vec<BaseCandidate> {
    let scan_len = bytes.len().min(MAX_BASE_SCAN_BYTES);
    let scan = &bytes[..scan_len];
    if scan.len() < 4 {
        return Vec::new();
    }

    let ptr_bytes = usize::from(arch.default_pointer_bytes().unwrap_or(4));
    let mut buckets: BTreeMap<u16, Vec<(u64, u64)>> = BTreeMap::new();

    collect_string_targets(scan, &mut buckets);
    collect_prologue_targets(scan, arch, endian, &mut buckets);

    let mut votes: BTreeMap<u64, (u64, usize)> = BTreeMap::new();
    let step = if ptr_bytes == 8 { 8 } else { 4 };
    let is_arm_like = matches!(arch, ArchId::Arm | ArchId::Thumb);

    if scan.len() >= ptr_bytes && !buckets.is_empty() {
        let mut off = 0usize;
        while off + ptr_bytes <= scan.len() {
            let raw_ptr = if ptr_bytes == 8 {
                endian.read_u64([
                    scan[off],
                    scan[off + 1],
                    scan[off + 2],
                    scan[off + 3],
                    scan[off + 4],
                    scan[off + 5],
                    scan[off + 6],
                    scan[off + 7],
                ])
            } else {
                u64::from(endian.read_u32([scan[off], scan[off + 1], scan[off + 2], scan[off + 3]]))
            };
            let ptr = if is_arm_like { raw_ptr & !1 } else { raw_ptr };
            if ptr >= 0x1000 && ptr != u64::from(u32::MAX) && ptr != u64::MAX {
                let rem = (ptr & PAGE_MASK) as u16;
                if let Some(targets) = buckets.get(&rem) {
                    for &(target_off, weight) in targets {
                        if ptr >= target_off {
                            let cand = ptr - target_off;
                            if (cand & PAGE_MASK) == 0 && cand != 0 {
                                let entry = votes.entry(cand).or_insert((0, 0));
                                entry.0 = entry.0.saturating_add(weight);
                                entry.1 = entry.1.saturating_add(1);
                            }
                        }
                    }
                }
            }
            off += step;
        }
    }

    if is_arm_like && endian == Endianness::Little {
        score_cortex_m_vectors(scan, &mut votes);
        score_cortex_r_vectors(scan, &mut votes);
    }

    let mut ranked: Vec<(u64, u64, usize)> = votes
        .into_iter()
        .map(|(base, (score, refs))| (base, score, refs))
        .collect();
    ranked.sort_by_key(|&(base, score, refs)| (Reverse(score), Reverse(refs), base));
    ranked.truncate(MAX_CANDIDATES);

    let top_score = ranked.first().map_or(1, |&(_, s, _)| s.max(1));
    ranked
        .into_iter()
        .map(|(base, score, matched_refs)| {
            let rel_bps = score.saturating_mul(u64::from(MAX_BASE_CONFIDENCE_BPS)) / top_score;
            let raw_cap = (2_000u64).saturating_add(score.saturating_mul(350));
            let bps = rel_bps.min(raw_cap).min(u64::from(MAX_BASE_CONFIDENCE_BPS)) as u16;
            BaseCandidate {
                base,
                score,
                matched_refs,
                confidence: Confidence::new_clamped(bps),
            }
        })
        .collect()
}

fn push_target(buckets: &mut BTreeMap<u16, Vec<(u64, u64)>>, off: u64, weight: u64) {
    let rem = (off & PAGE_MASK) as u16;
    let list = buckets.entry(rem).or_default();
    if list.len() < MAX_TARGETS_PER_BUCKET {
        list.push((off, weight));
    }
}

fn is_ascii_printable(b: u8) -> bool {
    (0x20..=0x7e).contains(&b) || matches!(b, b'\t' | b'\n' | b'\r')
}

fn collect_string_targets(bytes: &[u8], buckets: &mut BTreeMap<u16, Vec<(u64, u64)>>) {
    let mut i = 0usize;
    while i < bytes.len() {
        if !is_ascii_printable(bytes[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && is_ascii_printable(bytes[i]) {
            i += 1;
        }
        let len = i - start;
        if len >= 4 && i < bytes.len() && bytes[i] == 0 {
            let weight = if len >= 8 { 4 } else { 2 };
            push_target(buckets, start as u64, weight);
        }
        i += 1;
    }
}

fn collect_prologue_targets(
    bytes: &[u8],
    arch: ArchId,
    endian: Endianness,
    buckets: &mut BTreeMap<u16, Vec<(u64, u64)>>,
) {
    match arch {
        ArchId::X86_64 | ArchId::X86 => {
            for (idx, w) in bytes.windows(4).enumerate() {
                let is_pro = w == [0x55, 0x48, 0x89, 0xe5]
                    || w == [0xf3, 0x0f, 0x1e, 0xfa]
                    || w.starts_with(&[0x55, 0x89, 0xe5]);
                if is_pro {
                    push_target(buckets, idx as u64, 5);
                }
            }
        }
        ArchId::Aarch64 => {
            for (idx, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
                let insn = endian.read_u32(*chunk);
                let is_pro = ((insn & 0xffc0_7fff) == 0xa980_7bfd && (insn & (1 << 21)) != 0)
                    || insn == 0xd503_233f
                    || insn == 0xd503_237f;
                if is_pro {
                    push_target(buckets, (idx * 4) as u64, 5);
                }
            }
        }
        ArchId::Arm => {
            for (idx, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
                let insn = endian.read_u32(*chunk);
                // `push {..., lr}` (`stmdb sp!, {..., lr}`)
                if (insn & 0xffff_4000) == 0xe92d_4000 {
                    push_target(buckets, (idx * 4) as u64, 5);
                }
            }
        }
        ArchId::Thumb => {
            for (idx, chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
                let half = endian.read_u16(*chunk);
                // `push {..., lr}` (16-bit Thumb)
                if (half & 0xff00) == 0xb500 {
                    push_target(buckets, (idx * 2) as u64, 4);
                }
            }
        }
        ArchId::Riscv32 | ArchId::Riscv64 => {
            for (idx, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
                let insn = endian.read_u32(*chunk);
                if (insn & 0x800f_ffff) == 0x8001_0113 {
                    push_target(buckets, (idx * 4) as u64, 4);
                }
            }
        }
        _ => {}
    }
}

fn score_cortex_m_vectors(bytes: &[u8], votes: &mut BTreeMap<u64, (u64, usize)>) {
    if bytes.len() < 16 {
        return;
    }
    let sp = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let reset = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if sp == 0 || sp == u32::MAX || (sp & 0x3) != 0 || (reset & 1) == 0 || reset == u32::MAX {
        return;
    }
    if !(0x1000_0000..0x4000_0000).contains(&sp) {
        return;
    }
    let reset_addr = u64::from(reset & !1);
    let cand_base = reset_addr & !0xffff;
    let region_hi = reset_addr & 0xfff0_0000;
    let max_vecs = (bytes.len() / 4).min(16);
    let mut matched = 1usize;
    for i in 2..max_vecs {
        let w = u32::from_le_bytes([
            bytes[i * 4],
            bytes[i * 4 + 1],
            bytes[i * 4 + 2],
            bytes[i * 4 + 3],
        ]);
        if w == 0 {
            continue;
        }
        let target = u64::from(w & !1);
        if (w & 1) == 1 && (target & 0xfff0_0000) == region_hi {
            matched += 1;
        }
    }
    if matched >= 2 {
        let entry = votes.entry(cand_base).or_insert((0, 0));
        entry.0 = entry.0.saturating_add(20 + (matched as u64) * 4);
        entry.1 = entry.1.saturating_add(matched);
    }
}

fn score_cortex_r_vectors(bytes: &[u8], votes: &mut BTreeMap<u64, (u64, usize)>) {
    if bytes.len() < 32 {
        return;
    }
    let mut branch_count = 0usize;
    for i in 0..8 {
        let w = u32::from_le_bytes([
            bytes[i * 4],
            bytes[i * 4 + 1],
            bytes[i * 4 + 2],
            bytes[i * 4 + 3],
        ]);
        let is_b = (w & 0xff00_0000) == 0xea00_0000;
        let is_ldr_pc = (w & 0xffff_f000) == 0xe59f_f000;
        if is_b || is_ldr_pc {
            branch_count += 1;
        }
    }
    if branch_count >= 5 {
        let entry = votes.entry(0).or_insert((0, 0));
        entry.0 = entry.0.saturating_add(16 + (branch_count as u64) * 4);
        entry.1 = entry.1.saturating_add(branch_count);
    }
}

/// Parse an Intel HEX image (records `00`, `01`, `02`, `04`, `03`, `05`) with strict checksum
/// verification, returning coalesced [`LoadRegion`] descriptors.
pub fn parse_ihex(text: &str) -> Result<Vec<LoadRegion>, LoaderError> {
    parse_ihex_with_data(text).map(|img| img.regions)
}

/// Parse an Intel HEX image, returning both coalesced [`LoadRegion`]s and concatenated payload
/// bytes.
///
/// Delegates to [`crate::fw_containers::parse_intel_hex`].
pub fn parse_ihex_with_data(text: &str) -> Result<ParsedHexImage, LoaderError> {
    let img = crate::fw_containers::parse_intel_hex(text.as_bytes())?;
    Ok(ParsedHexImage {
        regions: img.regions,
        data: img.data,
        start_addr: img.start_addr,
    })
}

/// Parse a Motorola S-Record image (`S0`, `S1`, `S2`, `S3`, `S5`, `S6`, `S7`, `S8`, `S9`) with
/// strict checksum verification, returning coalesced [`LoadRegion`] descriptors.
pub fn parse_srec(text: &str) -> Result<Vec<LoadRegion>, LoaderError> {
    parse_srec_with_data(text).map(|img| img.regions)
}

/// Parse a Motorola S-Record image, returning both coalesced [`LoadRegion`]s and concatenated
/// payload bytes.
///
/// Delegates to [`crate::fw_containers::parse_motorola_srec`].
pub fn parse_srec_with_data(text: &str) -> Result<ParsedHexImage, LoaderError> {
    let img = crate::fw_containers::parse_motorola_srec(text.as_bytes())?;
    Ok(ParsedHexImage {
        regions: img.regions,
        data: img.data,
        start_addr: img.start_addr,
    })
}
