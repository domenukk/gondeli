// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic BLAKE3-authenticated snapshot codec and digest for [`super::SharedRamSnapshot`].

use core::sync::atomic::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::shared_ram::{SharedPageEntry, SharedPageSlot, SharedRamSnapshot};
use super::shared_ram_gate::AtomicPageData;
use super::{PAGE_SIZE, PagePerm};
use crate::error::EmuError;

const SHARED_SNAP_MAGIC: &[u8; 8] = b"GNDLISRM";
const SHARED_SNAP_VERSION: u32 = 1;
const HEADER_MAGIC_LEN: usize = 8;
const HEADER_VERSION_LEN: usize = 4;
const HEADER_PAYLOAD_LEN: usize = 8;
const HEADER_TOTAL_LEN: usize = HEADER_MAGIC_LEN + HEADER_VERSION_LEN + HEADER_PAYLOAD_LEN;
const BLAKE3_TAG_LEN: usize = 32;
const MIN_FRAME_LEN: usize = HEADER_TOTAL_LEN + BLAKE3_TAG_LEN;

/// Architectural permission bits preserved across digests and serialized snapshots (masks out
/// host-only `IN_CODE_CACHE`, `READ_WATCH`, and `WRITE_WATCH`).
const ARCH_PERM_MASK: u8 = PagePerm::MAP.bits()
    | PagePerm::READ.bits()
    | PagePerm::WRITE.bits()
    | PagePerm::EXEC.bits()
    | PagePerm::INIT.bits();

#[derive(Serialize, Deserialize)]
struct SerializedSharedPage {
    pfn: u64,
    uniform_perm: Option<u8>,
    data: Vec<u8>,
    perm: Vec<u8>,
}

#[derive(Serialize, Deserialize)]
struct SerializedSharedRam {
    size: u64,
    default_perm: u8,
    pages: Vec<SerializedSharedPage>,
}

impl SharedRamSnapshot {
    /// Return the capacity of the snapshotted shared RAM region in bytes.
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.size
    }

    /// Return the default page permissions recorded in this snapshot.
    #[must_use]
    pub const fn default_perm(&self) -> PagePerm {
        self.default_perm
    }

    /// Return the number of materialized 4 KiB backing pages retained in this snapshot.
    #[must_use]
    pub fn materialized_page_count(&self) -> usize {
        self.pages
            .values()
            .filter(|e| matches!(e, SharedPageEntry::Data(_)))
            .count()
    }

    /// Compute the canonical 256-bit BLAKE3 digest matching [`crate::SharedRamRegion::content_digest`].
    #[must_use]
    pub fn content_digest(&self) -> [u8; 32] {
        compute_shared_digest(self.size, self.default_perm, &self.pages)
    }

    /// Deterministically serialize this snapshot with zero-page skipping and a trailing 32-byte
    /// BLAKE3 authentication tag (`wasm32`-clean).
    pub fn to_bytes(&self) -> Result<Vec<u8>, EmuError> {
        let def_masked = self.default_perm.bits() & ARCH_PERM_MASK;
        let mut pages = Vec::new();
        for (&pfn, entry) in &self.pages {
            if let Some(rec) = encode_shared_page(pfn, entry, def_masked) {
                pages.push(rec);
            }
        }
        let wire = SerializedSharedRam {
            size: self.size,
            default_perm: def_masked,
            pages,
        };
        let payload =
            postcard::to_allocvec(&wire).map_err(|err| EmuError::Codec(err.to_string()))?;
        let mut out = Vec::with_capacity(MIN_FRAME_LEN + payload.len());
        out.extend_from_slice(SHARED_SNAP_MAGIC);
        out.extend_from_slice(&SHARED_SNAP_VERSION.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&payload);
        let tag = blake3::hash(&out);
        out.extend_from_slice(tag.as_bytes());
        Ok(out)
    }

    /// Deserialize and BLAKE3-verify a snapshot produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, EmuError> {
        if bytes.len() < MIN_FRAME_LEN {
            return Err(EmuError::Codec("shared RAM snapshot truncated".to_string()));
        }
        if &bytes[0..HEADER_MAGIC_LEN] != SHARED_SNAP_MAGIC {
            return Err(EmuError::Codec(
                "invalid shared RAM snapshot magic".to_string(),
            ));
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != SHARED_SNAP_VERSION {
            return Err(EmuError::Codec(format!(
                "unsupported shared RAM snapshot version {version}"
            )));
        }
        let payload_len = u64::from_le_bytes([
            bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
        ]);
        let expected_total = HEADER_TOTAL_LEN
            .checked_add(
                usize::try_from(payload_len).map_err(|err| EmuError::Codec(err.to_string()))?,
            )
            .and_then(|v| v.checked_add(BLAKE3_TAG_LEN))
            .ok_or_else(|| EmuError::Codec("shared RAM snapshot length overflow".to_string()))?;
        if bytes.len() != expected_total {
            return Err(EmuError::Codec(
                "shared RAM snapshot length mismatch".to_string(),
            ));
        }
        let body = &bytes[..bytes.len() - BLAKE3_TAG_LEN];
        if blake3::hash(body).as_bytes() != &bytes[bytes.len() - BLAKE3_TAG_LEN..] {
            return Err(EmuError::Codec(
                "shared RAM snapshot BLAKE3 checksum mismatch".to_string(),
            ));
        }
        let (wire, trailing): (SerializedSharedRam, &[u8]) =
            postcard::take_from_bytes(&body[HEADER_TOTAL_LEN..])
                .map_err(|err| EmuError::Codec(err.to_string()))?;
        if !trailing.is_empty() {
            return Err(EmuError::Codec(format!(
                "unexpected {} trailing byte(s) in shared RAM snapshot",
                trailing.len()
            )));
        }
        let default_perm = PagePerm::from_bits_retain(wire.default_perm & ARCH_PERM_MASK);
        let mut pages = BTreeMap::new();
        let mut prev_pfn: Option<u64> = None;
        for rec in wire.pages {
            if let Some(prev) = prev_pfn
                && rec.pfn <= prev
            {
                return Err(EmuError::Codec(
                    "shared RAM snapshot PFNs are not strictly ascending".to_string(),
                ));
            }
            if (rec.pfn as u128) * (PAGE_SIZE as u128) >= (wire.size as u128) {
                return Err(EmuError::Codec(
                    "shared RAM snapshot PFN exceeds region size".to_string(),
                ));
            }
            let pfn = rec.pfn;
            prev_pfn = Some(pfn);
            let entry = decode_shared_page(rec)?;
            let _ins = pages.insert(pfn, entry);
        }
        Ok(Self {
            size: wire.size,
            default_perm,
            pages,
            code_pages: BTreeSet::new(),
        })
    }
}

fn encode_shared_page(
    pfn: u64,
    entry: &SharedPageEntry,
    def_masked: u8,
) -> Option<SerializedSharedPage> {
    match entry {
        SharedPageEntry::ZeroUniform(p) => {
            let mp = *p & ARCH_PERM_MASK;
            (mp != def_masked).then_some(SerializedSharedPage {
                pfn,
                uniform_perm: Some(mp),
                data: Vec::new(),
                perm: Vec::new(),
            })
        }
        SharedPageEntry::Data(slot) => {
            let all_zero = slot.page.is_all_zero_relaxed();
            let m_and = slot.summary.and & ARCH_PERM_MASK;
            let m_or = slot.summary.or & ARCH_PERM_MASK;
            if all_zero && m_and == m_or {
                return (m_and != def_masked).then_some(SerializedSharedPage {
                    pfn,
                    uniform_perm: Some(m_and),
                    data: Vec::new(),
                    perm: Vec::new(),
                });
            }
            let masked_perm: Vec<u8> = slot.page.perm.iter().map(|&b| b & ARCH_PERM_MASK).collect();
            if all_zero && masked_perm.iter().all(|&b| b == masked_perm[0]) {
                let mp = masked_perm[0];
                return (mp != def_masked).then_some(SerializedSharedPage {
                    pfn,
                    uniform_perm: Some(mp),
                    data: Vec::new(),
                    perm: Vec::new(),
                });
            }
            let mut data = vec![0u8; PAGE_SIZE];
            slot.page.copy_out_relaxed(0, &mut data);
            Some(SerializedSharedPage {
                pfn,
                uniform_perm: None,
                data,
                perm: masked_perm,
            })
        }
    }
}

fn decode_shared_page(rec: SerializedSharedPage) -> Result<SharedPageEntry, EmuError> {
    match rec.uniform_perm {
        Some(p) => {
            if !rec.data.is_empty() || !rec.perm.is_empty() {
                return Err(EmuError::Codec(
                    "shared RAM uniform zero page carried unexpected payload".to_string(),
                ));
            }
            Ok(SharedPageEntry::ZeroUniform(p & ARCH_PERM_MASK))
        }
        None => {
            if rec.data.len() != PAGE_SIZE || rec.perm.len() != PAGE_SIZE {
                return Err(EmuError::Codec(
                    "shared RAM snapshot page has invalid size".to_string(),
                ));
            }
            let mut page = AtomicPageData::new_uniform(PagePerm::empty());
            page.write_slice_exclusive(0, &rec.data, Ordering::Relaxed);
            for (dst, &src) in page.perm.iter_mut().zip(rec.perm.iter()) {
                *dst = src & ARCH_PERM_MASK;
            }
            let summary = page.perm_summary();
            Ok(SharedPageEntry::Data(SharedPageSlot {
                page: Arc::new(page),
                summary,
                mutable_gen: 0,
            }))
        }
    }
}

pub(super) fn compute_shared_digest(
    size: u64,
    default_perm: PagePerm,
    pages: &BTreeMap<u64, SharedPageEntry>,
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"gndli-shared-ram-v1\0");
    let def_masked = default_perm.bits() & ARCH_PERM_MASK;
    hasher.update(&size.to_le_bytes());
    hasher.update(&[def_masked]);
    let mut raw_data = [0u8; PAGE_SIZE];
    let mut masked_perm = [0u8; PAGE_SIZE];
    for (&pfn, entry) in pages {
        match entry {
            SharedPageEntry::ZeroUniform(p) => {
                let mp = *p & ARCH_PERM_MASK;
                if mp != def_masked {
                    hasher.update(&[1u8]);
                    hasher.update(&pfn.to_le_bytes());
                    hasher.update(&[mp]);
                }
            }
            SharedPageEntry::Data(slot) => {
                let all_zero = slot.page.is_all_zero_relaxed();
                for (dst, &src) in masked_perm.iter_mut().zip(slot.page.perm.iter()) {
                    *dst = src & ARCH_PERM_MASK;
                }
                let first = masked_perm[0];
                if all_zero && masked_perm.iter().all(|&b| b == first) {
                    if first != def_masked {
                        hasher.update(&[1u8]);
                        hasher.update(&pfn.to_le_bytes());
                        hasher.update(&[first]);
                    }
                } else {
                    slot.page.copy_out_relaxed(0, &mut raw_data);
                    hasher.update(&[2u8]);
                    hasher.update(&pfn.to_le_bytes());
                    hasher.update(&raw_data);
                    hasher.update(&masked_perm);
                }
            }
        }
    }
    *hasher.finalize().as_bytes()
}
