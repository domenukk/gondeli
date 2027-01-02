//! Clean-room parser for the public Microsoft USB Flashing Format (UF2).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use super::FpgaError;

/// First 32-bit start magic (`"UF2\n"` in little-endian).
pub const UF2_MAGIC_START0: u32 = 0x0A32_4655;
/// Second 32-bit start magic.
pub const UF2_MAGIC_START1: u32 = 0x9E5D_5157;
/// Final 32-bit trailing magic at byte offset 508.
pub const UF2_MAGIC_END: u32 = 0x0AB1_6F30;
/// Fixed size of every UF2 block in bytes.
pub const UF2_BLOCK_SIZE: usize = 512;
/// Byte offset where payload data begins inside a UF2 block.
const UF2_HEADER_SIZE: usize = 32;
/// Maximum payload length in bytes carried by a single UF2 block.
pub const UF2_MAX_PAYLOAD_SIZE: usize = 476;
/// Byte offset of [`UF2_MAGIC_END`] inside a UF2 block.
const UF2_END_MAGIC_OFFSET: usize = 508;

/// Block flag: payload is informational and should not be written to main flash.
// PUBLIC-SDK: public UF2 specification flag constant.
pub const UF2_FLAG_NOT_MAIN_FLASH: u32 = 0x0000_0001;
/// Block flag: block belongs to a file container.
// PUBLIC-SDK: public UF2 specification flag constant.
pub const UF2_FLAG_FILE_CONTAINER: u32 = 0x0000_1000;
/// Block flag: `file_size` header field carries a board/MCU family ID.
pub const UF2_FLAG_FAMILY_ID_PRESENT: u32 = 0x0000_2000;
/// Block flag: MD5 checksum extension is present.
// PUBLIC-SDK: public UF2 specification flag constant.
pub const UF2_FLAG_MD5_CHECKSUM: u32 = 0x0000_4000;
/// Block flag: extension tags follow the payload.
// PUBLIC-SDK: public UF2 specification flag constant.
pub const UF2_FLAG_EXTENSION_TAGS: u32 = 0x0000_8000;

/// Single validated 512-byte UF2 block.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Uf2Block {
    /// Raw UF2 flags bitfield.
    pub flags: u32,
    /// Target memory address where `payload` should be placed.
    pub target_addr: u32,
    /// Payload bytes (`len <= UF2_MAX_PAYLOAD_SIZE`).
    pub payload: Vec<u8>,
    /// Sequential block index within its file.
    pub block_no: u32,
    /// Total number of blocks in the file.
    pub num_blocks: u32,
    /// Raw `fileSize` / `familyID` header field.
    pub file_size: u32,
    /// Extracted family ID when [`UF2_FLAG_FAMILY_ID_PRESENT`] is set.
    pub family_id: Option<u32>,
}

/// Contiguous byte range coalesced from one or more [`Uf2Block`] payloads.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Uf2Segment {
    /// Starting target address of this contiguous segment.
    pub base_addr: u32,
    /// Raw segment bytes.
    pub data: Vec<u8>,
}

/// Parsed collection of validated [`Uf2Block`] records.
// PUBLIC-SDK: exported by `gndli_system::fpga` for UF2 firmware image parsing.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Uf2Image {
    /// Blocks in file order.
    pub blocks: Vec<Uf2Block>,
}

impl Uf2Image {
    /// Parse and validate all 512-byte UF2 blocks from `bytes`.
    pub fn parse(bytes: &[u8]) -> Result<Self, FpgaError> {
        if bytes.is_empty() || !bytes.len().is_multiple_of(UF2_BLOCK_SIZE) {
            return Err(FpgaError::Uf2(format!(
                "image length {} is not a positive multiple of {UF2_BLOCK_SIZE}",
                bytes.len()
            )));
        }
        let (chunks, _rem) = bytes.as_chunks::<UF2_BLOCK_SIZE>();
        let mut blocks = Vec::with_capacity(chunks.len());
        for (idx, chunk) in chunks.iter().enumerate() {
            let magic0 = read_le_u32(chunk, 0);
            let magic1 = read_le_u32(chunk, 4);
            let magic_end = read_le_u32(chunk, UF2_END_MAGIC_OFFSET);
            if magic0 != UF2_MAGIC_START0 || magic1 != UF2_MAGIC_START1 {
                return Err(FpgaError::Uf2(format!(
                    "block {idx} has invalid start magic {magic0:#010x}/{magic1:#010x}"
                )));
            }
            if magic_end != UF2_MAGIC_END {
                return Err(FpgaError::Uf2(format!(
                    "block {idx} has invalid end magic {magic_end:#010x}"
                )));
            }
            let flags = read_le_u32(chunk, 8);
            let target_addr = read_le_u32(chunk, 12);
            let payload_size = read_le_u32(chunk, 16) as usize;
            if payload_size > UF2_MAX_PAYLOAD_SIZE {
                return Err(FpgaError::Uf2(format!(
                    "block {idx} payload_size {payload_size} exceeds {UF2_MAX_PAYLOAD_SIZE}"
                )));
            }
            if target_addr.checked_add(payload_size as u32).is_none() {
                return Err(FpgaError::Uf2(format!(
                    "block {idx} address {target_addr:#010x} + {payload_size} overflows u32"
                )));
            }
            let block_no = read_le_u32(chunk, 20);
            let num_blocks = read_le_u32(chunk, 24);
            let file_size = read_le_u32(chunk, 28);
            let family_id = if (flags & UF2_FLAG_FAMILY_ID_PRESENT) != 0 {
                Some(file_size)
            } else {
                None
            };
            let payload = chunk[UF2_HEADER_SIZE..UF2_HEADER_SIZE + payload_size].to_vec();
            blocks.push(Uf2Block {
                flags,
                target_addr,
                payload,
                block_no,
                num_blocks,
                file_size,
                family_id,
            });
        }
        Ok(Self { blocks })
    }

    /// Return a new [`Uf2Image`] retaining only blocks tagged with `family_id`.
    #[must_use]
    pub fn filter_family(&self, family_id: u32) -> Self {
        let blocks = self
            .blocks
            .iter()
            .filter(|blk| blk.family_id == Some(family_id))
            .cloned()
            .collect();
        Self { blocks }
    }

    /// Coalesce all blocks (excluding [`UF2_FLAG_NOT_MAIN_FLASH`]) into sorted contiguous segments.
    ///
    /// When duplicate blocks overlap the same address, the later block in file order wins.
    #[must_use]
    pub fn segments(&self) -> Vec<Uf2Segment> {
        self.segments_for_family(None)
    }

    /// Coalesce blocks matching `family_id` (or all blocks when `None`), excluding blocks marked
    /// [`UF2_FLAG_NOT_MAIN_FLASH`], into ascending non-overlapping contiguous segments.
    #[must_use]
    pub fn segments_for_family(&self, family_id: Option<u32>) -> Vec<Uf2Segment> {
        struct IndexedBlock<'a> {
            order: usize,
            block: &'a Uf2Block,
        }

        let mut selected: Vec<IndexedBlock<'_>> = self
            .blocks
            .iter()
            .enumerate()
            .filter(|(_idx, blk)| {
                (blk.flags & UF2_FLAG_NOT_MAIN_FLASH) == 0
                    && !blk.payload.is_empty()
                    && family_id.is_none_or(|fid| blk.family_id == Some(fid))
            })
            .map(|(order, block)| IndexedBlock { order, block })
            .collect();
        selected.sort_by_key(|item| (item.block.target_addr, item.order));

        let mut segments: Vec<Uf2Segment> = Vec::new();
        for item in selected {
            let blk = item.block;
            let blk_start = u64::from(blk.target_addr);
            if let Some(last) = segments.last_mut() {
                let last_start = u64::from(last.base_addr);
                let last_end = last_start + last.data.len() as u64;
                if blk_start <= last_end {
                    let rel = (blk_start - last_start) as usize;
                    let needed = rel + blk.payload.len();
                    if needed > last.data.len() {
                        last.data.resize(needed, 0);
                    }
                    last.data[rel..needed].copy_from_slice(&blk.payload);
                    continue;
                }
            }
            segments.push(Uf2Segment {
                base_addr: blk.target_addr,
                data: blk.payload.clone(),
            });
        }
        segments
    }

    /// Read `len` contiguous bytes starting at `addr` across main-flash blocks.
    ///
    /// Returns `None` if `addr + len` overflows `u32` or if any requested byte is absent.
    #[must_use]
    pub fn read_range(&self, addr: u32, len: usize) -> Option<Vec<u8>> {
        let len_u32 = match u32::try_from(len) {
            Ok(v) => v,
            Err(_err) => return None,
        };
        let end = addr.checked_add(len_u32)?;
        if len == 0 {
            return Some(Vec::new());
        }
        for seg in self.segments() {
            let seg_end = seg.base_addr.checked_add(seg.data.len() as u32)?;
            if addr >= seg.base_addr && end <= seg_end {
                let start = (addr - seg.base_addr) as usize;
                return Some(seg.data[start..start + len].to_vec());
            }
        }
        None
    }
}

#[inline]
fn read_le_u32(slice: &[u8], offset: usize) -> u32 {
    let bytes = [
        slice[offset],
        slice[offset + 1],
        slice[offset + 2],
        slice[offset + 3],
    ];
    u32::from_le_bytes(bytes)
}
