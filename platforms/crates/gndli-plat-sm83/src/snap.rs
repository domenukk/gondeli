// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic snapshot cursor and FNV-1a checksum helper for `gndli-plat-sm83`.

use gndli_plat_sdk::PlatformError;

/// Bounds-checked sequential reader for binary machine snapshots.
pub(crate) struct SnapCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SnapCursor<'a> {
    /// Creates a new cursor at the beginning of `data`.
    pub(crate) const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Returns the number of unread bytes remaining.
    pub(crate) const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    /// Reads an exact slice of `len` bytes.
    pub(crate) fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], PlatformError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(PlatformError::InvalidSnapshot("snapshot length overflow"))?;
        if end > self.data.len() {
            return Err(PlatformError::InvalidSnapshot("snapshot truncated"));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    /// Copies exactly `dst.len()` bytes into `dst`.
    pub(crate) fn read_into(&mut self, dst: &mut [u8]) -> Result<(), PlatformError> {
        let slice = self.read_bytes(dst.len())?;
        dst.copy_from_slice(slice);
        Ok(())
    }

    /// Reads a single `u8`.
    pub(crate) fn read_u8(&mut self) -> Result<u8, PlatformError> {
        let slice = self.read_bytes(1)?;
        Ok(slice[0])
    }

    /// Reads a canonical boolean byte (`0` or `1`).
    pub(crate) fn read_bool(&mut self) -> Result<bool, PlatformError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(PlatformError::InvalidSnapshot(
                "invalid boolean in snapshot",
            )),
        }
    }

    /// Reads a little-endian `u16`.
    pub(crate) fn read_u16(&mut self) -> Result<u16, PlatformError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    /// Reads a little-endian `i16`.
    pub(crate) fn read_i16(&mut self) -> Result<i16, PlatformError> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    /// Reads a little-endian `u32`.
    pub(crate) fn read_u32(&mut self) -> Result<u32, PlatformError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Reads a little-endian `u64`.
    pub(crate) fn read_u64(&mut self) -> Result<u64, PlatformError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

/// Computes a deterministic 64-bit FNV-1a digest over `bytes`.
pub(crate) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}
